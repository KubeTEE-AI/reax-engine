# SPDX-License-Identifier: MIT
"""reax14 ensemble core: N registry backends ("parts") answer one request; per-option probabilities are mixed with
weights taken ONLY from the config. Torch-free: GPU work happens inside each part's own registry backend.

A part is an unchanged registry backend (engine/backends/base.py): `encode` / optional `encode_request`, `run`,
`options`, `max_batch_tokens`, optional `max_batch_items`. This module drives it the way engine/serve.py does
(request-level plan if the backend has one, else one item per question; items packed into run() calls by
max_batch_tokens / max_batch_items; `combine` maps item results back to the questions), so a part answers exactly as
its own registry engine would.

Coverage rule (per request, logged in provenance): a part whose encode/encode_request raises ValueError (the backend
API's "bad or too long input", e.g. karpo's 32,768-token limit) declares the request unsupported. If at least one other
part supports it, the supporting parts answer alone (their config weights renormalized); if no part supports it the
request is refused (Unsupported). Nothing is truncated. Errors raised by run() are real failures and propagate.

Packed-forward cap (pack=request parts, `max_pack_tokens`): the items of a request are split into consecutive run() calls
so that no call's packed forward (for a state-once backend: each shared state block once + every item's suffix, exactly as
the backend's plan_shared groups them) exceeds the cap. Measured 23 Nov 2026: d3-ultra's FP8 MLP GEMM fails with a CUDA
error (CUBLAS_STATUS_EXECUTION_FAILED / illegal address, poisoning the context) once one forward packs >= ~133k tokens; it
ran fine up to 130k. A request whose total item tokens fit under the cap is packed exactly as before (one call). Nothing is
truncated or dropped: an item that alone exceeds the cap makes the part declare the request unsupported (ValueError at
plan time), and the coverage rule answers with the other parts.

Options (all from config, defaults off):
  gate  {"enabled": bool, "tau": float, "base": part name}  request-level gate: the base part runs first; the other
        parts run only when the base part's largest field uncertainty (1 - max option probability over the request's
        questions) is > tau. tau <= 0 means the gate is always open (identical to gate off).
  tta   per part: a second read of the request with every choice question's options in reversed order, mapped back by
        option key and averaged (equal weight) with the first read. noul and score keep their order (their option
        order carries meaning); in multi-question layouts they are read in both requests and averaged too.
"""
from __future__ import annotations

import math
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any, Callable


def _profile_module():
    """engine.req_profile (off unless REAX14_PROFILE=1; clocks only), or a stand-in whose hooks do nothing when the engine
    package is not importable (this module stays torch-free and usable on its own)."""
    try:
        from engine import req_profile
        return req_profile
    except ImportError:
        import sys
        from pathlib import Path
        for root in (Path(__file__).resolve().parent.parent, Path("/opt/reax")):
            if (root / "engine" / "req_profile.py").is_file() and str(root) not in sys.path:
                sys.path.insert(0, str(root))
                try:
                    from engine import req_profile
                    return req_profile
                except ImportError:
                    break

    class _Off:
        plan = part = staticmethod(lambda *a, **k: nullcontext())
        call = staticmethod(lambda *a, **k: nullcontext())

    return _Off()


RP = _profile_module()

QUESTION_TYPES = ("choice", "noul", "score")
NOUL_KEYS = ("false", "true")
NORM_TOL = 0.01          # a part's distribution must sum to 1 within this (rounding only); same tolerance as reax13


class Unsupported(ValueError):
    """No part supports the request (refused before any model work)."""


class ConfigError(ValueError):
    pass


# ------------------------------------------------------------------------------------------------ question helpers
def canonical_keys(question: dict) -> list:
    kind = question.get("type")
    if kind == "choice":
        return list(question["criteria"])
    if kind == "score":
        return [str(i) for i in range(len(question["criteria"]))]
    if kind == "noul":
        return list(NOUL_KEYS)
    raise ValueError(f"unsupported question type {kind!r}")


def reverse_choices(questions: dict) -> dict:
    """The TTA variant: every choice question's criteria in reversed order (same keys, same texts); others unchanged."""
    out = {}
    for qid, q in questions.items():
        if q.get("type") == "choice" and isinstance(q.get("criteria"), dict) and len(q["criteria"]) > 1:
            q = dict(q, criteria=dict(reversed(list(q["criteria"].items()))))
        out[qid] = q
    return out


def has_reversible(questions: dict) -> bool:
    return any(q.get("type") == "choice" and isinstance(q.get("criteria"), dict) and len(q["criteria"]) > 1
               for q in questions.values())


def check_distribution(part: str, qid: str, keys: list, probs) -> dict:
    """{key: p} from a part's probability list in its own option order; validated, renormalized for rounding only."""
    values = [float(p) for p in probs]
    if len(values) != len(keys):
        raise RuntimeError(f"part {part}: question {qid!r}: {len(values)} probabilities for {len(keys)} options")
    if any(not math.isfinite(v) or v < 0 or v > 1 + 1e-6 for v in values):
        raise RuntimeError(f"part {part}: question {qid!r}: invalid option probability")
    total = math.fsum(values)
    if total <= 0 or abs(total - 1) > NORM_TOL:
        raise RuntimeError(f"part {part}: question {qid!r}: probabilities sum to {total}, not 1")
    return {k: v / total for k, v in zip(keys, values)}


def answer_of(question: dict, dist: dict) -> dict:
    """Decision Index answer shape (as reax13): choice {choice, probabilities}, score {score, probabilities}, noul {noul}."""
    kind = question["type"]
    if kind == "noul":
        return {"type": "noul", "noul": dist["true"]}
    out = {"type": kind, "probabilities": dist}
    if kind == "choice":
        out["choice"] = max(sorted(dist), key=dist.get)
    else:
        out["score"] = math.fsum(int(k) * v for k, v in dist.items())
    return out


# ------------------------------------------------------------------------------------------------ one part
@dataclass
class Part:
    name: str
    backend: Any
    weight: float
    tta: bool = False
    model: str = ""                      # registry id
    precision: str = "bf16"
    info: dict = field(default_factory=dict)
    stream: Callable | None = None       # () -> context manager around this part's GPU work (CUDA stream); None = none
    pack: str = "serve"                  # "serve" = engine/serve.py packing (max_batch_tokens / max_batch_items); "request" = all
    #                                      items of one request in one run() call (max_batch_items still caps it), so a
    #                                      state-once backend (d3 shared_state + shared_group) encodes the shared state once
    max_pack_tokens: int = 0             # pack=request only: cap on one run() call's packed tokens (0 = no cap); see module doc
    max_item_tokens: int = 0             # pack=request only: an item ALONE above max_pack_tokens but <= this runs as its own call
    #                                      instead of making the part refuse the request (0 = refuse, the old behaviour)


@dataclass
class PartPlan:
    variants: list                       # [(questions variant, RequestPlan-like with .items / .combine)]
    n_tokens: int
    groups: list | None = None           # pack=request: per variant, the item-index groups (one run() call each); None = pack()
    oversize: bool = False               # an item alone above max_pack_tokens runs as its own call (max_item_tokens)


class _PerQuestionPlan:
    """serve.py's per-question path for a backend without encode_request: one item per question, request order."""

    def __init__(self, backend, state, questions):
        self.keys = list(questions)
        self.items = [backend.encode(state, questions[k]) for k in self.keys]

    def combine(self, results):
        return dict(zip(self.keys, results))


def plan_part(part: Part, state, questions: dict) -> PartPlan:
    """CPU only. Raises ValueError when the part declares the request unsupported (bad or too long input)."""
    be = part.backend
    variants = [questions]
    if part.tta and has_reversible(questions):
        variants.append(reverse_choices(questions))
    plans = []
    for qs in variants:
        hook = getattr(be, "encode_request", None)
        plan = hook(state, qs) if callable(hook) else _PerQuestionPlan(be, state, qs)
        if not plan.items:
            raise RuntimeError(f"part {part.name}: encode_request returned no items")
        plans.append((qs, plan))
    groups = None
    if part.pack == "request":   # ValueError (-> unsupported) when one item alone exceeds max_pack_tokens
        groups = [pack_request(be, plan.items, part.max_pack_tokens, part.name, part.max_item_tokens) for _, plan in plans]
    over = bool(part.max_item_tokens) and any(int(e.n_tokens) > part.max_pack_tokens for _, p in plans for e in p.items)
    return PartPlan(plans, sum(int(e.n_tokens) for _, p in plans for e in p.items), groups, over)


def item_costs(backend, items: list):
    """(fixed, costs): packed-forward token cost of a set of items = sum(fixed[g] for every shared group g it touches) +
    sum(costs[i]). For a state-once backend (callable plan_shared and .shared true) this follows plan_shared exactly:
    a group's state block is encoded once, each item adds its suffix; plain items add their full length. Otherwise every
    item costs its own n_tokens. -> (dict item -> (group key or None, own cost), dict group key -> fixed cost)."""
    plan = getattr(backend, "plan_shared", None)
    if not (callable(plan) and getattr(backend, "shared", False)):
        return {i: (None, int(e.n_tokens)) for i, e in enumerate(items)}, {}
    plain, groups = plan(items)
    own, fixed = {i: (None, int(items[i].n_tokens)) for i in plain}, {}
    for g, (prefix, suffixes) in enumerate(groups):
        fixed[g] = len(prefix)
        for suffix, i in suffixes:
            own[i] = (g, len(suffix))
    return own, fixed


def packed_tokens(backend, items: list) -> int:
    """Tokens of the packed forward of one run(items) call (see item_costs)."""
    own, fixed = item_costs(backend, items)
    return sum(c for _, c in own.values()) + sum(fixed[g] for g in {g for g, _ in own.values() if g is not None})


def _release_cached_gpu_memory():
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def pack_request(backend, items: list, max_tokens: int = 0, name: str = "part", max_item_tokens: int = 0) -> list:
    """All items of the request in one run() call, at most max_batch_items per call (when the backend sets a positive int).
    max_tokens > 0: a call whose packed forward would exceed max_tokens is split into consecutive calls under the cap
    (greedy, request order); an item that alone exceeds it raises ValueError (the part does not support the request).
    max_item_tokens > max_tokens: a request with an item that alone (with its shared block) exceeds max_tokens is packed
    under max_item_tokens instead (the whole request: its items share a large state, so one call per item would re-encode
    that state per item); an item above max_item_tokens still makes the part refuse the request."""
    own = getattr(backend, "max_batch_items", None)
    cap = int(own) if isinstance(own, int) and not isinstance(own, bool) and own > 0 else len(items)
    idx = list(range(len(items)))
    chunks = [idx[i:i + cap] for i in range(0, len(idx), cap)]
    if not max_tokens or max_tokens <= 0 or sum(int(e.n_tokens) for e in items) <= max_tokens:
        return chunks                    # fast path: unchanged packing (the packed size never exceeds the plain sum)
    if max_item_tokens and max_item_tokens > max_tokens:
        biggest = 0
        for chunk in chunks:
            cost, fixed = item_costs(backend, [items[i] for i in chunk])
            biggest = max([biggest] + [c + (fixed[g] if g is not None else 0) for g, c in cost.values()])
        if biggest > max_tokens:         # oversized request: the larger cap for all of its calls
            return pack_request(backend, items, max_item_tokens, name)
    out = []
    for chunk in chunks:
        sub = [items[i] for i in chunk]
        cost, fixed = item_costs(backend, sub)
        cur, seen, n = [], set(), 0
        for j in range(len(chunk)):
            g, c = cost[j]
            add = c + (fixed[g] if g is not None and g not in seen else 0)
            alone = c + (fixed[g] if g is not None else 0)
            if alone > max_tokens:
                raise ValueError(f"{name}: one item needs {alone} packed tokens; the per-call cap is "
                                 f"{max(max_tokens, max_item_tokens)} (input is never truncated)")
            if cur and n + add > max_tokens:
                out.append(cur)
                cur, seen, n = [], set(), 0
                add = alone
            cur.append(chunk[j])
            n += add
            if g is not None:
                seen.add(g)
        if cur:
            out.append(cur)
    for grp in out:                      # the backend re-plans each call on its own: check the real packed size
        t = packed_tokens(backend, [items[i] for i in grp])
        if t > max_tokens:
            raise RuntimeError(f"{name}: split call still packs {t} > {max_tokens} tokens")
    return out


def pack(backend, items: list) -> list:
    """Consecutive groups of item indices per run() call, as engine/serve.py's scheduler packs one request's items:
    max_batch_tokens 0 = one item per run(); else items up to that many tokens (the first item always goes); at most
    max_batch_items items (when the backend sets a positive int)."""
    limit = int(getattr(backend, "max_batch_tokens", 0) or 0)
    own = getattr(backend, "max_batch_items", None)
    cap = int(own) if isinstance(own, int) and not isinstance(own, bool) and own > 0 else 256
    if limit == 0:
        return [[i] for i in range(len(items))]
    groups, cur, n = [], [], 0
    for i, e in enumerate(items):
        t = int(e.n_tokens)
        if cur and (n + t > limit or len(cur) >= cap):
            groups.append(cur)
            cur, n = [], 0
        cur.append(i)
        n += t
    if cur:
        groups.append(cur)
    return groups


def execute_part(part: Part, plan: PartPlan, questions: dict) -> dict:
    """GPU work of one part -> {qid: {key: p}} (TTA reads averaged by key)."""
    be = part.backend
    reads = []
    with RP.part(part.name), (part.stream() if part.stream else nullcontext()):
        for v, (qs, rplan) in enumerate(plan.variants):
            results = [None] * len(rplan.items)
            for group in (plan.groups[v] if plan.groups is not None else pack(be, rplan.items)):
                with RP.call(len(group), sum(int(getattr(rplan.items[i], "n_tokens", 0) or 0) for i in group)):
                    out = be.run([rplan.items[i] for i in group])
                if len(out) != len(group):
                    raise RuntimeError(f"part {part.name}: run() returned {len(out)} results for {len(group)} items")
                for i, r in zip(group, out):
                    results[i] = r
            probs = rplan.combine(results)
            if not isinstance(probs, dict) or set(probs) != set(questions):
                raise RuntimeError(f"part {part.name}: combine must return probabilities for exactly the request's questions")
            read = {}
            for qid, q in qs.items():
                keys = list(be.options(q))
                if set(keys) != set(canonical_keys(q)):
                    raise RuntimeError(f"part {part.name}: question {qid!r}: options {keys[:4]}.. are not the request's options")
                read[qid] = check_distribution(part.name, qid, keys, _as_list(probs[qid]))
            reads.append(read)
    if len(reads) == 1:
        return reads[0]
    return {qid: {k: math.fsum(r[qid][k] for r in reads) / len(reads) for k in reads[0][qid]} for qid in questions}


def _as_list(p):
    return p.tolist() if hasattr(p, "tolist") else list(p)


# ------------------------------------------------------------------------------------------------ mixing
def mix(questions: dict, dists: dict, weights: dict) -> dict:
    """Per-option weighted mean of the parts' distributions; weights renormalized over the parts given."""
    total_w = math.fsum(weights[n] for n in dists)
    answers = {}
    for qid, q in questions.items():
        keys = canonical_keys(q)
        p = {k: math.fsum(weights[n] * dists[n][qid][k] for n in dists) / total_w for k in keys}
        s = math.fsum(p.values())
        answers[qid] = answer_of(q, {k: v / s for k, v in p.items()})
    return answers


def field_uncertainty(dist_by_qid: dict) -> float:
    """Largest per-question uncertainty 1 - max option probability (noul: over its two options)."""
    return max(1.0 - max(d.values()) for d in dist_by_qid.values())


# ------------------------------------------------------------------------------------------------ ensemble
class Ensemble:
    def __init__(self, parts: list, gate: dict | None = None, model_name: str = "reax14", parallel: Callable | None = None):
        if not parts:
            raise ConfigError("at least one part")
        names = [p.name for p in parts]
        if len(set(names)) != len(names):
            raise ConfigError("part names must be unique")
        for p in parts:
            if not isinstance(p.weight, (int, float)) or isinstance(p.weight, bool) or not math.isfinite(p.weight) or p.weight <= 0:
                raise ConfigError(f"part {p.name}: weight must be a positive number from the config")
        self.parts = list(parts)
        self.by_name = {p.name: p for p in parts}
        self.gate = dict(gate or {})
        if self.gate.get("enabled"):
            if self.gate.get("base") not in self.by_name:
                raise ConfigError("gate.base must name a part")
            float(self.gate.get("tau", 0.0))
        self.model_name = model_name
        self.parallel = parallel     # parallel(list of zero-arg callables) -> list of results; None = sequential
        self.plan_threads = False    # set by the config (parallel_plan): plan the parts in a thread pool
        self._pool = None

    @property
    def weights(self) -> dict:
        return {p.name: float(p.weight) for p in self.parts}

    def _plan_pool(self):
        if self._pool is None:
            from concurrent.futures import ThreadPoolExecutor
            self._pool = ThreadPoolExecutor(max_workers=len(self.parts), thread_name_prefix="reax14-plan")
        return self._pool

    def __call__(self, state, questions: dict):
        """-> (response {"model", "answers"}, provenance). Raises Unsupported if no part supports the request."""
        t0 = time.perf_counter()
        prov = {"parts": {}, "weights_config": self.weights}
        plans = {}

        def _plan(p):
            try:
                with RP.plan(p.name):
                    return plan_part(p, state, questions)
            except ValueError as exc:   # the backend API's "bad or too long input": this part does not support the request
                return exc

        # CPU planning (tokenization) of the parts, concurrently when the config asks for it (parallel_plan: the fast
        # tokenizers release the GIL; each part plans with its own backend, results identical to the sequential loop)
        if self.plan_threads and len(self.parts) > 1:
            results = list(self._plan_pool().map(_plan, self.parts))
        else:
            results = [_plan(p) for p in self.parts]
        for p, res in zip(self.parts, results):
            if isinstance(res, ValueError):
                prov["parts"][p.name] = {"status": "unsupported", "reason": str(res)[:500]}
                continue
            plans[p.name] = res
            prov["parts"][p.name] = {"status": "supported", "tokens": res.n_tokens, "tta": bool(p.tta),
                                     "reads": len(res.variants), "pack": p.pack}
            if res.groups is not None and any(len(g) > 1 for g in res.groups):
                prov["parts"][p.name]["split_calls"] = [len(g) for g in res.groups]   # cap split (rare)
        supported = [p for p in self.parts if p.name in plans]
        if not supported:
            prov["coverage"] = "none"
            reasons = "; ".join(f"{n}: {v['reason']}" for n, v in prov["parts"].items())
            raise Unsupported("no part supports this request (" + reasons + "); input is never truncated")
        prov["coverage"] = "all" if len(supported) == len(self.parts) else "partial"
        if any(plans[p.name].oversize for p in supported):
            _release_cached_gpu_memory()   # rare huge item: hand every stream's cached-but-free blocks back before its call
        t_plan = time.perf_counter()
        timings = {"encode_ms": 1000 * (t_plan - t0)}

        def run(p):
            t = time.perf_counter()
            d = execute_part(p, plans[p.name], questions)
            timings[p.name + "_ms"] = 1000 * (time.perf_counter() - t)
            return d

        dists = {}
        gate = self.gate
        base = gate.get("base")
        if gate.get("enabled") and base in plans and len(supported) > 1:
            dists[base] = run(self.by_name[base])
            u = field_uncertainty(dists[base])
            tau = float(gate.get("tau", 0.0))
            open_ = tau <= 0 or u > tau
            prov["gate"] = {"base": base, "tau": tau, "max_field_uncertainty": u, "open": open_}
            rest = [p for p in supported if p.name != base]
            if open_:
                dists.update(self._run_many(rest, run))
            else:
                for p in rest:
                    prov["parts"][p.name]["status"] = "skipped_by_gate"
        else:
            dists.update(self._run_many(supported, run))
        for n in dists:
            prov["parts"][n]["status"] = "used"
        used_w = {n: self.weights[n] for n in dists}
        s = math.fsum(used_w.values())
        prov["weights_used"] = {n: w / s for n, w in used_w.items()}
        answers = mix(questions, dists, self.weights)
        timings["total_ms"] = 1000 * (time.perf_counter() - t0)
        prov["timings_ms"] = timings
        prov["part_probabilities"] = dists
        return {"model": self.model_name, "answers": answers}, prov

    def _run_many(self, parts, run):
        if self.parallel and len(parts) > 1:
            groups = getattr(self.parallel, "stream_groups", None)
            if groups:
                # parts of one stream group run one after another on that group's stream/thread; groups run in parallel
                chains = [[p for p in parts if p.name in g] for g in groups]
                chains = [c for c in chains if c]
                done = self.parallel([(lambda c=c: [run(p) for p in c]) for c in chains])
                return {p.name: r for c, rs in zip(chains, done) for p, r in zip(c, rs)}
            results = self.parallel([(lambda p=p: run(p)) for p in parts])
            return {p.name: r for p, r in zip(parts, results)}
        return {p.name: run(p) for p in parts}


# ------------------------------------------------------------------------------------------------ config
PRECISIONS = ("bf16", "fp8", "fp8_rowwise", "fp8_mlp", "nvfp4")
OPT_IN_PRECISIONS = ("fp8_mlp", "nvfp4")     # need their own GPU parity before they can be a default
ALLOWED_MODELS = ("karpo-decision-31b", "knowline-31b-gen2", "copernicus-31b", "d3-ultra", "jeffan-27b-1211", "jeffan-31b-1710")
GATED_MODELS = {"bison-1": "only after Build's G1 PASS (allow_models_pending_gate)"}


def validate_config(cfg: dict) -> dict:
    """Checks the reax14 config; returns it. Weights come only from here (no defaults hidden in code beyond 'required')."""
    if cfg.get("mode") != "reax14":
        raise ConfigError("mode must be 'reax14'")
    parts = cfg.get("parts")
    if not isinstance(parts, list) or not 1 <= len(parts) <= 3:
        raise ConfigError("parts: a list of 1..3 parts")
    names = set()
    for p in parts:
        for key in ("name", "model", "dir", "weight", "precision"):
            if key not in p:
                raise ConfigError(f"part {p.get('name', '?')}: missing {key!r}")
        if p["name"] in names:
            raise ConfigError("part names must be unique")
        names.add(p["name"])
        w = p["weight"]
        if not isinstance(w, (int, float)) or isinstance(w, bool) or not math.isfinite(w) or w <= 0:
            raise ConfigError(f"part {p['name']}: weight must be a positive number")
        if p["precision"] not in PRECISIONS:
            raise ConfigError(f"part {p['name']}: precision must be one of {PRECISIONS}")
        if p["precision"] in OPT_IN_PRECISIONS and not cfg.get("allow_unverified_precision"):
            raise ConfigError(f"part {p['name']}: precision {p['precision']} is opt-in (set allow_unverified_precision: true); "
                              "it needs its own GPU parity before it can be a default")
        if p["model"] in GATED_MODELS and p["model"] not in cfg.get("allow_models_pending_gate", []):
            raise ConfigError(f"part {p['name']}: {p['model']} {GATED_MODELS[p['model']]}")
        if p["model"] not in ALLOWED_MODELS and p["model"] not in GATED_MODELS and not cfg.get("allow_other_registry_models"):
            raise ConfigError(f"part {p['name']}: model {p['model']} is not a reax14 part ({', '.join(ALLOWED_MODELS)})")
        if "revision" not in p:
            raise ConfigError(f"part {p['name']}: pin the registry revision ('revision')")
        if not isinstance(p.get("opts", {}), dict):
            raise ConfigError(f"part {p['name']}: opts must be an object")
        if p.get("pack", "serve") not in ("serve", "request"):
            raise ConfigError(f"part {p['name']}: pack must be 'serve' or 'request'")
        m = p.get("max_pack_tokens", 0)
        if not isinstance(m, int) or isinstance(m, bool) or m < 0:
            raise ConfigError(f"part {p['name']}: max_pack_tokens must be a non-negative integer (0 = no cap)")
        if m and p.get("pack", "serve") != "request":
            raise ConfigError(f"part {p['name']}: max_pack_tokens applies to pack 'request' only")
        mi = p.get("max_item_tokens", 0)
        if not isinstance(mi, int) or isinstance(mi, bool) or mi < 0 or (mi and (not m or mi < m)):
            raise ConfigError(f"part {p['name']}: max_item_tokens must be 0 or an integer >= max_pack_tokens")
    gate = cfg.get("gate", {"enabled": False})
    if gate.get("enabled"):
        if gate.get("base") not in names:
            raise ConfigError("gate.base must name a part")
        tau = gate.get("tau")
        if not isinstance(tau, (int, float)) or isinstance(tau, bool) or not math.isfinite(tau):
            raise ConfigError("gate.tau must be a number")
    if int(cfg.get("max_input_proxy_tokens", 1)) <= 0:
        raise ConfigError("max_input_proxy_tokens must be positive")
    return cfg
