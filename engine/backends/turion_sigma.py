# SPDX-License-Identifier: MIT AND Apache-2.0
"""Pinned Turion v2 and Logits Sigma v5 decision adapters (text only).

Independent implementation from read-only inspection of the Apache-2.0 sources cited in
``docs/models/turion-sigma-native.md``. No author modules are imported. Requests must be
encoded together: both layouts put every question before the state, and Turion's repetition
and order averaging depend on request question count. ``encode`` means a one-question request.
GPU parity is pending; bf16 is the default, DI quantization recipes are explicit presets.
"""
from __future__ import annotations

import itertools
import json
import math
import os
import string
from dataclasses import dataclass

try:
    from .. import head_files as HF
except ImportError:  # imported as top-level `backends` (engine/serve.py puts engine/ and its parent on sys.path)
    from engine import head_files as HF
from .base import Encoded, RequestPlan
from .common import softmax_t
from .vllm_readout import INDUCTOR_DETERMINISTIC_ENV, Preset, VllmClient, VllmServer, vllm_argv, with_flag_value

TURION_ID = "turion-v2-native"
SIGMA_ID = "logits-sigma-v5-native"
TEMPLATES = {TURION_ID: "turion", SIGMA_ID: "sigma"}
TURION_TEMPERATURES = {"choice": 1.1796636220762406, "noul": 1.1812733428401507,
                       "score": 1.1213598082322136}
TURION_SYSTEM = ("You are a decision engine. Read the state, then answer the question by choosing "
                 "exactly one option. Reply with the option code only.")
TURION_HINTS = {"choice": "Choose the single best option.", "noul": "Answer yes or no.",
                "score": "Choose the score that fits best (0 = lowest, 5 = highest)."}
TURION_WORDS = set("AM AN AS AT BE BY DO GO HE HI IF IN IS IT ME MY NO OF OH OK ON OR OX SO TO UP US WE YE YO".split())
SIGMA_INSTRUCTION = ("Read the questions and the state below, then decide the question at the end. "
                     "Reply with the letter of one option.")
NATIVE_CAPS = {"turion": 65536, "sigma": 131072}
# head files (RULES v2.5-v2.7 4.2, engine/head_files.py): read from the scored model's dir, else the start's pinned file
HEAD_SOURCES = {"turion": "turion-jev-31b", "sigma": "logits-sigma-1"}
# turion_jev/prompt.py DEFAULT_PROMPT_CONFIG (load_prompt_config merges the model's prompt_config.json over it); MAX_SLOTS = 16
TURION_PROMPT_DEFAULTS = {"repeat_max_chars": 0, "layout": "v1", "max_slots": 16}


def text(value):
    return "" if value is None else value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def chat(tok, messages):
    try:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def codes_for(tok, family, limit=255):
    """Turion: bare code, excluding English words. Sigma: one token appended after 'Answer: '."""
    candidates = list(string.ascii_uppercase) + ["".join(p) for p in itertools.product(string.ascii_uppercase, repeat=2)]
    codes, ids = [], []
    prefix = tok.encode("Answer:", add_special_tokens=False)
    for code in candidates:
        if family == "turion":
            if code in TURION_WORDS:
                continue
            tokens = tok.encode(code, add_special_tokens=False)
            valid = len(tokens) == 1
            if len(code) == 1 and not valid:
                raise ValueError(f"letter {code!r} is not one token")
        else:
            full = tok.encode("Answer: " + code, add_special_tokens=False)
            valid = len(full) == len(prefix) + 1 and full[:-1] == prefix
            tokens = full[-1:]
        if valid and tokens[0] not in ids:
            codes.append(code)
            ids.append(tokens[0])
        if len(codes) == limit:
            break
    if len(codes) != limit:
        raise ValueError(f"only {len(codes)} distinct option codes, need {limit}")
    return codes, ids


def parse_question(question, family):
    """Return author option keys/texts. Sigma requires mapping criteria (the kit's shape).

    The REAX API represents score levels as a list. For that API extension we pass
    the author's parser an ordered mapping of numeric level keys to descriptions.
    The pinned DI kit supports choice/noul only: this extension has no DI score rows.
    The native choice/noul paths do not perform this conversion.
    """
    kind = (question.get("type") or "choice").lower() if family == "turion" else question.get("type")
    if kind not in ("choice", "score", "noul"):
        raise ValueError("each question needs type choice|score|noul")
    instruction = text(question.get("instructions") or question.get("question") or "") if family == "turion" \
        else text(question.get("instructions"))
    crit = question.get("criteria")
    if kind == "score" and isinstance(crit, list):
        crit = {str(i): value for i, value in enumerate(crit)}
    if kind == "noul":
        keys = ["true", "false"]
        vals = ["yes", "no"] if family == "turion" else [text((crit or {}).get(k)) or v
                                                              for k, v in zip(keys, ("Yes", "No"))]
        return kind, instruction, keys, vals
    if family == "sigma":
        if not isinstance(crit, dict):
            raise ValueError("Sigma's author engine requires mapping criteria (including numeric score levels)")
        keys = list(crit)
        vals = [text(v) or k for k, v in crit.items()]
    else:
        if isinstance(crit, dict):
            keys, vals = [str(k) for k in crit], [text(v) for v in crit.values()]
        elif isinstance(crit, list):
            keys, vals = [], []
            for value in crit:
                if isinstance(value, dict):
                    keys.append(str(value.get("key") or value.get("id") or value.get("name")))
                    vals.append(text(value.get("desc") or value.get("description") or ""))
                else:
                    keys.append(str(value))
                    vals.append("")
        else:
            keys, vals = [], []
        if kind == "score" and not keys:
            keys, vals = [str(i) for i in range(6)], [""] * 6
    if not keys or len(keys) > 255:
        raise ValueError("a question needs 1 to 255 options")
    if len(set(keys)) != len(keys):
        raise ValueError("option keys must be unique")
    return kind, instruction, keys, vals


def turion_user(state, instruction, kind, keys, descriptions, codes, asked, repeat=True):
    question = instruction.strip() or "(no instructions)"
    asked = [q.strip() for q in asked if q and q.strip()] or [question]
    options = []
    for code, key, desc in zip(codes, keys, descriptions):
        options.append(f"{code}) {key}: {desc}" if desc and desc.strip() != key.strip() else f"{code}) {key}")
    header = "\n".join("- " + q for q in asked)
    user = (f"Questions about this state:\n{header}\n\nState:\n{state if state.strip() else '(empty)'}\n\n"
            f"Question:\n{question}\n{TURION_HINTS[kind]}\n\nOptions:\n" + "\n".join(options) +
            f"\n\nAnswer with the code of one option ({codes[0]} to {codes[len(keys)-1]}).")
    if repeat and len(user) <= 12000:
        user += "\n\nThe same request again:\n\n" + user
    return user


def sigma_header(asked):
    per = max(16000 // max(len(asked), 1), 200)
    shown = asked[:16000 // per]
    lines = ["Questions about this state:"]
    for i, q in enumerate(shown, 1):
        q = q.strip()
        if len(q) > per:
            q = q[:per].rstrip() + "…"
        first, *rest = q.split("\n")
        lines += [f"{i}. {first}"] + ["   " + line if line.strip() else "" for line in rest]
    if len(shown) < len(asked):
        lines += [f"(and {len(asked)-len(shown)} more questions)"]
    return "\n".join(lines)


def sigma_prefix(tok, state, asked, twice_max_tokens=3000):
    marker = "\ue000decision-prompt\ue000"
    rendered = chat(tok, [{"role": "user", "content": marker}])
    if rendered.count(marker) != 1:
        raise ValueError("chat template must preserve the user message once")
    head, tail = rendered.split(marker)
    block = sigma_header(asked) + "\n\nState:\n" + (state.strip() or "(empty)")
    user = SIGMA_INSTRUCTION + "\n\n" + block
    ids = tok.encode(head + user + "\n\n", add_special_tokens=False)
    if twice_max_tokens and len(ids) <= twice_max_tokens:
        user += "\n\nRead the questions and the state again.\n\n" + block
        ids = tok.encode(head + user + "\n\n", add_special_tokens=False)
    return ids, tail


@dataclass
class NativeItem:
    ids: list[int]
    code_ids: list[int]
    temperature: float
    reverse_ids: list[int] | None = None
    deterministic: bool = False
    shared_prefix_len: int = 0


class NativeEncoder:
    def __init__(self, tok, family, model_dir=None, max_input_tokens=None, code_limit=255, head_dir=None):
        if family not in NATIVE_CAPS:
            raise ValueError(f"unknown native family {family!r}")
        self.tok, self.family = tok, family
        self.codes, self.code_ids = codes_for(tok, family, code_limit)
        self.max_input_tokens = NATIVE_CAPS[family] if max_input_tokens is None else int(max_input_tokens)
        if not 0 < self.max_input_tokens <= NATIVE_CAPS[family]:
            raise ValueError("input cap must be positive and no larger than the author's native cap")
        self.temperatures = dict(TURION_TEMPERATURES) if family == "turion" else {}
        self.head_files = {}  # provenance (origin "model" | "source", sha256); {} = no model dir given (template tests)
        if model_dir:
            src = HF.source(HEAD_SOURCES[family])

            def head(name):
                hf = src.resolve(model_dir, name, head_dir=head_dir)
                self.head_files[name] = hf.record()
                return hf, HF.load_json_object(hf)

            if family == "turion":
                # predictor.from_dir: temps = calibration.json["temperatures"] (replaced, not merged); a type it lacks reads T = 1
                hf, cal = head("calibration.json")
                self.temperatures = HF.type_temperatures(hf, cal.get("temperatures"), types=("choice", "noul", "score"))
                hf, pc = head("prompt_config.json")
                if set(pc) - set(TURION_PROMPT_DEFAULTS):
                    HF.refuse(hf, f"unknown prompt_config keys {sorted(set(pc) - set(TURION_PROMPT_DEFAULTS))}")
                cfg = {**TURION_PROMPT_DEFAULTS, **pc}
                if (cfg["layout"], cfg["max_slots"], cfg["repeat_max_chars"]) != ("v2", 255, 12000):
                    HF.refuse(hf, "turion-v2-native requires layout v2, 255 slots, repeat_max_chars 12000")
            else:
                # logits_decision.prompt: the layout of a merged checkpoint is merge.json["decision_config"]["layout"] (missing: v1)
                hf, merge = head("merge.json")
                cfg = merge.get("decision_config")
                if not isinstance(cfg, dict):
                    HF.refuse(hf, "merge.json has no decision_config object")
                if cfg.get("bidirectional") or cfg.get("layout", "v1") != "v5":
                    HF.refuse(hf, "logits-sigma-v5-native requires causal attention and layout v5")
        if any(not math.isfinite(float(t)) or float(t) <= 0 for t in self.temperatures.values()):
            raise ValueError("temperatures must be positive")

    def options(self, question):
        return parse_question(question, self.family)[2]

    def encode(self, state, question):
        return self.encode_request(state, {"q": question})["q"]

    def encode_request(self, state, questions):
        if not isinstance(questions, dict) or not questions:
            raise ValueError("questions must be a non-empty object")
        state = text(state)
        parsed = {qid: parse_question(q, self.family) for qid, q in questions.items()}
        asked = [v[1] for v in parsed.values()]
        prefix, tail = sigma_prefix(self.tok, state, asked) if self.family == "sigma" else (None, None)
        result = {}
        for qid, (kind, instruction, keys, vals) in parsed.items():
            k = len(keys)
            if k > len(self.codes):
                raise ValueError(f"too many options for tokenizer: {k} > {len(self.codes)}")
            reverse = None
            if self.family == "turion" and k == 1:
                result[qid] = Encoded(NativeItem([], self.code_ids[:1], self.temperatures.get(kind, 1.0),
                                               deterministic=True), 0, 1)
                continue
            if self.family == "turion":
                def render(ks, vs):
                    user = turion_user(state, instruction, kind, ks, vs, self.codes, asked, repeat=len(questions)==1)
                    return self.tok.encode(chat(self.tok, [{"role": "system", "content": TURION_SYSTEM},
                                                          {"role": "user", "content": user}]), add_special_tokens=False)
                ids = render(["yes", "no"], ["", ""]) if kind == "noul" else render(keys, vals)
                if kind == "choice" and k == 2 and len(questions) == 1:
                    reverse = render(keys[::-1], vals[::-1])
            else:
                body = f"Question: {instruction}\nOptions:\n" + "\n".join(f"{c}. {v}" for c,v in zip(self.codes, vals))
                ids = prefix + self.tok.encode(body.rstrip() + tail + "Answer:", add_special_tokens=False)
            if max(len(ids), len(reverse or [])) > self.max_input_tokens:
                raise ValueError(f"maximum context length {self.max_input_tokens} exceeded")
            item = NativeItem(ids, self.code_ids[:k], self.temperatures.get(kind, 1.0), reverse,
                              shared_prefix_len=len(prefix) if prefix is not None else 0)
            result[qid] = Encoded(item, len(ids) + len(reverse or []), k)
        return result

    def answer(self, question, probs):
        kind, _, keys, _ = parse_question(question, self.family)
        if kind == "noul":
            return {"type": "noul", "noul": round(float(probs[0]), 6) if self.family == "turion" else float(probs[0])}
        dist = dict(zip(keys, (round(float(p), 6) if self.family == "turion" else float(p) for p in probs)))
        out = {"type": kind if self.family == "turion" else "choice", "choice": keys[max(range(len(probs)), key=probs.__getitem__)],
               "probabilities": dist}
        if kind == "score" and self.family == "turion":
            try:
                out["score"] = sum(float(k) * p for k,p in zip(keys, probs))
            except ValueError:
                pass
        return out


def native_preset(family, name=None):
    name = name or "bf16"
    if name not in ("bf16", "di-fp8"):
        raise ValueError("native preset must be bf16 or di-fp8")
    # BF16 Sigma is limited to 64k so it starts on one 96 GB card. The DI FP8-KV path restores 131072.
    cap = 131072 if family == "sigma" and name == "di-fp8" else 65536
    args = ("--dtype", "bfloat16", "--max-model-len", str(cap + (64 if family == "turion" else 1)),
            "--logprobs-mode", "processed_logprobs" if family == "turion" else "processed_logits",
            "--max-logprobs", "255", "--seed", "0", "--max-num-seqs", "64", "--enable-prefix-caching",
            "--gpu-memory-utilization", "0.92" if family == "turion" else "0.90", "--language-model-only",
            "--attention-backend", "TRITON_ATTN")
    if name == "di-fp8":
        args += ("--quantization", "fp8") if family == "turion" else ("--kv-cache-dtype", "fp8")
    # turion: vLLM's Inductor compile picks kernel configs by on-device benchmark, so fresh starts give different (each reproducible) answer sets
    # (vllm_readout.INDUCTOR_DETERMINISTIC_ENV). sigma matched its parity run bit for bit without it and keeps the default.
    env = dict(INDUCTOR_DETERMINISTIC_ENV) if family == "turion" else {}
    return Preset(name, f"{family} native c1; GPU parity pending; {cap}-token capacity", args, env=env,
                  gates="P300 not run; never treat CPU tests as parity")


class NativeClient(VllmClient):
    """Restricted processed logits, including a list-of-token-prompts request for batching."""
    @staticmethod
    def _values(choice, ids):
        top = choice["logprobs"]["top_logprobs"][0]
        try:
            values = [float(top[f"token_id:{i}"]) for i in ids]
        except KeyError as exc:
            raise RuntimeError("vLLM omitted an allowed option-code logit") from exc
        if not all(math.isfinite(v) for v in values):
            raise RuntimeError("non-finite option-code logit")
        return values

    def option_values(self, ids, letter_ids):
        out = self._post("/v1/completions", {
            "model": self.model, "prompt": ids, "max_tokens": 1,
            "temperature": self.completion_temperature,
            "top_p": 1.0, "top_k": 0, "min_p": 0.0,
            "logprobs": len(letter_ids), "allowed_token_ids": letter_ids,
            "return_tokens_as_token_ids": True,
        })
        return self._values(out["choices"][0], letter_ids)

    def option_values_batch(self, items):
        if len(items) == 1:
            item = items[0]
            return [self.option_values(item.ids, item.code_ids)]
        # Code books are nested prefixes. One union mask is equivalent: its log-softmax
        # constant cancels when each question's own codes are normalized at its own T.
        allowed = max((item.code_ids for item in items), key=len)
        out = self._post("/v1/completions", {
            "model": self.model, "prompt": [item.ids for item in items], "max_tokens": 1,
            "temperature": self.completion_temperature,
            "top_p": 1.0, "top_k": 0, "min_p": 0.0,
            "logprobs": len(allowed), "allowed_token_ids": allowed,
            "return_tokens_as_token_ids": True,
        })
        choices = sorted(out["choices"], key=lambda c: c["index"])
        if [c["index"] for c in choices] != list(range(len(items))):
            raise RuntimeError("vLLM batch returned incomplete/duplicate choice indices")
        return [self._values(choice, item.code_ids) for choice,item in zip(choices, items)]

    def warm_prefix(self, ids):
        self._post("/v1/completions", {"model": self.model, "prompt": ids, "max_tokens": 1,
                                        "temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0})


class NativeGemmaBackend:
    kind = "vllm"
    max_batch_tokens = 0  # one original request at a time: c1 arm, no cross-request batching

    def __init__(self, model_dir, *, family, name, preset=None, base_url=None, port=8000,
                 tokenizer=None, max_input_tokens=None, log_path="native-vllm.log", startup_timeout=1800,
                 extra_args=(), head_dir=None):
        self.family, self.name = family, name
        self.preset = native_preset(family, preset)
        capacity = 131072 if family == "sigma" and self.preset.name == "di-fp8" else 65536
        if max_input_tokens is not None and not 0 < int(max_input_tokens) <= capacity:
            raise ValueError(f"preset capacity is {capacity} tokens; use di-fp8 for Sigma's full native context")
        self.max_input_tokens = int(max_input_tokens or capacity)
        if tokenizer is None:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=False)
        self.encoder = NativeEncoder(tokenizer, family, model_dir, self.max_input_tokens, head_dir=head_dir)
        self.head_files = self.encoder.head_files                    # provenance (origin "model" | "source", sha256)
        base_url = base_url or os.environ.get("REAX_VLLM_BASE_URL")
        self.server = None
        if base_url is None:
            args = with_flag_value(self.preset.args, "--max-model-len",
                                   str(self.max_input_tokens + (64 if family == "turion" else 1)))
            from dataclasses import replace
            self.server = VllmServer(vllm_argv(replace(self.preset, args=tuple(args)), model_dir, port=port, extra=extra_args),
                                     self.preset.env, log_path)
            base_url = f"http://127.0.0.1:{port}"
        self.client = NativeClient(base_url, model=self.server.served_name if self.server else "reax",
                                   completion_temperature=1.0 if family == "turion" else 0)
        if self.server:
            try:
                self.server.wait_ready(self.client, startup_timeout)
            except BaseException:
                self.server.stop()
                raise

    def encode_rows(self, state, questions):
        return self.encoder.encode_request(state, questions)

    def encode_request(self, state, questions):
        """The unified request-level hook (backends/base.py RequestLevel): ONE scheduler item holding the whole request
        (payload {qid: Encoded}; the backend owns within-request batching / prefix warm-up, scheduler batches never define
        request boundaries); run() returns {qid: probs} for it, combine = results[0]."""
        encs = self.encode_rows(state, questions)
        return RequestPlan([Encoded(encs, sum(e.n_tokens for e in encs.values()), 0)], lambda results: results[0])

    def encode(self, state, question):
        return self.encoder.encode(state, question)

    def options(self, question):
        return self.encoder.options(question)

    def answer(self, question, probs):
        return self.encoder.answer(question, probs)

    def _run_request(self, encs):
        result = {qid: [1.0] for qid,e in encs.items() if e.payload.deterministic}
        active = [(qid,e.payload) for qid,e in encs.items() if not e.payload.deterministic]
        if active:
            items = [item for _,item in active]
            prefix = os.path.commonprefix([item.ids for item in items])
            if self.family == "turion" and len(items) > 1 and len(prefix) >= 512:
                self.client.warm_prefix(prefix)
            if self.family == "sigma" and len(items) > 1 and items[0].shared_prefix_len >= 512:
                values = [self.client.option_values(items[0].ids, items[0].code_ids)]
                values += self.client.option_values_batch(items[1:])
            else:
                values = self.client.option_values_batch(items)
            for (qid,item), logits in zip(active, values):
                probs = softmax_t(logits, item.temperature)
                if item.reverse_ids is not None:
                    second = softmax_t(self.client.option_values(item.reverse_ids, item.code_ids), item.temperature)
                    probs = [(a+b)/2 for a,b in zip(probs, second[::-1])]
                result[qid] = probs
        return result

    def run(self, batch):
        result = []
        for enc in batch:
            if isinstance(enc.payload, dict):
                result.append(self._run_request(enc.payload))
            else:
                # Backend protocol callers can still run a standalone encoded question.
                item = enc.payload
                if item.deterministic:
                    result.append([1.0])
                    continue
                probs = softmax_t(self.client.option_values(item.ids, item.code_ids), item.temperature)
                if item.reverse_ids is not None:
                    second = softmax_t(self.client.option_values(item.reverse_ids, item.code_ids), item.temperature)
                    probs = [(a+b)/2 for a,b in zip(probs, second[::-1])]
                result.append(probs)
        return result

    def close(self):
        if self.server:
            self.server.stop()
