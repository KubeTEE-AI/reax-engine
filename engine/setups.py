"""Round-2 setups: which engine setup scores an entry (RULES v2.4 4.2) and which registry id serves each setup.

Stdlib only (the intake service and the preview runner import it without torch).

    setup_for_entry(record, start_list, known=..., architecture=...) -> SetupDecision      # pure function, no I/O

RULES v2.4 4.2 "Setups":
  * a fine-tune (one parent): the setup of that parent; a start has its own setup (the start list's `setup` field), and an
    earlier entry or your own earlier model has the setup it got under this rule (`known`);
  * a merge: the setup of the parent with the largest share declared in its lineage record; with equal shares, of the parent
    named first;
  * an entry trained from scratch (`none`), or a base the Hugging Face Decision Index does not run with a setup of its own
    (gemma-4-31B-it, Qwen3.8-27B): the documented default setup for its architecture = the setup of the family root on the
    start list (`families.<family>.root`).

Choices made where the rule text is silent (each one is also written into the decision's `trace`):
  * shares are compared exactly as declared (0.5 == 0.5 is a tie; 0.34 > 0.33 is not);
  * an own model (`kind: own`) not in `known` gets the rule applied to ITS parents; those carry no shares in the lineage schema
    (`parent_of_own`), so they count as equal: the first named one decides;
  * a `kind: list` parent must match a start's repo AND revision on the list; another revision of a listed repo is not a start.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

SPEC_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
SHA_RE = re.compile(r"^[0-9a-f]{40}$")


# ------------------------------------------------------------------------------------------------ setup -> engine
@dataclass(frozen=True)
class Setup:
    id: str                 # the start list's `setup` value
    family: str             # start-list family
    serve: str              # "vllm" = the preview/window kit's own vLLM + logprobs path; "reax" = the REAX engine server
    one_at_a_time: bool     # Qwen 3.8 27B path (rules v2.3/v2.4): one request per forward
    token_factor: float     # prefill tokens per question relative to ONE read of the request (design estimate; docs/SETUPS.md)
    source: str             # where the implementation comes from (branch / bundle)
    notes: str = ""
    registry_id: str | None = None   # engine/registry.py id that serves it; None = the setup's branch is not merged yet
    start_registry: tuple = ()       # ((start repo@revision, registry id), ...) where one setup has starts with different
                                     # front ends / families (knowline: Gen1 vs Gen1.5; d3: d3-ultra vs WeMM-JEV)
    head_files: tuple = ()           # every file besides weights / tokenizer / config.json the setup's backend reads from the SCORED
                                     # model's directory (engine/head_files.py: docs/HEAD-FILES.md). The preview runner stages the ones
                                     # the kit's pickle filter would drop (head.pt); tests/test_setups.py ties this to head_files.SOURCES
    transformers_pin: str = ""       # "" = the kit venv's transformers (5.20.2, with vllm 0.33.0). Else the transformers version the setup's
                                     # GPU parity was verified on; the preview runner starts the engine with that version first on
                                     # sys.path (an overlay over the kit venv, built by pod/setup_pod.sh; gpu-preview-smoke2-1122:
                                     # d3-ultra and WeMM-JEV match parity on 5.17.0 and miss it on 5.20.2)


SETUPS: dict[str, Setup] = {s.id: s for s in (
    # served now (rules v2.4 4.2): the preview/window kit keeps its plain vLLM path for these, byte-identical
    Setup("jeffan", "gemma-4-31b", "vllm", False, 1.4, "main (jeffan-31b-1710)",
          "code readout, conditional re-read below top-1 0.9 (read-twice prompt) on 19 % (DI-1000) to 36 % (P300) of questions",
          registry_id="jeffan-31b-1710"),
    Setup("gemma4", "gemma-4-31b", "vllm", False, 1.0, "gr2-tmpl-gemma4-20261113 f78915a", "jeffan's code readout, one read",
          registry_id="gemma-4-31b-it"),
    Setup("qwen38", "qwen3.5-hybrid-27b", "vllm", True, 1.0, "tmpl-qwen38-final 0ea222b + eng-qwen38-classes 5c6d38a",
          "255-code readout from lm_head rows, one request at a time", registry_id="qwen3.8-27b"),
    # native setups (REAX engine server, native torch backends), pending parity
    Setup("karpo", "gemma-4-31b", "reax", False, 1.0, "gr2-tmpl-karpo-20261121 9dfeb309",
          "bidirectional attention, 255-code readout, karpo-blocks-v1 prompt", head_files=("readout.safetensors", "decision_config.json"), registry_id="karpo-decision-31b"),
    Setup("knowline", "gemma-4-31b", "reax", False, 2.0, "eng-knowline-native-1121 knowline-native.bundle",
          "read twice: short text-only requests are written twice in one prompt (one prefill, ~2x tokens); Gen1.5 adds the "
          "question header for requests read once", head_files=("temperatures.json",), registry_id="knowline-31b-gen1",
          start_registry=(("PelaAI/KnowLine-31B-Gen1@7d21f7832d0db289f533cd0c22b2cc604cd925d5", "knowline-31b-gen1"),
                          ("PelaAI/KnowLine-31B-Gen1.5@35e7d7a9073c83151a35b1ff93c4ba1b474e78e2", "knowline-31b-gen1.5"))),
    Setup("knowline-gen2", "gemma-4-31b", "reax", False, 2.0, "eng-knowline-native-1121 knowline-native.bundle",
          head_files=("temperatures.json",), registry_id="knowline-31b-gen2"),
    Setup("copernicus", "gemma-4-31b", "reax", False, 2.0, "eng-knowline-native-1121 knowline-native.bundle",
          "served with the KnowLine Gen1 front end (DI)", registry_id="copernicus-31b"),
    Setup("sieve", "gemma-4-31b", "reax", False, 2.0, "eng-sieve-onejev-native-1121 557186aa",
          "two option orders averaged (two prefills per question), head.pt readout", head_files=("head.pt",), registry_id="sieve-31b-v3"),
    Setup("onejev", "gemma-4-31b", "reax", False, 1.0, "eng-sieve-onejev-native-1121 557186aa",
          "flide engine, in-checkpoint prompt template", head_files=("decision_config.json",), registry_id="onejev1.6g-31b"),
    Setup("turion", "gemma-4-31b", "reax", False, 1.0, "eng-turion-sigma-native-1121 native-turion-sigma.bundle",
          "bf16 default (GPU parity PASS); the DI FP8-weights preset di-fp8 is opt-in only (parity FAIL)", head_files=("calibration.json", "prompt_config.json"), registry_id="turion-jev-31b"),
    Setup("logits-sigma", "gemma-4-31b", "reax", False, 2.0, "eng-turion-sigma-native-1121 native-turion-sigma.bundle",
          "requests up to 3,000 tokens read twice; FP8 KV as submitted (bf16 default)", head_files=("merge.json",), registry_id="logits-sigma-1"),
    Setup("jeffan-27b", "qwen3.5-hybrid-27b", "reax", True, 1.0, "gr2-qwen-natives-20261121 598cc52",
          "bidirectional full-attention layers, option-code readout, one read", head_files=("dm_config.json",), transformers_pin="5.17.0", registry_id="jeffan-27b-1211"),
    Setup("cerno", "qwen3.5-hybrid-27b", "reax", True, 2.0, "gr2-qwen-natives-20261121 598cc52",
          "requests up to 3,000 tokens read twice; FP8 as published", head_files=("decider_config.json",), transformers_pin="5.17.0", registry_id="cerno-27b-v1.1"),
    Setup("d3", "qwen3.5-hybrid-27b", "reax", True, 1.375, "gr2-qwen-natives-20261121 598cc52",
          "d3 runtime; loop blocks [32,43] and [44,55] at P=2 (24 of 64 layers run twice)", head_files=("decision_config.json", "readout.safetensors"), transformers_pin="5.17.0", registry_id="d3-ultra",
          start_registry=(("vllm-sr/d3-ultra@37fee01926f3de396620e794201b074fb427ac2d", "d3-ultra"),
                          ("Rover00/WeMM-JEV@a463f840c9259ff9139ab02181e01f20aca91b4b", "wemm-jev-27b"))),
)}


def registry_id_for(setup_id: str, start: str | None = None) -> str | None:
    """The registry id serving `setup_id`; `start` (repo@revision of the start the entry descends from) picks the start's
    own front end where one setup has several (Setup.start_registry), else the setup's default registry_id."""
    s = setup(setup_id)
    return dict(s.start_registry).get(start, s.registry_id) if start else s.registry_id


def registry_spec(setup_id: str, start: str | None = None):
    """The engine/registry.py ModelSpec that serves a setup (KeyError while its branch is not merged)."""
    sid = registry_id_for(setup_id, start)
    if sid is None:
        raise KeyError(f"setup {setup_id!r} has no registry id yet (source: {SETUPS[setup_id].source})")
    from engine import registry
    return registry.get(sid)


def setup(setup_id: str) -> Setup:
    if setup_id not in SETUPS:
        raise KeyError(f"unknown setup {setup_id!r}; known: {', '.join(SETUPS)}")
    return SETUPS[setup_id]


# ------------------------------------------------------------------------------------------------ entry -> setup
class SetupError(ValueError):
    """The record cannot be mapped (intake: NEEDS CORRECTION / REFUSED territory). `code` is machine-readable."""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code


class SetupPending(LookupError):
    """The setup depends on an earlier entry or own model whose setup is not known yet (hold, do not refuse)."""


@dataclass
class SetupDecision:
    setup: str
    rule: str                       # "fine-tune" | "merge" | "from-scratch"
    via: str | None                 # repo@revision (or uid:N) of the parent that decided, None for from-scratch
    served: bool                    # the start list says the setup is served (some listed model with this setup has served true)
    trace: list = field(default_factory=list)

    def record(self) -> dict:
        return {"setup": self.setup, "rule": self.rule, "via": self.via, "served": self.served, "trace": list(self.trace)}


def _index(start_list: dict):
    if not isinstance(start_list, dict) or not isinstance(start_list.get("models"), list):
        raise SetupError("bad-list", "start list must be an object with a models list")
    by_spec, served, family_default = {}, {}, {}
    for m in start_list["models"]:
        spec = f"{m['repo']}@{m['revision']}"
        by_spec[spec] = m
        if m.get("setup"):
            served[m["setup"]] = served.get(m["setup"], False) or m.get("served") is True
    for fam, f in (start_list.get("families") or {}).items():
        root = by_spec.get(f.get("root", ""))
        if root and root.get("setup"):
            family_default[fam] = root["setup"]
    return by_spec, served, family_default


def _spec(p: dict) -> str:
    repo, rev = p.get("repo"), p.get("revision")
    if not isinstance(repo, str) or not SPEC_RE.match(repo) or not isinstance(rev, str) or not SHA_RE.match(rev):
        raise SetupError("bad-parent", f"parent needs repo org/name and a 40-hex revision: {p!r}")
    return f"{repo}@{rev}"


def _parent_setup(p: dict, by_spec: dict, known: dict, trace: list, depth: int = 0) -> str:
    if depth > 8:
        raise SetupError("own-depth", "own-model chain deeper than 8")
    kind, spec = p.get("kind"), _spec(p)
    if kind == "list":
        m = by_spec.get(spec)
        if m is None:
            raise SetupError("not-a-start", f"{spec} is not a start on the list (repo and revision must both match)")
        if not m.get("setup"):
            raise SetupError("no-setup", f"start {spec} has no setup on the list")
        trace.append(f"{spec}: start, setup {m['setup']}")
        return m["setup"]
    if kind == "entry":
        uid = p.get("uid")
        for key in (f"uid:{uid}", spec):
            if key in known:
                trace.append(f"{spec} (uid {uid}): earlier entry, setup {known[key]}")
                return known[key]
        raise SetupPending(f"earlier entry uid {uid} ({spec}) has no setup yet")
    if kind == "own":
        if spec in known:
            trace.append(f"{spec}: own model, setup {known[spec]} (known)")
            return known[spec]
        parents = p.get("parents") or []
        if not parents:
            raise SetupError("own-without-parents", f"own model {spec} declares no parents")
        trace.append(f"{spec}: own model, setup from its first named parent (parents of an own model carry no shares)")
        return _parent_setup(parents[0], by_spec, known, trace, depth + 1)
    raise SetupError("bad-parent", f"parent kind must be list, entry or own: {kind!r}")


def setup_for_entry(record: dict, start_list: dict, known: dict | None = None, architecture: str | None = None) -> SetupDecision:
    """The setup an entry is scored in (RULES v2.4 4.2), from its lineage record (reax-lineage/2) and the start list.

    known         {"uid:<n>" | "repo@revision": setup} of earlier entries and own models already assigned a setup
    architecture  the start-list family of the entry's own weights (needed only for from_scratch)
    Raises SetupError (cannot be mapped) or SetupPending (an earlier entry's setup is not known yet)."""
    known = dict(known or {})
    by_spec, served, family_default = _index(start_list)
    trace: list = []
    if not isinstance(record, dict):
        raise SetupError("bad-record", "lineage record must be an object")
    parents = record.get("parents") or []
    if record.get("from_scratch") is True:
        if parents:
            raise SetupError("bad-record", "from_scratch with parents")
        if architecture not in family_default:
            raise SetupError("no-architecture-default", f"no default setup for architecture {architecture!r}")
        s = family_default[architecture]
        trace.append(f"from scratch: default setup of {architecture} = {s}")
        return SetupDecision(s, "from-scratch", None, served.get(s, False), trace)
    if not isinstance(parents, list) or not parents:
        raise SetupError("no-parents", "record declares neither parents nor from_scratch")
    if len(parents) == 1:
        s = _parent_setup(parents[0], by_spec, known, trace)
        return SetupDecision(s, "fine-tune", _label(parents[0]), served.get(s, False), trace)
    shares = []
    for p in parents:
        sh = p.get("share") if isinstance(p, dict) else None
        if not isinstance(sh, (int, float)) or isinstance(sh, bool) or sh != sh:
            raise SetupError("bad-share", f"merge parent without a numeric share: {p!r}")
        shares.append(sh)
    top = max(shares)
    first = shares.index(top)                   # equal shares: the parent named first
    if shares.count(top) > 1:
        trace.append(f"equal largest share {top}: the parent named first decides")
    s = _parent_setup(parents[first], by_spec, known, trace)
    return SetupDecision(s, "merge", _label(parents[first]), served.get(s, False), trace)


def _label(p: dict) -> str:
    return f"uid:{p['uid']}" if p.get("kind") == "entry" and "uid" in p else _spec(p)


def load_list(path) -> dict:
    return json.loads(Path(path).read_text())


def main(argv=None):
    """`python -m engine.setups RECORD.json LIST.json [--architecture FAMILY] [--known KNOWN.json]`: print the decision."""
    import argparse
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("record")
    ap.add_argument("list")
    ap.add_argument("--architecture")
    ap.add_argument("--known")
    a = ap.parse_args(argv)
    known = json.loads(Path(a.known).read_text()) if a.known else None
    try:
        d = setup_for_entry(json.loads(Path(a.record).read_text()), load_list(a.list), known, a.architecture)
    except SetupPending as exc:
        print(json.dumps({"pending": str(exc)}))
        return 3
    except SetupError as exc:
        print(json.dumps({"error": exc.code, "message": str(exc)}))
        return 2
    print(json.dumps(d.record(), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
