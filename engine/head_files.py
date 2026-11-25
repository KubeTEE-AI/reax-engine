"""Head files of a native setup (RULES v2.5 4.2): which file a scored model's readout / decision config is read from.

A setup whose author ships a separate head file (karpo: readout.safetensors + decision_config.json) reads it from the SCORED
model's directory. When the scored model does not ship it, the setup's source model's file is used: it must be given as a
directory (`head_dir`, or the environment variable REAX_HEAD_DIR) and must hash to the pinned sha256 of the source model
(manifests/<setup>-<rev>.sha256). Anything else (no file anywhere, a source file that is not the pinned one, a file of the
wrong shape / dtype / template) is refused with an "incompatible setup" error. There is no silent fallback: a scored model
with its own head file never falls back, and the provenance of every head file is recorded (`HeadFile.origin`).

Every native setup that reads per-model files besides the weights (rules v2.5-v2.7 4.2) declares its source model in SOURCES:
the start's repo@revision and the sha256 of each head file at that revision (HF LFS oid, or the sha256 of the git blob whose
git oid equals the HF tree entry). Small JSON head files of the source are shipped with the engine (engine/head_sources/<setup
registry id>/, byte copies of the pinned files, Apache-2.0 like their repos) and are the default source directory, so a
fine-tune without its own JSON head file needs no download; a binary head file (readout.safetensors, head.pt) still needs
`head_dir` / $REAX_HEAD_DIR. Every source file, bundled or given, must hash to its pin. Files that are plain weights (an
lm_head inside the safetensors shards) are NOT head files: those setups read their readout from the scored weights.
Stdlib only.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import struct
from dataclasses import dataclass
from pathlib import Path

ENV_HEAD_DIR = "REAX_HEAD_DIR"


class IncompatibleSetup(ValueError):
    """The scored model cannot be served in this setup (message starts with 'incompatible setup: ')."""

    def __init__(self, message: str):
        super().__init__(f"incompatible setup: {message}")


@dataclass(frozen=True)
class HeadFile:
    name: str
    path: Path
    origin: str          # "model" (the scored model's own file) | "source" (the setup's source model, sha256-pinned)
    sha256: str

    def record(self) -> dict:
        return {"name": self.name, "path": str(self.path), "origin": self.origin, "sha256": self.sha256}


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve(model_dir, name: str, *, source_spec: str, source_sha256: dict | None, head_dir=None,
            bundled_dir=None) -> HeadFile:
    """The head file `name` for the scored model in `model_dir`.

    source_spec    repo@revision of the setup's source model (for the messages)
    source_sha256  {file name: sha256} pinned for the source model's files; None = do not check (tests only)
    head_dir       directory holding the source model's head files; default: $REAX_HEAD_DIR
    bundled_dir    the engine's own copy of the source's small head files (engine/head_sources/<id>), used when head_dir
                   (or $REAX_HEAD_DIR) is not given or does not hold `name`; its files are checked against the pins too"""
    own = Path(model_dir) / name
    if own.is_file():
        return HeadFile(name, own, "model", sha256_file(own))
    head_dir = head_dir if head_dir is not None else os.environ.get(ENV_HEAD_DIR) or None
    if bundled_dir is not None and (Path(bundled_dir) / name).is_file() and (
            head_dir is None or not (Path(head_dir) / name).is_file()):
        head_dir = bundled_dir
    if head_dir is None:
        raise IncompatibleSetup(f"{model_dir} has no {name} and no source head directory was given (the setup's source "
                                f"model {source_spec}: pass head_dir or set {ENV_HEAD_DIR})")
    src = Path(head_dir) / name
    if not src.is_file():
        raise IncompatibleSetup(f"{model_dir} has no {name}, and the source head directory {head_dir} has none either "
                                f"(expected {source_spec}'s {name})")
    digest = sha256_file(src)
    if source_sha256 is not None:
        want = source_sha256.get(name)
        if want is None or digest != want:
            raise IncompatibleSetup(f"{src} is not {source_spec}'s {name} (sha256 {digest[:16]}..., pinned "
                                    f"{(want or 'none')[:16]}...)")
    return HeadFile(name, src, "source", digest)


def pinned_sha256(manifest, names) -> dict:
    """{name: sha256} for `names` from a sha256sum-style manifest (KeyError if one is missing)."""
    rows = {}
    for line in Path(manifest).read_text().splitlines():
        parts = line.split()
        if len(parts) == 2:
            rows[parts[1].lstrip("*")] = parts[0]
    return {n: rows[n] for n in names}


# ------------------------------------------------------------------------------------------------ setup sources (pins)
BUNDLED_ROOT = Path(__file__).resolve().parent / "head_sources"


@dataclass(frozen=True)
class Source:
    """The head files of one setup's source model (the start whose setup an entry gets)."""
    key: str                # registry id of the start's setup (= the directory under engine/head_sources/)
    spec: str               # repo@revision
    sha256: dict            # {head file name: sha256 at that revision}
    bundled: tuple = ()     # names shipped in engine/head_sources/<key>/ (small JSON files)

    def bundled_dir(self):
        return BUNDLED_ROOT / self.key if self.bundled else None

    def resolve(self, model_dir, name: str, *, head_dir=None) -> HeadFile:
        if name not in self.sha256:
            raise KeyError(f"{name} is not a head file of {self.spec}")
        return resolve(model_dir, name, source_spec=self.spec, source_sha256=self.sha256, head_dir=head_dir,
                       bundled_dir=self.bundled_dir() if name in self.bundled else None)


_KL1 = {"temperatures.json": "463a46c5ea253649bd5f43809655637d2d41939e503c81ddd01b28355d736f62"}
SOURCES: dict[str, Source] = {s.key: s for s in (
    # Gemma-4 31B line (KnowLine front end): per-type temperatures, read by serve_knowline.sh --temperatures <repo>/temperatures.json
    Source("knowline-31b-gen1", "PelaAI/KnowLine-31B-Gen1@7d21f7832d0db289f533cd0c22b2cc604cd925d5", _KL1, ("temperatures.json",)),
    Source("knowline-31b-gen1.5", "PelaAI/KnowLine-31B-Gen1.5@35e7d7a9073c83151a35b1ff93c4ba1b474e78e2", _KL1, ("temperatures.json",)),
    Source("knowline-31b-gen2", "PelaAI/KnowLine-31B-Gen2@fd99a9ed2255d8a67dd47a44cc429e638f611593",
           {"temperatures.json": "9b4e8ed4e27a8f75047d6a19802180e45088105c5c0b7a56a44a93e57c990fe8"}, ("temperatures.json",)),
    # Turion v2: per-type temperatures + prompt layout (predictor.from_dir reads both from the model dir)
    Source("turion-jev-31b", "turion-ai/turion-jev-31b@b32ba16788b8238365c4532d8a4a164af3cb5289",
           {"calibration.json": "1825117d4747b226bf2036ebefe2142dfe573b2e680b6f05d7b3eb4d08ee0820",
            "prompt_config.json": "f1b59802afc6b1842203ef8a12329c9fcb010a5980c4ec08ef2e5619486411e8"},
           ("calibration.json", "prompt_config.json")),
    # Logits Sigma v5: the merged checkpoint's merge.json carries the adapter's decision_config (layout v5, causal)
    Source("logits-sigma-1", "logitshq/Logits-Sigma-1@5ee69b5ace03c6bdd4e3391ac722993baa7c8d2d",
           {"merge.json": "bc4421144f938c10db37b021b289c652ef67c37b5bbf7e837d4061ac6292ab08"}, ("merge.json",)),
    # Qwen 3.8 27B line
    Source("jeffan-27b-1211", "tattrongvu/Jeffan-27B-1211@f0ce7043ca32ebfe6613615e573a5010bda7228a",
           {"dm_config.json": "580d115f34fbff5c3eef547672b6e99f04b2508fbdde8a12ca7d46575e6f4a21"}, ("dm_config.json",)),
    Source("cerno-27b-v1.1", "apertixai/cerno-27b-v1.1@9dc1b3b3385544b3e3c28a082c9a5c1c38a0aea4",
           {"decider_config.json": "c883429a0ffa5b7f7e9cd933e03da00d84cc3b4af90b04bdeadc73e4fb6d0bee"}, ("decider_config.json",)),
    Source("d3-ultra", "vllm-sr/d3-ultra@37fee01926f3de396620e794201b074fb427ac2d",
           {"decision_config.json": "607d50a77332e19b45bb014f0ca3749b78f64a147d016bdec61f40167d08f784",
            "readout.safetensors": "a60b7a43b4d5698c426338695daf1ce02d6e8c536ce56a980664330246ee88d7"}, ("decision_config.json",)),
    Source("wemm-jev-27b", "Rover00/WeMM-JEV@a463f840c9259ff9139ab02181e01f20aca91b4b",
           {"decision_config.json": "fe87936d3fb4fe012b790098ea8b06e5fb74aca8cd985695706e8d5897129f03",
            "readout.safetensors": "cda91c34d2564ddc922415adcf0c83ade766618ccceb3dfac2050d1877dac298"}, ("decision_config.json",)),
)}
# The start head files the engine does NOT ship: what a scored model without its own file needs as $REAX_HEAD_DIR. karpo, sieve and onejev
# keep their pins in their contract modules (copied here; tests/test_head_sources.py checks every value against them); for the SOURCES setups
# these are the names that are not bundled (the d3 / WeMM readout.safetensors). The preview runner fetches them from the start's repo at the
# pinned revision when the scored model lacks the file, checks the sha256 and starts the engine with REAX_HEAD_DIR (docs/HEAD-FILES.md).
_START_OWN: dict[str, tuple] = {
    "karpo-decision-31b": ("MachinePulseAI/karpo-decision-31B@b8e6fd7463cea8662c556d6257955d7ef9c10d19",
                           {"readout.safetensors": "ccb630d849aed395b9a61cf72cd375cf6f91ccd133998df691cc7185aa82b90a",
                            "decision_config.json": "9a4502700d4aca2d277d177d45d886c5e7525c71e5c483bba77f115b4a7f13af"}),
    "sieve-31b-v3": ("sthanika-ai/Sieve-31B-v3@8fcee858f7f20a50bfa3c8f984c22adb3cbb46a2",
                     {"head.pt": "75b2073d12876068d15eca8dfc606c0e666979f5bef8e767fe478803a126ae0c"}),
    "onejev1.6g-31b": ("OmniJev/OneJev1.6g-31B@d6aa28a588ca189eef96daeb5afab1af632193e5",
                       {"decision_config.json": "eb519ccf59b088399d08a3b34c5f98c4d29605276f028f9eb1a23c5f81016c13"}),
}


def start_sources(registry_id: str) -> list:
    """[{"name", "repo", "revision", "sha256"}, ...]: the start's head files for `registry_id` that the engine does not bundle
    ([] when it bundles them all or the setup reads none). Stdlib only (the preview runner loads this file without torch)."""
    if registry_id in _START_OWN:
        spec, pins = _START_OWN[registry_id]
        bundled = ()
    elif registry_id in SOURCES:
        src = SOURCES[registry_id]
        spec, pins, bundled = src.spec, src.sha256, src.bundled
    else:
        return []
    repo, _, revision = spec.partition("@")
    return [{"name": n, "repo": repo, "revision": revision, "sha256": d} for n, d in pins.items() if n not in bundled]


# setups whose backend reads no per-model file besides the weights / tokenizer / config.json (documented, tested):
#   copernicus-31b  the source ships no temperatures.json and the DI ran copernicus_server.py without --temperatures (T = 1)
NO_HEAD_FILES = ("copernicus-31b",)


def source(key: str) -> Source:
    return SOURCES[key]


# ------------------------------------------------------------------------------------------------ format checks
def refuse(hf: HeadFile, why: str):
    raise IncompatibleSetup(f"{hf.path} ({hf.origin}): {why}")


def load_json_object(hf: HeadFile) -> dict:
    """The head file as a JSON object; anything else (not UTF-8 JSON, not an object) is an incompatible setup."""
    try:
        value = json.loads(hf.path.read_bytes().decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        refuse(hf, f"not a JSON file ({exc})")
    if not isinstance(value, dict):
        refuse(hf, f"must be a JSON object, not {type(value).__name__}")
    return value


def positive_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def type_temperatures(hf: HeadFile, value, *, types=("noul", "choice", "score")) -> dict:
    """{question type: T} with T a positive finite number, keys among `types` (the authors' documented format)."""
    if not isinstance(value, dict) or set(value) - set(types) or not all(positive_number(v) for v in value.values()):
        refuse(hf, f"temperatures must map question types {'/'.join(types)} to positive numbers, got {value!r}"[:300])
    return {k: float(v) for k, v in value.items()}


SAFETENSORS_DTYPES = ("F32", "BF16", "F16")   # rules 2.4: unquantised safetensors (bf16, fp16 or fp32)


def safetensors_header(hf: HeadFile) -> dict:
    """{tensor name: {"dtype", "shape", ...}} of a safetensors head file (header only; stdlib)."""
    try:
        with open(hf.path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            if not 0 < n <= 100 << 20:
                raise ValueError(f"header length {n}")
            header = json.loads(f.read(n).decode("utf-8"))
        size = hf.path.stat().st_size
    except (OSError, struct.error, UnicodeDecodeError, ValueError) as exc:
        refuse(hf, f"not a safetensors file ({exc})")
    header.pop("__metadata__", None)
    if not isinstance(header, dict) or not all(isinstance(v, dict) and "dtype" in v and "shape" in v for v in header.values()):
        refuse(hf, "not a safetensors file (bad header)")
    if max((v.get("data_offsets") or [0, 0])[1] for v in header.values()) + 8 + n > size:
        refuse(hf, "safetensors data is truncated")
    return header


def check_readout(hf: HeadFile, rows: int, hidden: int, dtypes=SAFETENSORS_DTYPES) -> str:
    """One tensor 'weight' of shape (rows, hidden) and an allowed dtype; returns the dtype."""
    header = safetensors_header(hf)
    if set(header) != {"weight"}:
        refuse(hf, f"holds {sorted(header)[:4]}, not one 'weight' tensor")
    w = header["weight"]
    if list(w["shape"]) != [rows, hidden] or w["dtype"] not in dtypes:
        refuse(hf, f"readout is {w['shape']} {w['dtype']}, this setup needs [{rows}, {hidden}] in {'/'.join(dtypes)}")
    return w["dtype"]
