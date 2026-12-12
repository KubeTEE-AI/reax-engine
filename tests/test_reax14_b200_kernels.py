# SPDX-License-Identifier: MIT
"""CPU tests of the B200 kernels test path: reax14/reax14-b200-kernels.json against reax14-b200.json, the hash-pinned
`blackwell` requirements and how the Dockerfile installs them, engine/backends/karpo_kernels.py (the opts switch over
karpo-decision's module globals, the refused combinations, the per-call record), and serve.py's off-by-default timing
line. No torch, no GPU: karpo-decision's attention modules are stand-ins with the same attribute names."""
from __future__ import annotations

import copy
import importlib.util
import io
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
R14 = ROOT / "reax14"
if str(R14) not in sys.path:
    sys.path.insert(0, str(R14))

import reax14_core as core  # noqa: E402  (torch-free)
from engine.backends import karpo_kernels as KK  # noqa: E402  (torch-free at import)
from tests.test_reax14_b200_config import _diff  # noqa: E402

B200 = R14 / "reax14-b200.json"
KERNELS = R14 / "reax14-b200-kernels.json"
REQS = R14 / "requirements-blackwell.txt"
DOCKERFILE = R14 / "Dockerfile"

# karpo-decision's `blackwell` extra (pyproject.toml @ c52d3507) at its uv.lock versions, plus the dependencies of
# those packages that torch 2.14.0+cu130 does not already bring (cutlass-dsl's libs, protobuf).
BLACKWELL_PINS = {
    "nvidia-cudnn-frontend": "1.32.1",
    "nvidia-cutlass-dsl": "4.8.1",
    "nvidia-cutlass-dsl-libs-base": "4.8.1",
    "nvidia-cutlass-dsl-libs-core": "4.8.1",
    "nvidia-cutlass-dsl-libs-cu12": "4.8.1",
    "nvidia-cutlass-dsl-libs-cu13": "4.8.1",
    "apache-tvm-ffi": "0.1.15.post2",
    "flash-attn-4": "4.0.0b37",
    "quack-kernels": "0.6.5",
    "torch-c-dlpack-ext": "0.1.5",
    "protobuf": "7.36.2",
}


# ------------------------------------------------------------------------------------------------ config
def test_kernels_config_differs_from_b200_only_in_the_kernel_keys():
    b200, kernels = json.loads(B200.read_text()), json.loads(KERNELS.read_text())
    names = [p["name"] for p in b200["parts"]]
    expected = []
    for n in ("utopia", "karpo"):
        i = names.index(n)
        assert b200["parts"][i]["opts"]["graphs"] is True
        expected += [(("parts", i, "opts", "graphs"), True, False),
                     (("parts", i, "opts", "blackwell_kernels"), KeyError, True),
                     (("parts", i, "opts", "kernel_warm_tokens"), KeyError, 32768)]
    expected.append((("_note_b200_kernels",), KeyError, kernels["_note_b200_kernels"]))
    assert sorted(_diff(b200, kernels), key=repr) == sorted(expected, key=repr)


def test_kernels_config_is_valid_and_passes_the_engine_rules():
    cfg = core.validate_config(json.loads(KERNELS.read_text()))
    for p in cfg["parts"]:
        o = p.get("opts", {})
        if o.get("blackwell_kernels"):
            KK.check_options(True, bool(o.get("graphs")), bool(o.get("triton_attention")), (10, 0))
    assert {p["name"] for p in cfg["parts"] if p.get("opts", {}).get("blackwell_kernels")} == {"utopia", "karpo"}


def test_release_and_b200_configs_leave_the_kernels_off():
    for name in ("reax14-release.json", "reax14-b200.json"):
        cfg = json.loads((R14 / name).read_text())
        assert not any(p.get("opts", {}).get("blackwell_kernels") for p in cfg["parts"]), name


# ------------------------------------------------------------------------------------------------ image
def _requirements():
    text = re.sub(r"\\\n\s*", " ", REQS.read_text())
    out = {}
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip() if not line.lstrip().startswith("--hash") else line.strip()
        if not line:
            continue
        m = re.fullmatch(r"([A-Za-z0-9._-]+)==(\S+)((?:\s+--hash=sha256:[0-9a-f]{64})+)", line)
        assert m, f"not an exact pin with sha256 hashes: {line!r}"
        out[m.group(1)] = (m.group(2), re.findall(r"[0-9a-f]{64}", m.group(3)))
    return out


def test_blackwell_requirements_are_the_exact_pins_with_hashes():
    reqs = _requirements()
    assert {k: v[0] for k, v in reqs.items()} == BLACKWELL_PINS
    assert all(len(h) == 1 for _, h in reqs.values())


def test_dockerfile_installs_the_extra_hash_checked_before_the_cut_off_and_keeps_its_licences():
    text = DOCKERFILE.read_text()
    flat = re.sub(r"\\\n\s*", " ", text)
    install = re.search(r"pip install[^&]*-r /opt/requirements-blackwell.txt", flat)
    assert install, "requirements-blackwell.txt is not installed"
    for flag in ("--no-deps", "--require-hashes", "--only-binary=:all:", "--uploaded-prior-to=2026-11-22T00:00:00Z"):
        assert flag in install.group(0), flag
    assert "COPY reax14/requirements-blackwell.txt /opt/requirements-blackwell.txt" in text
    assert "/licenses/blackwell" in flat
    for dist in BLACKWELL_PINS:
        assert dist.replace("-", "_") in flat, f"licence of {dist} not copied"


def test_kernel_caches_point_at_tmp():
    flat = re.sub(r"\\\n\s*", " ", DOCKERFILE.read_text())
    env = dict(re.findall(r"\b([A-Z_]+)=(\S+)", flat.split("ENV PATH=", 1)[1].split("EXPOSE", 1)[0]))
    for key in ("CUDNN_FRONTEND_COMPILED_CACHE", "FLASH_ATTENTION_CUTE_DSL_CACHE_DIR", "QUACK_CACHE_DIR",
                "CUTE_DSL_CACHE_DIR", "TVM_FFI_CACHE_DIR", "TRITON_CACHE_DIR", "XDG_CACHE_HOME"):
        assert env.get(key, "").startswith("/tmp/"), (key, env.get(key))
    assert env["HOME"] == "/tmp"


# ------------------------------------------------------------------------------------------------ karpo_kernels
class Query:
    def __init__(self, head, dtype="torch.bfloat16"):
        self.shape, self.dtype = (4, 8, head), dtype


def _modules(op="cudnn-op", fa4="fa4-module", fast=True):
    ga = SimpleNamespace(_op=op, padded=lambda q, *a, **k: "padded")
    sa = SimpleNamespace(_fa4=fa4)
    ga.usable = lambda q: fast and ga._op is not None
    sa.usable = lambda q: fast and sa._fa4 is not None
    return ga, sa


@pytest.fixture(autouse=True)
def _fresh_state():
    KK._reset_for_tests()
    yield
    KK._reset_for_tests()


def test_off_clears_the_fast_paths_even_when_the_extra_is_installed():
    ga, sa = _modules()
    assert KK.configure(False, ga, sa) is False
    assert ga._op is None and sa._fa4 is None
    assert not ga.usable(Query(512)) and not sa.usable(Query(256))


def test_on_keeps_the_fast_paths_and_every_part_must_agree():
    ga, sa = _modules()
    assert KK.configure(True, ga, sa) is True
    assert (ga._op, sa._fa4) == ("cudnn-op", "fa4-module")
    assert KK.configure(True, ga, sa) is True                # a second karpo part, same choice
    with pytest.raises(ValueError, match="every karpo part must set the same value"):
        KK.configure(False, ga, sa)


def test_on_without_the_extra_names_what_is_missing():
    ga, sa = _modules(op=None, fa4=None)
    with pytest.raises(ValueError, match="nvidia-cudnn-frontend, flash-attn-4"):
        KK.configure(True, ga, sa)
    KK._reset_for_tests()
    ga, sa = _modules(op="cudnn-op", fa4=None)
    with pytest.raises(ValueError, match="not importable in this image: flash-attn-4$"):
        KK.configure(True, ga, sa)


def test_off_then_on_in_another_process_restores_the_imported_modules():
    ga, sa = _modules()
    KK.configure(False, ga, sa)
    KK._reset_for_tests()                                     # a new process: the saved globals are the cleared ones
    KK._STATE["saved"] = ("cudnn-op", "fa4-module")
    KK._STATE["blackwell"] = True
    assert KK.configure(True, ga, sa) is True and ga._op == "cudnn-op"


@pytest.mark.parametrize(("graphs", "triton", "cap", "match"), [
    (True, False, (10, 0), "graphs with blackwell_kernels"),
    (False, True, (10, 0), "triton_attention"),
    (False, False, (12, 0), "sm_100 GPU"),
    (False, False, (9, 0), "sm_100 GPU"),
])
def test_refused_combinations(graphs, triton, cap, match):
    with pytest.raises(ValueError, match=match):
        KK.check_options(True, graphs, triton, cap)


def test_allowed_combinations():
    KK.check_options(True, False, False, (10, 0))
    KK.check_options(True, False, False, (10, 3))            # B300 class
    KK.check_options(True, False, False, None)               # no GPU visible (CPU checks)
    KK.check_options(False, True, True, (12, 0))             # off: the old rules elsewhere apply


def test_observe_records_the_choice_and_restores_the_modules():
    ga, sa = _modules()
    KK.configure(True, ga, sa)
    usable_g, usable_s, padded = ga.usable, sa.usable, ga.padded
    with KK.observe(ga, sa) as seen:
        for _ in range(3):
            assert ga.usable(Query(512)) and sa.usable(Query(256))
    assert (ga.usable, sa.usable, ga.padded) == (usable_g, usable_s, padded)
    s = KK.summarize(seen)
    assert s["global"] == "cudnn-frost-sdpa" and s["sliding"] == "flash-attn-4"
    assert s["global_calls"] == 3 and s["global_query"] == ["torch.bfloat16/d512"]
    assert s["sliding_query"] == ["torch.bfloat16/d256"] and "global_in_graphs" not in s


def test_observe_reports_the_fallbacks_and_the_graph_pass():
    ga, sa = _modules()
    KK.configure(False, ga, sa)
    with KK.observe(ga, sa) as seen:
        ga.usable(Query(512)); sa.usable(Query(256)); ga.padded(Query(512))
    s = KK.summarize(seen)
    assert s["global"] == "memory-efficient-sdpa" and s["sliding"] == "fa2-varlen"
    assert s["global_in_graphs"] == "memory-efficient-sdpa (padded)"


def test_summarize_edge_cases():
    assert KK.summarize([]) == {"global": "not-called", "sliding": "not-called"}
    mixed = [("global", True, "torch.bfloat16", 512), ("global", False, "torch.float32", 512)]
    assert KK.summarize(mixed)["global"] == "mixed"
    assert KK.summarize(mixed, triton_global=True)["global"] == "triton-global (sm_120)"


def test_observe_restores_on_error():
    ga, sa = _modules()
    before = (ga.usable, sa.usable, ga.padded)
    with pytest.raises(RuntimeError):
        with KK.observe(ga, sa):
            raise RuntimeError("forward failed")
    assert (ga.usable, sa.usable, ga.padded) == before


def test_package_versions_lists_every_kernel_package():
    v = KK.package_versions()
    assert set(v) == set(KK.KERNEL_PACKAGES)
    assert all(x is None or isinstance(x, str) for x in v.values())


# ------------------------------------------------------------------------------------------------ serve timing
def _load_serve():
    spec = importlib.util.spec_from_file_location("reax14_serve_kernels", R14 / "serve.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


serve = _load_serve()

QUESTIONS = {"paid": {"type": "noul", "instructions": "Is the customer on a paid plan?"}}
DIAGNOSTICS = {
    "coverage": "all",
    "parts": {"utopia": {"status": "used", "tokens": 130, "tta": False, "reads": 1, "pack": "serve"},
              "d3u": {"status": "used", "tokens": 110, "tta": False, "reads": 1, "pack": "serve"}},
    "weights_used": {"utopia": 0.5, "d3u": 0.5},
    "timings_ms": {"encode_ms": 3.21, "utopia_ms": 40.04, "d3u_ms": 35.55, "total_ms": 44.44},
    "peak_allocated_bytes": 123, "peak_reserved_bytes": 456,
}


class FakeEngine:
    def __call__(self, state, questions):
        return ({"model": "reax14", "answers": {"paid": {"type": "noul", "noul": 0.9}}}, copy.deepcopy(DIAGNOSTICS))


def _infer(monkeypatch, timings):
    err = io.StringIO()
    monkeypatch.setattr(serve.sys, "stderr", err)
    out = serve.EngineService(FakeEngine(), timings=timings).infer({"state": "ticket", "questions": QUESTIONS})
    return out, err.getvalue()


def test_timings_off_by_default_change_nothing(monkeypatch):
    monkeypatch.delenv(serve.TIMINGS_ENV, raising=False)
    assert serve.EngineService(FakeEngine()).timings is False
    off, log = _infer(monkeypatch, False)
    assert log == ""
    on, log_on = _infer(monkeypatch, True)
    assert on == off                                          # the response body is the same with timings on
    assert log_on.startswith("reax14-timing ")


def test_timings_env_switch(monkeypatch):
    monkeypatch.setenv(serve.TIMINGS_ENV, "1")
    assert serve.EngineService(FakeEngine()).timings is True
    monkeypatch.setenv(serve.TIMINGS_ENV, "true")             # only "1" turns it on
    assert serve.EngineService(FakeEngine()).timings is False


def test_timing_line_has_the_engine_breakdown_and_no_request_content(monkeypatch):
    _, log = _infer(monkeypatch, True)
    line = log.strip().splitlines()
    assert len(line) == 1
    rec = json.loads(line[0].split(" ", 1)[1])
    assert {"server_ms", "lock_wait_ms", "engine_ms"} <= set(rec)
    assert rec["encode_ms"] == 3.2 and rec["utopia_ms"] == 40.0 and rec["total_ms"] == 44.4
    assert rec["peak_allocated_bytes"] == 123 and rec["peak_reserved_bytes"] == 456 and rec["max_part_tokens"] == 130
    assert "ticket" not in log and "paid" not in log


def test_timing_record_tolerates_missing_diagnostics():
    assert serve.timing_record(None, 1.26, 0.04, 1.0) == {"server_ms": 1.3, "lock_wait_ms": 0.0, "engine_ms": 1.0}
    rec = serve.timing_record({"timings_ms": {"x": True, "y": "7"}, "parts": {"a": {"tokens": True}}}, 1, 0, 1)
    assert set(rec) == {"server_ms", "lock_wait_ms", "engine_ms"}
