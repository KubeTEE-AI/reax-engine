# SPDX-License-Identifier: MIT
"""REAX14_PROFILE (engine/req_profile.py): off by default and a no-op then; on, it records per part the planning, each
backend call (items, tokens, sections, notes) and the thread's CPU time, from each part's own thread; answers are the
same with it on and off; the serve line carries clocks and counts only. CPU only (fake parts); the GPU-side check is
bench/reax14_profile_ab.py."""
from __future__ import annotations

import io
import json
import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
R14 = ROOT / "reax14"
for p in (str(R14), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from tests import test_reax14 as T  # noqa: E402  (fake backends, kit stand-in)
from tests.test_reax14_b200_kernels import serve, FakeEngine, QUESTIONS  # noqa: E402

import reax14_core as core  # noqa: E402
import reax14_parts as parts_mod  # noqa: E402
from engine import req_profile as RP  # noqa: E402


@pytest.fixture(autouse=True)
def _profile_off_after():
    yield
    RP.set_enabled(False)
    RP.end_request()


class SectionFake(T.FakeBackend):
    """A fake part whose run() reports sections and notes the way the GPU backends do."""

    def run(self, batch):
        with RP.section("pack"):
            pass
        with RP.section("forward"):
            with RP.section("embed_host"):
                pass
        RP.note("graph", "eager")
        RP.sync("gpu_wait")                       # no torch here: must be a no-op
        with RP.section("d2h"):
            pass
        return super().run(batch)


def _ensemble(parallel: bool):
    parts = [T.part("utopia", SectionFake(seed=1)), T.part("karpo", SectionFake(seed=2)), T.part("d3u", SectionFake(seed=3))]
    run = None
    if parallel:
        run = parts_mod.thread_parallel(ThreadPoolExecutor(2))
        run.stream_groups = [["utopia", "karpo"], ["d3u"]]
    ens = core.Ensemble(parts, parallel=run)
    ens.plan_threads = parallel
    return ens


def _call(ens):
    RP.begin_request()
    try:
        return ens("state text", T.QS)
    finally:
        rec = RP.end_request()
        _call.last = rec


def test_off_by_default_and_hooks_do_nothing(monkeypatch):
    monkeypatch.delenv(RP.PROFILE_ENV, raising=False)
    import importlib
    fresh = importlib.reload(RP)
    assert fresh.enabled() is False
    assert fresh.begin_request() is None and fresh.end_request() is None
    with fresh.part("x"), fresh.call(1, 2), fresh.section("y"):
        fresh.note("k", 1)
        fresh.add("z", 0.1)
        fresh.sync()
    assert fresh.end_request() is None


@pytest.mark.parametrize("parallel", [False, True])
def test_answers_identical_on_and_off(parallel):
    RP.set_enabled(False)
    off, prov_off = _call(_ensemble(parallel))
    assert _call.last is None
    RP.set_enabled(True)
    on, prov_on = _call(_ensemble(parallel))
    assert on == off
    assert prov_on["part_probabilities"] == prov_off["part_probabilities"]
    assert _call.last is not None


def test_record_has_planning_calls_sections_and_threads():
    RP.set_enabled(True)
    _call(_ensemble(True))
    rec = _call.last
    assert {"wall_ms", "process_cpu_ms", "parts"} <= set(rec)
    assert set(rec["parts"]) == {"utopia", "karpo", "d3u"}
    for name, p in rec["parts"].items():
        assert {"plan_ms", "plan_cpu_ms", "run_ms", "run_cpu_ms", "start_ms", "thread", "calls"} <= set(p), name
        assert p["calls"], name
        c = p["calls"][0]
        assert c["items"] >= 1 and c["tokens"] >= 1 and "wall_ms" in c and "cpu_ms" in c
        s = c["sections_ms"]
        assert {"pack", "forward", "embed_host", "d2h"} <= set(s) and s["pack_n"] >= 1
        assert "gpu_wait" not in s                 # sync() without torch records nothing
        assert c["graph"] == "eager"
    # one stream group's parts run one after another on one thread (the pool may reuse it for the other group)
    assert rec["parts"]["utopia"]["thread"] == rec["parts"]["karpo"]["thread"]
    assert rec["parts"]["karpo"]["start_ms"] >= rec["parts"]["utopia"]["start_ms"]


def test_sections_outside_a_part_or_request_are_ignored():
    RP.set_enabled(True)
    with RP.section("lost"):
        RP.note("lost", 1)
    RP.begin_request()
    with RP.section("lost"):
        pass
    assert RP.end_request()["parts"] == {}


def test_threads_keep_their_own_part():
    RP.set_enabled(True)
    req = RP.begin_request()
    barrier = threading.Barrier(2)

    def worker(name):
        with RP.part(name), RP.call(1, 10):
            barrier.wait()
            with RP.section("only_" + name):
                pass
            RP.note("who", name)

    th = [threading.Thread(target=worker, args=(n,)) for n in ("a", "b")]
    for h in th:
        h.start()
    for h in th:
        h.join()
    rec = RP.end_request()
    assert req is not None
    for n in ("a", "b"):
        c = rec["parts"][n]["calls"][0]
        assert c["who"] == n and set(k for k in c["sections_ms"] if not k.endswith("_n")) == {"only_" + n}


def test_note_repeats_collect_and_add_accumulates():
    RP.set_enabled(True)
    RP.begin_request()
    with RP.part("p"), RP.call(2, 20):
        RP.note("graph", "replay")
        RP.note("graph", "eager")
        RP.add("meta", 0.001)
        RP.add("meta", 0.002)
    c = RP.end_request()["parts"]["p"]["calls"][0]
    assert c["graph"] == ["replay", "eager"]
    assert c["sections_ms"]["meta"] == pytest.approx(3.0) and c["sections_ms"]["meta_n"] == 2


def test_environment_and_microbench_without_cuda(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    env = RP.environment()
    assert env["os_cpu_count"] and "env" in env and "torch" not in env
    assert RP.microbench() == {"skipped": "no CUDA"}


def test_trace_summary_counts_api_calls():
    ev = lambda key, n, cpu, dev=0.0, dt=None: types.SimpleNamespace(key=key, count=n, cpu_time_total=cpu,
                                                                    self_device_time_total=dev, device_type=dt)
    prof = types.SimpleNamespace(key_averages=lambda: [ev("cudaLaunchKernel", 1500, 30000.0),
                                                        ev("cudaStreamSynchronize", 4, 900.0),
                                                        ev("some_kernel", 1500, 0.0, 12000.0, "DeviceType.CUDA"),
                                                        ev("aten::add", 10, 50.0)])
    out = RP.trace_summary(prof)
    assert out["api"] == {"cudaLaunchKernel": {"n": 1500, "cpu_us": 30000.0}, "cudaStreamSynchronize": {"n": 4, "cpu_us": 900.0}}
    assert out["gpu_kernels"] == 1500 and out["gpu_kernel_us"] == 12000.0


def test_trace_every_parses(monkeypatch):
    monkeypatch.setenv(RP.TRACE_ENV, "50")
    assert RP.trace_every() == 50
    monkeypatch.setenv(RP.TRACE_ENV, "x")
    assert RP.trace_every() == 0


# ------------------------------------------------------------------------------------------------ serve line
class ProfiledEngine(FakeEngine):
    def __call__(self, state, questions):
        response, diag = super().__call__(state, questions)
        diag["profile"] = {"seq": 7, "wall_ms": 1.0, "parts": {"d3u": {"run_ms": 0.5, "calls": []}}}
        return response, diag


def test_serve_writes_the_profile_line_only_when_the_engine_profiled(monkeypatch):
    err = io.StringIO()
    monkeypatch.setattr(serve.sys, "stderr", err)
    plain = serve.EngineService(FakeEngine(), timings=True).infer({"state": "ticket", "questions": QUESTIONS})
    assert "reax14-profile" not in err.getvalue()
    err.truncate(0), err.seek(0)
    prof = serve.EngineService(ProfiledEngine(), timings=True).infer({"state": "ticket", "questions": QUESTIONS})
    assert prof == plain                                       # same response body
    lines = err.getvalue().strip().splitlines()
    timing = json.loads(lines[0].split(" ", 1)[1])
    profile = json.loads(lines[1].split(" ", 1)[1])
    assert lines[1].startswith("reax14-profile ") and timing["seq"] == profile["seq"] == 7
    assert "ticket" not in err.getvalue() and "paid" not in err.getvalue()
    assert "profile" not in json.dumps(prof)                  # never in the HTTP response


def test_load_record_names_scheduling_graphs_and_packing():
    cfg = json.loads((R14 / "reax14-b200.json").read_text())
    parts = []
    for p in cfg["parts"]:
        fin = {"graphs_buckets": 256, "graphs_max_tokens": 8192, "capture_s": 300.0} if p["name"] != "d3u" else {}
        opts = dict(p.get("opts", {}))
        parts.append(core.Part(name=p["name"], backend=None, weight=1.0, model=p["model"], precision=p["precision"],
                               info={"options": opts, "finalize": fin}, pack=p.get("pack", "serve"),
                               max_pack_tokens=p.get("max_pack_tokens", 0), max_item_tokens=p.get("max_item_tokens", 0)))
    run = parts_mod.thread_parallel(ThreadPoolExecutor(2))
    run.stream_groups = cfg["stream_groups"]
    ens = core.Ensemble(parts, parallel=run)
    rec = parts_mod.profile_load_record(cfg, parts, ens)
    assert rec["stream_groups"] == [["utopia", "karpo"], ["d3u"]] and rec["parallel_plan"] is True
    assert rec["parts"]["utopia"]["graphs"]["graphs_buckets"] == 256 and rec["parts"]["utopia"]["stream_group"] == 0
    d3u = rec["parts"]["d3u"]
    assert d3u["graphs"] == "eager backend (no CUDA graphs)" and d3u["stream_group"] == 1
    assert d3u["mlp_chunk"] == 24576 and d3u["max_pack_tokens"] == 24576 and d3u["state_once"]["shared_until"] == 64
    assert "os_cpu_count" in rec["environment"]


# ------------------------------------------------------------------------------------------------ engine-level request record
def _engine_with(ens):
    from reax14_engine import Reax14Engine
    cfg = json.loads((R14 / "reax14-b200.json").read_text())
    return Reax14Engine(config=str(R14 / "reax14-b200.json"), ensemble=ens) if cfg else None


def test_engine_attaches_the_profile_with_a_sequence_number():
    eng = _engine_with(_ensemble(False))
    RP.set_enabled(False)
    _, prov = eng("state text", T.QS)
    assert "profile" not in prov
    RP.set_enabled(True)
    _, p1 = eng("state text", T.QS)
    _, p2 = eng("state text", T.QS)
    assert p2["profile"]["seq"] == p1["profile"]["seq"] + 1
    assert set(p1["profile"]["parts"]) == {"utopia", "karpo", "d3u"}


def test_a_trace_that_cannot_start_never_fails_the_request(monkeypatch):
    class BrokenProfiler:
        def __init__(self, **kw):
            pass

        def __enter__(self):
            raise RuntimeError("CUPTI unavailable")

    cuda = types.SimpleNamespace(is_available=lambda: True, reset_peak_memory_stats=lambda: None,
                                 max_memory_allocated=lambda: 1, max_memory_reserved=lambda: 2,
                                 current_stream=lambda: types.SimpleNamespace(synchronize=lambda: None))
    fake_torch = types.SimpleNamespace(cuda=cuda, profiler=types.SimpleNamespace(
        profile=BrokenProfiler, ProfilerActivity=types.SimpleNamespace(CPU=0, CUDA=1)))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setenv(RP.TRACE_ENV, "1")
    eng = _engine_with(_ensemble(False))
    RP.set_enabled(True)
    resp, prov = eng("state text", T.QS)
    assert resp["answers"] and prov["profile"]["trace"] == {"error": "start: CUPTI unavailable"}
