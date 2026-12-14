# SPDX-License-Identifier: MIT
"""Per-request profiling of the reax14 parts (off by default; REAX14_PROFILE=1).

Where a request's time goes inside each part: host-side planning (tokenize / pack), each backend call's sections (pack
build and copy to the GPU, host-table embedding lookup, forward enqueue, readout enqueue, the wait for the GPU, the copy
back), whether a CUDA graph replayed or the eager path ran (and the bucket), and per part the thread's CPU time next to
its wall time (a part whose wall time is far above its CPU time and above its GPU wait was waiting for the interpreter
lock or the driver). Only clocks are read: no tensor is created, read or changed, so answers are bit-identical with
profiling on or off. The one GPU-side action is `sync()`, a synchronize of the current stream placed immediately before a
copy to the host that already waits for that stream, so it splits that wait from the copy and changes no result.

Thread model: each part runs on one host thread at a time (reax14_core: a stream group's parts run one after another on
one thread, groups in parallel), so the part being timed is thread-local; sections outside a part are ignored.

`set_enabled()` switches it at run time (bench/reax14_profile_ab.py runs the same rows with it on and off in one process
and compares the answers bit for bit)."""
from __future__ import annotations

import contextlib
import os
import sys
import threading
import time

PROFILE_ENV = "REAX14_PROFILE"
TRACE_ENV = "REAX14_PROFILE_TRACE_EVERY"     # N > 0: also aggregate a torch.profiler trace of every Nth request

_enabled = os.environ.get(PROFILE_ENV) == "1"
_local = threading.local()
_lock = threading.Lock()


def enabled() -> bool:
    return _enabled


def set_enabled(on: bool) -> None:
    global _enabled
    _enabled = bool(on)


def trace_every() -> int:
    try:
        return max(0, int(os.environ.get(TRACE_ENV, "0")))
    except ValueError:
        return 0


def _ms(seconds: float) -> float:
    return round(1000.0 * seconds, 3)


class Request:
    """One request's record: {"parts": {name: {...}}, ...}; parts are filled from their own threads."""

    def __init__(self):
        self.t0 = time.perf_counter()
        self.cpu0 = time.process_time()
        self.parts: dict = {}

    def part_record(self, name: str) -> dict:
        with _lock:
            return self.parts.setdefault(name, {"calls": []})

    def finish(self) -> dict:
        wall = time.perf_counter() - self.t0
        return {"wall_ms": _ms(wall), "process_cpu_ms": _ms(time.process_time() - self.cpu0), "parts": self.parts}


_current_request: Request | None = None


def begin_request() -> Request | None:
    """Start a request record (None when profiling is off). One request at a time (the engine holds its lock)."""
    global _current_request
    _current_request = Request() if _enabled else None
    return _current_request


def end_request() -> dict | None:
    global _current_request
    req, _current_request = _current_request, None
    return req.finish() if req is not None else None


@contextlib.contextmanager
def plan(name: str):
    """Time one part's host planning (prompt rendering, tokenization, packing plan) on the calling thread."""
    req = _current_request
    if req is None:
        yield
        return
    t, c = time.perf_counter(), time.thread_time()
    try:
        yield
    finally:
        rec = req.part_record(name)
        rec["plan_ms"] = _ms(time.perf_counter() - t)
        rec["plan_cpu_ms"] = _ms(time.thread_time() - c)


@contextlib.contextmanager
def part(name: str):
    """Mark this thread as running part `name` for the block (its GPU work: every backend call)."""
    req = _current_request
    if req is None:
        yield
        return
    rec = req.part_record(name)
    prev = getattr(_local, "part", None)
    _local.part = rec
    t, c = time.perf_counter(), time.thread_time()
    rec["start_ms"] = _ms(t - req.t0)
    try:
        yield
    finally:
        rec["run_ms"] = _ms(time.perf_counter() - t)
        rec["run_cpu_ms"] = _ms(time.thread_time() - c)
        rec["thread"] = threading.current_thread().name
        _local.part = prev


@contextlib.contextmanager
def call(items: int, tokens: int):
    """One backend run() call of the current part: its sections and notes go into this call's record."""
    rec = getattr(_local, "part", None)
    if rec is None:
        yield
        return
    c = {"items": int(items), "tokens": int(tokens), "sections_ms": {}}
    rec["calls"].append(c)
    prev = getattr(_local, "call", None)
    _local.call = c
    t, cpu = time.perf_counter(), time.thread_time()
    try:
        yield
    finally:
        c["wall_ms"] = _ms(time.perf_counter() - t)
        c["cpu_ms"] = _ms(time.thread_time() - cpu)
        _local.call = prev


def _current_call() -> dict | None:
    if _current_request is None:
        return None
    return getattr(_local, "call", None)


@contextlib.contextmanager
def section(name: str):
    """Add the block's wall time to the current call's section `name` (summed over repeats; `name`_n counts them)."""
    c = _current_call()
    if c is None:
        yield
        return
    t = time.perf_counter()
    try:
        yield
    finally:
        s = c["sections_ms"]
        s[name] = round(s.get(name, 0.0) + 1000.0 * (time.perf_counter() - t), 3)
        s[name + "_n"] = s.get(name + "_n", 0) + 1


def add(name: str, seconds: float) -> None:
    """Add an already measured duration to the current call's section `name` (same bookkeeping as section())."""
    c = _current_call()
    if c is None:
        return
    s = c["sections_ms"]
    s[name] = round(s.get(name, 0.0) + 1000.0 * seconds, 3)
    s[name + "_n"] = s.get(name + "_n", 0) + 1


def sync(name: str = "gpu_wait") -> None:
    """Synchronize the current CUDA stream and time it as section `name` (profiling on and inside a call only). Call it
    only right before a copy to the host that would wait for this stream anyway."""
    c = _current_call()
    if c is None:
        return
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available():
        return
    with section(name):
        torch.cuda.current_stream().synchronize()


def note(key: str, value) -> None:
    """Set a fact on the current call (e.g. graph="replay", bucket=256); repeated keys collect into a list."""
    c = _current_call()
    if c is None:
        return
    if key in c:
        old = c[key]
        c[key] = (old if isinstance(old, list) else [old]) + [value]
    else:
        c[key] = value


# ------------------------------------------------------------------------------------------------ load-time record
def environment() -> dict:
    """What the guest gives the process: CPUs (count, affinity, cgroup quota), thread settings, CUDA/torch versions."""
    rec = {"os_cpu_count": os.cpu_count()}
    try:
        rec["affinity_cpus"] = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        pass
    for path in ("/sys/fs/cgroup/cpu.max", "/sys/fs/cgroup/cpu/cpu.cfs_quota_us"):
        try:
            rec["cgroup_" + os.path.basename(path)] = open(path).read().strip()
        except OSError:
            pass
    try:
        rec["nvidia_driver"] = open("/proc/driver/nvidia/version").readline().strip()
    except OSError:
        pass
    rec["env"] = {k: os.environ[k] for k in sorted(os.environ) if k in (
        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "RAYON_NUM_THREADS", "TOKENIZERS_PARALLELISM",
        "PYTORCH_CUDA_ALLOC_CONF", "CUDA_LAUNCH_BLOCKING", "CUDA_DEVICE_MAX_CONNECTIONS", "CUDA_MODULE_LOADING",
        "TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT", "PPLX_HOST_CU", "PPLX_STREAMS", "PPLX_EMBED_UVA", "FLA_TENSOR_CACHE_SIZE",
        "TRITON_CACHE_DIR")}
    torch = sys.modules.get("torch")
    if torch is not None:
        rec.update(torch=torch.__version__, torch_cuda=torch.version.cuda, torch_num_threads=torch.get_num_threads(),
                   torch_num_interop_threads=torch.get_num_interop_threads())
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            cap = torch.cuda.get_device_capability(0)
            rec.update(gpu=p.name, capability=f"{cap[0]}.{cap[1]}", sm_count=p.multi_processor_count,
                       gpu_total_bytes=p.total_memory)
    return rec


def microbench(n: int = 2000) -> dict:
    """Host cost of the primitives a request is made of, on this guest, after loading (no model tensor is touched): an
    eager op launch (enqueue time per op, and the GPU's drain after), the same from two threads at once (does launching
    serialize across threads?), a Triton kernel launch, an idle stream synchronize, small host->GPU and GPU->host copies,
    and CUDA-event timing of the eager ops (GPU-side duration)."""
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available():
        return {"skipped": "no CUDA"}
    out: dict = {"n": n}
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        x = torch.zeros(1, device="cuda")
        torch.cuda.synchronize()

        def launches(k, buf):
            for _ in range(k):
                buf.add_(1.0)

        t = time.perf_counter()
        launches(n, x)
        enq = time.perf_counter() - t
        s.synchronize()
        tot = time.perf_counter() - t
        out["eager_launch_us"] = round(1e6 * enq / n, 2)
        out["eager_launch_drain_us"] = round(1e6 * (tot - enq), 1)
        try:
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            launches(n, x)
            e1.record()
            e1.synchronize()
            out["eager_gpu_us_per_op"] = round(1000.0 * e0.elapsed_time(e1) / n, 2)
        except Exception as exc:  # noqa: BLE001
            out["eager_gpu_us_per_op"] = "error: " + str(exc)[:200]

    # two threads, each on its own stream, launching at once
    ys = [torch.zeros(1, device="cuda") for _ in range(2)]
    ss = [torch.cuda.Stream() for _ in range(2)]
    torch.cuda.synchronize()
    times = [0.0, 0.0]

    def worker(i):
        with torch.cuda.stream(ss[i]):
            t0 = time.perf_counter()
            launches(n, ys[i])
            times[i] = time.perf_counter() - t0

    th = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
    t = time.perf_counter()
    for h in th:
        h.start()
    for h in th:
        h.join()
    both = time.perf_counter() - t
    torch.cuda.synchronize()
    out["eager_launch_us_two_threads"] = [round(1e6 * v / n, 2) for v in times]
    out["two_threads_wall_vs_one"] = round(both / max(enq, 1e-9), 2)

    try:
        import triton
        import triton.language as tl

        @triton.jit
        def _bump(p):
            tl.store(p, tl.load(p) + 1.0)

        _bump[(1,)](x)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(n):
            _bump[(1,)](x)
        out["triton_launch_us"] = round(1e6 * (time.perf_counter() - t) / n, 2)
        torch.cuda.synchronize()
    except Exception as exc:  # noqa: BLE001
        out["triton_launch_us"] = "error: " + str(exc)[:200]

    k = max(50, n // 10)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(k):
        torch.cuda.current_stream().synchronize()
    out["idle_sync_us"] = round(1e6 * (time.perf_counter() - t) / k, 2)
    h = torch.zeros(2048, dtype=torch.float32)          # 8 KiB pageable, like the packs' metadata
    t = time.perf_counter()
    for _ in range(k):
        h.to("cuda")
    torch.cuda.synchronize()
    out["h2d_8k_pageable_us"] = round(1e6 * (time.perf_counter() - t) / k, 2)
    t = time.perf_counter()
    for _ in range(k):
        x.cpu()
    out["d2h_4b_us"] = round(1e6 * (time.perf_counter() - t) / k, 2)
    del x, ys, h
    return out


# ------------------------------------------------------------------------------------------------ torch.profiler aggregate
API_NAMES = ("cudaLaunchKernel", "cudaLaunchKernelExC", "cuLaunchKernel", "cuLaunchKernelEx", "cudaGraphLaunch",
             "cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaEventSynchronize", "cudaStreamWaitEvent",
             "cudaMemcpyAsync", "cudaMemcpy", "cudaMemsetAsync", "cudaMalloc", "cudaFree", "cudaHostAlloc")


def trace_summary(prof) -> dict:
    """Counts and host time of the CUDA runtime/driver calls in a torch.profiler run, plus the GPU kernels it saw (none
    when the GPU's counters are closed, as in CC-on mode; the host-side API counts do not need them)."""
    api, kernels, kernel_us = {}, 0, 0.0
    for ev in prof.key_averages():
        name = ev.key
        if name in API_NAMES:
            api[name] = {"n": int(ev.count), "cpu_us": round(float(ev.cpu_time_total), 1)}
        dev = float(getattr(ev, "self_device_time_total", 0.0) or getattr(ev, "self_cuda_time_total", 0.0) or 0.0)
        if dev > 0 and getattr(ev, "device_type", None) is not None and "CUDA" in str(ev.device_type):
            kernels += int(ev.count)
            kernel_us += dev
    return {"api": api, "gpu_kernels": kernels, "gpu_kernel_us": round(kernel_us, 1)}
