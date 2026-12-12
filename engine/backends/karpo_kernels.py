# SPDX-License-Identifier: MIT
"""Attention kernels of the karpo-family packed layers (karpo-decision `families/gemma`): the switch for its optional
`blackwell` extra, the rules around it, and a record of which kernel each kind of layer ran. Torch-free at import (CPU
tests); callers pass karpo-decision's `global_attention` and `sliding_attention` modules in.

karpo-decision picks a kernel per call, from what is importable and the GPU:
  global layers (head size 512)   cuDNN FROST SDPA when cudnn-frontend imports and the GPU is sm_100
                                  (`global_attention.usable`), else PyTorch's memory-efficient attention
  sliding layers (head size 256)  flash-attention 4 under the same conditions (`sliding_attention.usable`),
                                  else torch's varlen FlashAttention-2
  CUDA graphs (serve.graphs)      the padded pass always runs the global layers through memory-efficient attention
                                  (`global_attention.padded`), and karpo-decision refuses graphs where the extra's kernels
                                  would run (`serve.graphs.kernels_supported`: "the padded pass is written for the
                                  memory-efficient and FA2 kernels"; README: graphs are "not with the blackwell extra's
                                  kernels"). This engine builds `Graphs` directly, so it applies that rule itself.
  triton_attention (sm_120)       a separate opt (karpo_packed.py); never combined with this one on sm_100

Installing the extra in the image would switch every karpo part of the process at once, because the choice lives in those
modules' globals (`_op`, `_fa4`). `configure()` makes it a config choice instead: `opts.blackwell_kernels` (default false)
clears the two globals unless asked, so an image with the extra runs exactly the kernels of an image without it.
"""
from __future__ import annotations

from contextlib import contextmanager

# The process-wide choice: None until the first karpo part is built; the module globals as they were on import.
_STATE: dict = {"blackwell": None, "saved": None}

GRAPHS_REFUSED = ("graphs with blackwell_kernels: karpo-decision's padded CUDA-graph pass is written for the "
                  "memory-efficient and FA2 kernels (serve.graphs.kernels_supported refuses this combination); "
                  "set graphs false on the karpo parts")


def configure(enabled: bool, global_attention, sliding_attention) -> bool:
    """Apply opts.blackwell_kernels to karpo-decision's attention modules; returns the choice.

    Process-wide: the first karpo part decides and every later part must ask the same (two parts in one process cannot
    run different kernels). With `enabled`, cudnn-frontend and flash-attn-4 must have imported (the `blackwell` extra is
    in the image); without, both fast paths are cleared and the memory-efficient / FA2 kernels serve."""
    enabled = bool(enabled)
    if _STATE["blackwell"] is None:
        _STATE["saved"] = (global_attention._op, sliding_attention._fa4)
        _STATE["blackwell"] = enabled
    elif _STATE["blackwell"] != enabled:
        raise ValueError(f"blackwell_kernels={enabled} on one karpo part and {_STATE['blackwell']} on another: the kernels "
                         "are chosen per process, so every karpo part must set the same value")
    op, fa4 = _STATE["saved"]
    if enabled:
        missing = [name for name, mod in (("nvidia-cudnn-frontend", op), ("flash-attn-4", fa4)) if mod is None]
        if missing:
            raise ValueError("blackwell_kernels needs karpo-decision's 'blackwell' extra; not importable in this image: "
                             + ", ".join(missing))
        global_attention._op, sliding_attention._fa4 = op, fa4
    else:
        global_attention._op, sliding_attention._fa4 = None, None
    return enabled


def check_options(blackwell: bool, graphs: bool, triton_attention: bool, capability: tuple | None) -> None:
    """The combinations this engine refuses with blackwell_kernels on (capability: torch's (major, minor) or None)."""
    if not blackwell:
        return
    if graphs:
        raise ValueError(GRAPHS_REFUSED)
    if triton_attention:
        raise ValueError("blackwell_kernels and triton_attention: the Triton global kernel is sm_120-only, the blackwell "
                         "kernels sm_100-only; choose one")
    if capability is not None and capability[0] != 10:
        raise ValueError(f"blackwell_kernels needs an sm_100 GPU (B200/B300 class); this one is sm_{capability[0]}{capability[1]}")


def _reset_for_tests() -> None:
    _STATE.update(blackwell=None, saved=None)


@contextmanager
def observe(global_attention, sliding_attention):
    """Record, for the calls made inside the block, which kernel karpo-decision picked: wraps `usable` of both modules
    (consulted on every global / sliding call of the plain packed path) and `global_attention.padded` (the CUDA-graph
    pass). Yields the list of (kind, fast path taken, query dtype, head size); restores the modules on exit."""
    seen: list = []
    g_usable, s_usable, padded = global_attention.usable, sliding_attention.usable, global_attention.padded

    def gu(query):
        r = g_usable(query)
        seen.append(("global", bool(r), str(query.dtype), int(query.shape[-1])))
        return r

    def su(query):
        r = s_usable(query)
        seen.append(("sliding", bool(r), str(query.dtype), int(query.shape[-1])))
        return r

    def pd(query, *args, **kwargs):
        seen.append(("global-padded", False, str(query.dtype), int(query.shape[-1])))
        return padded(query, *args, **kwargs)

    global_attention.usable, sliding_attention.usable, global_attention.padded = gu, su, pd
    try:
        yield seen
    finally:
        global_attention.usable, sliding_attention.usable, global_attention.padded = g_usable, s_usable, padded


def summarize(seen: list, triton_global: bool = False) -> dict:
    """{"global": ..., "sliding": ..., ...} from `observe`'s record. A kind that ran both a fast and a fallback call is
    reported as "mixed" (should not happen: the choice depends only on the modules, the GPU, dtype and head size)."""
    out: dict = {}
    names = {"global": ("cudnn-frost-sdpa", "memory-efficient-sdpa"), "sliding": ("flash-attn-4", "fa2-varlen")}
    for kind, (fast, slow) in names.items():
        calls = [c for c in seen if c[0] == kind]
        if not calls:
            out[kind] = "not-called"
            continue
        taken = {c[1] for c in calls}
        out[kind] = "mixed" if len(taken) > 1 else (fast if taken == {True} else slow)
        out[kind + "_calls"] = len(calls)
        out[kind + "_query"] = sorted({f"{c[2]}/d{c[3]}" for c in calls})
    if triton_global:
        out["global"] = "triton-global (sm_120)"
    if any(c[0] == "global-padded" for c in seen):
        out["global_in_graphs"] = "memory-efficient-sdpa (padded)"
    return out


KERNEL_PACKAGES = ("nvidia-cudnn-frontend", "nvidia-cutlass-dsl", "flash-attn-4", "quack-kernels", "apache-tvm-ffi",
                   "nvidia-cudnn-cu13", "flash-linear-attention", "triton")


def package_versions() -> dict:
    """Installed versions of the attention-kernel packages (None: not installed)."""
    from importlib import metadata
    out = {}
    for name in KERNEL_PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out
