# SPDX-License-Identifier: MIT
"""Per-part precision for reax14 parts, applied around an UNCHANGED registry backend.

  family of the part             bf16                   fp8                                  fp8_mlp (opt-in)       nvfp4 (opt-in)
  karpo (KarpoGemmaBackend)      dtype=bf16 (registry)  after-load swap of every decoder      after-load swap of     not available
                                                        linear (attention q/k/v/o + MLP) to  MLP gate/up/down only
                                                        FP8 e4m3, block 128x128 weights,
                                                        dynamic per-token-group activations
                                                        (transformers FP8Linear = reax13's
                                                        FineGrainedFP8Config layout, GEMM =
                                                        reax13/fast_fp8_gemm.py)
  Qwen3.5 natives (d3-ultra,     linear=bf16            linear=fp8: the registry backend's    not available          registry nvfp4 groups
  jeffan-27b-1211)               (registry option)      own W8A8 path (per-channel weight,                           + scales (opts)
                                                        per-token activation scales)
  vLLM-backed (KnowLine Gen2,    preset as registered   extra_args --quantization fp8         not available          not available
  Copernicus, Jeffan-31B)                               (vLLM online FP8)

Embeddings, the tied head / readout rows, norms and non-language towers stay as the registry loads them. fp8_mlp and nvfp4
are opt-in (reax14_core.OPT_IN_PRECISIONS) and need their own GPU parity before they can be a default.
"""
from __future__ import annotations

import sys
from pathlib import Path

BLOCK = 128
ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP = ("gate_proj", "up_proj", "down_proj")
QWEN_NATIVE = ("d3-ultra", "jeffan-27b-1211")
VLLM_BACKED = ("knowline-31b-gen2", "copernicus-31b", "jeffan-31b-1710")
KARPO = ("karpo-decision-31b",)


def build_options(model_id: str, precision: str, opts: dict) -> dict:
    """Registry build options for the precision (load-time precisions); after-load ones are applied by `after_load`."""
    opts = dict(opts)
    if model_id in KARPO:
        if precision == "nvfp4" and (opts.get("kernel") != "packed" or opts.get("stream_precision") not in ("nvfp4", "nvfp4_mlp", "nvfp4_rtn")):
            raise ValueError("karpo nvfp4 needs opts kernel=packed, stream_precision nvfp4|nvfp4_mlp and nvfp4_dir "
                             "(a compressed-tensors NVFP4 checkpoint of the same model, loaded layer by layer)")
        if precision == "fp8_rowwise" and opts.get("kernel") != "packed":
            raise ValueError("karpo fp8_rowwise needs opts kernel=packed (its fused norm/MLP quantization runs in the packed layers)")
        opts["dtype"] = "bf16"                      # fp8 / fp8_mlp: loaded bf16, swapped after load
    elif model_id in QWEN_NATIVE:
        if precision == "fp8_mlp":
            raise NotImplementedError(f"{model_id}: no MLP-only FP8 path in the registry backend")
        if precision == "nvfp4":
            if not opts.get("nvfp4") or not opts.get("nvfp4_scales"):
                raise ValueError(f"{model_id}: nvfp4 needs opts nvfp4 (groups) and nvfp4_scales")
            opts.setdefault("linear", "fp8")
        else:
            opts["linear"] = precision
    elif model_id in VLLM_BACKED:
        if precision in ("fp8_mlp", "nvfp4"):
            raise NotImplementedError(f"{model_id}: only bf16 or fp8 (vLLM online FP8)")
        if precision == "fp8":
            opts["extra_args"] = list(opts.get("extra_args", ())) + ["--quantization", "fp8"]
    else:
        raise ValueError(f"no precision mapping for {model_id}")
    return opts


def quantize_block(w):
    """bf16/fp32 [out, in] -> (fp8 e4m3 [out, in], fp32 scale_inv [ceil(out/128), ceil(in/128)]); amax/448 per 128x128 block
    (transformers FineGrainedFP8 / reax13 layout)."""
    import torch
    out, inn = w.shape
    po, pi = (-out) % BLOCK, (-inn) % BLOCK
    wp = torch.nn.functional.pad(w.float(), (0, pi, 0, po))
    blk = wp.view((out + po) // BLOCK, BLOCK, (inn + pi) // BLOCK, BLOCK)
    scale = blk.abs().amax(dim=(1, 3), keepdim=True).clamp(min=1e-12) / 448.0
    q = (blk / scale).clamp(-448, 448).to(torch.float8_e4m3fn).view(out + po, inn + pi)[:out, :inn].contiguous()
    return q, scale.view((out + po) // BLOCK, (inn + pi) // BLOCK).contiguous()


def _install_fast_gemm():
    """reax13's block-128 GEMM for the shapes it supports; every other shape goes to transformers' Triton path, whose kernel
    is the bundled finegrained-fp8 copy (LOCAL_KERNELS, as reax13's image: nothing is fetched)."""
    import os
    here = Path(__file__).resolve().parent
    for cand in (here / "third_party_reax13", here.parent / "reax13"):
        if (cand / "fast_fp8_gemm.py").is_file():
            if str(cand) not in sys.path:
                sys.path.append(str(cand))
            for kdir in (cand / "finegrained-fp8", cand / "third_party" / "finegrained-fp8"):
                if kdir.is_dir():
                    os.environ.setdefault("LOCAL_KERNELS", f"kernels-community/finegrained-fp8={kdir}")
                    break
            break
    import fast_fp8_gemm
    fast_fp8_gemm.install()
    return fast_fp8_gemm


def swap_fp8(module, names, precompile=True) -> dict:
    """Replace nn.Linear children called one of `names` under `module` by transformers FP8Linear (block 128); returns a record."""
    import inspect
    import torch
    from transformers.integrations.finegrained_fp8 import FP8Linear
    gemm = _install_fast_gemm()
    sig = inspect.signature(FP8Linear.__init__)
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    n = 0
    for _, mod in list(module.named_modules()):
        for child in names:
            lin = getattr(mod, child, None)
            if not isinstance(lin, torch.nn.Linear):
                continue
            kw = {"in_features": lin.in_features, "out_features": lin.out_features}
            kw["has_bias" if "has_bias" in sig.parameters else "bias"] = lin.bias is not None
            if "block_size" in sig.parameters:
                kw["block_size"] = (BLOCK, BLOCK)
            if "device" in sig.parameters:
                kw["device"] = lin.weight.device
            with torch.device("meta"):              # no CPU fp32 init of a weight that is replaced at once
                new = FP8Linear(**kw)
            q, s = quantize_block(lin.weight.data)
            new.weight = torch.nn.Parameter(q, requires_grad=False)
            new.weight_scale_inv = torch.nn.Parameter(s.to(lin.weight.device), requires_grad=False)
            if lin.bias is not None:
                new.bias = torch.nn.Parameter(lin.bias.data, requires_grad=False)
            new.eval().requires_grad_(False)
            if any(t.is_meta for t in list(new.parameters()) + list(new.buffers())):
                raise RuntimeError("FP8Linear kept a meta tensor after the swap")
            setattr(mod, child, new)
            del lin
            n += 1
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    if precompile:
        gemm.precompile()
    return {"swapped_linears": n, "names": list(names), "allocated_before": before, "allocated_after": torch.cuda.memory_allocated(),
            "format": "e4m3 weights, block 128x128 fp32 scale_inv, dynamic per-token-group (1x128) activations"}


def after_load(model_id: str, precision: str, backend) -> dict:
    """After-load precision step (karpo fp8 / fp8_mlp / fp8_rowwise); {} when the precision was applied at load time.
    fp8_rowwise (hfdi-speed-20261125, packed karpo only): karpo-decision's own serving FP8 (serve/fp8.py, Apache-2.0): every
    decoder projection e4m3 with one scale per output row, activations quantized per row inside the fused norm / gelu kernels,
    GEMM = torch._scaled_mm (cuBLASLt). A different FP8 rounding than block-128 `fp8`: answers move by FP8 noise."""
    if model_id in KARPO and getattr(backend, "preloaded_precision", None) == precision:
        return dict(backend.preload_record)          # streamed into this precision layer by layer at load (karpo_packed)
    if model_id in KARPO and precision == "fp8_rowwise":
        return backend.quantize_rowwise()
    if model_id in KARPO and precision in ("fp8", "fp8_mlp"):
        names = ATTN + MLP if precision == "fp8" else MLP
        if not any(type(m).__name__ == "Linear" for m in backend.model.modules()):
            raise RuntimeError("karpo backbone has no nn.Linear to swap")
        rec = swap_fp8(backend.model, names)
        if rec["swapped_linears"] == 0:
            raise RuntimeError("fp8 swap found nothing: quantization would silently not apply")
        return rec
    return {}
