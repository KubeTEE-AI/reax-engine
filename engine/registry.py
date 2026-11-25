"""Model registry of the REAX Engine: id -> ModelSpec (weights, licence, backend factory, hardware notes, status).

`python -m engine.registry` prints the table; `python -m engine.registry --json` the full records.
Factories import their backend lazily, so listing the registry needs neither torch nor GPUs.

status
  native           in-repo GPU backend (REAX kernels, or reviewed HF correctness path for native readouts)
  vllm-backed      decision readout through a vLLM server (prefill + 1 token); see engine/backends/vllm_readout.py
  cpu              llama.cpp / ONNX on CPU
  classifier       model kind `classifier_heads`: encoder + N fixed heads on onnxruntime (engine/backends/onnx_heads.py)
  documented-only  described in docs/, no backend
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from typing import Callable

STATUSES = ("native", "vllm-backed", "cpu", "classifier", "documented-only")
MODEL_KINDS = ("decision", "classifier_heads")
BACKEND_KINDS = ("native-gpu", "vllm", "gguf-cpu", "onnx-cpu", "none")


@dataclass(frozen=True)
class ModelSpec:
    id: str
    hf_repo: str
    revision: str                       # full commit sha the numbers in docs/ were measured on (or "" if none)
    licence: str                        # SPDX
    licence_notice: str                 # what must be kept / done on redistribution
    params: str
    arch: str
    readout: str                        # readout summary: prompt family, option tokens, temperature
    backend_kind: str                   # one of BACKEND_KINDS
    status: str                         # one of STATUSES
    hardware: str                       # hardware / memory notes
    factory: Callable | None = field(default=None, compare=False, repr=False)   # factory(model_dir, **opts) -> Backend
    aliases: tuple = ()
    gated: bool = False                 # HF gate: each operator accepts the licence with their own account
    weights_gb: float = 0.0             # download size (0 = not applicable)
    notes: str = ""
    model_kind: str = "decision"        # "decision" (readout over answer options) | "classifier_heads" (encoder + fixed heads)
    production_opts: dict = field(default_factory=dict, compare=False)   # backend options of the production recipe, applied by
    #                                                                       serve.py when REAX_PROFILE=reference (the engine track v2 images)

    def __post_init__(self):
        assert self.status in STATUSES, self.status
        assert self.backend_kind in BACKEND_KINDS, self.backend_kind
        assert self.model_kind in MODEL_KINDS, self.model_kind

    def record(self) -> dict:
        d = asdict(self)
        d.pop("factory")
        d["has_factory"] = self.factory is not None
        return d


# ------------------------------------------------------------------------------------------------ factories (lazy)
def _plumb(model_dir, **opts):
    import sys
    from pathlib import Path
    here = str(Path(__file__).resolve().parent)  # plumb_engine imports pplx_engine as a flat top-level module
    if here not in sys.path:
        sys.path.insert(0, here)
    from plumb_engine import PlumbBackend
    return PlumbBackend(model_dir, **opts)


def _onnx_heads(model_id):
    def make(model_dir, **opts):
        from engine.backends import onnx_heads
        assert model_id == onnx_heads.S1_LLM_AUTO_ROUTER.model_id
        return onnx_heads.OnnxHeadsBackend(model_dir, spec=onnx_heads.S1_LLM_AUTO_ROUTER, **opts)
    return make


def _pplx(model_dir, **opts):
    from engine.backends.qwen35 import Qwen35Backend
    return Qwen35Backend(model_dir, family="pplx", name="pplx-decider-v1.1-27b", **opts)


def _d3(model_dir, **opts):
    from engine.backends.qwen35 import Qwen35Backend
    return Qwen35Backend(model_dir, family="d3", name="d3", **opts)


def _d3_turbo(model_dir, **opts):
    from engine.backends.qwen35 import Qwen35Backend
    return Qwen35Backend(model_dir, family="d3", name="d3-turbo", **opts)


def _mammoth(model_dir, **opts):
    from engine.backends.qwen35 import Qwen35Backend
    return Qwen35Backend(model_dir, family="mammoth", name="mammoth-1", **opts)


def _reax1(model_dir, **opts):
    from engine.backends.qwen35 import Qwen35Backend
    return Qwen35Backend(model_dir, family="reax1", name="reax-1", **opts)


def _qwen38(model_dir, **opts):
    from engine.backends.qwen35 import Qwen35Backend
    opts.setdefault("linear", "bf16")   # bf16 default (parity-verified 13 Nov 2026); linear=fp8 is opt-in and NOT parity-verified
    return Qwen35Backend(model_dir, family="qwen38", name="qwen3.8-27b", **opts)


def _jeffan27(model_dir, **opts):
    from engine.backends.qwen35 import Qwen35Backend
    opts.setdefault("linear", "bf16")   # served in bf16 by the author engine
    return Qwen35Backend(model_dir, family="jeffan27", name="jeffan-27b-1211", **opts)


def _cerno(model_dir, **opts):
    from engine.backends.qwen35 import Qwen35Backend
    opts.setdefault("linear", "fp8")    # the published FP8 weights, used as stored
    return Qwen35Backend(model_dir, family="cerno", name="cerno-27b-v1.1", **opts)


def _d3u(model_dir, **opts):
    from engine.backends.qwen35 import Qwen35Backend
    opts.setdefault("linear", "bf16")   # the author runtime: BF16 backbone, FP32 readout
    return Qwen35Backend(model_dir, family="d3u", name="d3-ultra", **opts)


def _wemm(model_dir, **opts):
    from engine.backends.qwen35 import Qwen35Backend
    opts.setdefault("linear", "bf16")
    return Qwen35Backend(model_dir, family="d3", name="wemm-jev-27b", **opts)


def _quyet(model_dir, **opts):
    from engine.backends.vllm_readout import VllmReadoutBackend
    return VllmReadoutBackend(model_dir, family="quyet", name="quyet-1.0-large", **opts)


def _jeffan(model_dir, **opts):
    from engine.backends.vllm_readout import VllmReadoutBackend
    return VllmReadoutBackend(model_dir, family="jeffan", name="jeffan-31b-1710", **opts)


def _gemma4(model_dir, **opts):
    from engine.backends.vllm_readout import VllmReadoutBackend
    return VllmReadoutBackend(model_dir, family="gemma4", name="gemma-4-31b-it", **opts)


def _karpo(model_dir, kernel="reference", **opts):
    """kernel="reference": padded batches + dense masks + SDPA (the REAX 1.4 v1 path); "packed": the same layout, weights and
    readout over packed varlen sequences (engine/backends/karpo_packed.py, hfdi-speed-20261125)."""
    if kernel == "packed":
        from engine.backends.karpo_packed import KarpoPackedBackend
        return KarpoPackedBackend(model_dir, name="karpo-decision-31b", **opts)
    if kernel != "reference":
        raise ValueError(f"karpo kernel must be 'reference' or 'packed', not {kernel!r}")
    from engine.backends.karpo_gemma import KarpoGemmaBackend
    return KarpoGemmaBackend(model_dir, name="karpo-decision-31b", **opts)


def _knowline(family, name):
    def make(model_dir, **opts):
        from engine.backends.vllm_readout import VllmReadoutBackend
        return VllmReadoutBackend(model_dir, family=family, name=name, **opts)
    return make


def _turion(model_dir, **opts):
    from engine.backends.turion_sigma import NativeGemmaBackend
    return NativeGemmaBackend(model_dir, family="turion", name="turion-jev-31b", **opts)


def _sigma(model_dir, **opts):
    from engine.backends.turion_sigma import NativeGemmaBackend
    return NativeGemmaBackend(model_dir, family="sigma", name="logits-sigma-1", **opts)


def _rune(model_dir, **opts):
    from engine.backends.vllm_readout import VllmReadoutBackend
    return VllmReadoutBackend(model_dir, family="rune", name="rune-26b-a4b", **opts)


def _blink(model_dir, **opts):
    from engine.backends.vllm_readout import VllmReadoutBackend
    return VllmReadoutBackend(model_dir, family="blink", name="blink-v0.3-26b-a4b", **opts)


def _sieve(model_dir, **opts):
    from engine.backends.native_gemma import NativeGemmaBackend
    return NativeGemmaBackend(model_dir, family="sieve", name="sieve-31b-v3", **opts)


def _onejev(model_dir, **opts):
    from engine.backends.native_gemma import NativeGemmaBackend
    return NativeGemmaBackend(model_dir, family="onejev", name="onejev1.6g-31b", **opts)


def _gguf(name):
    def make(model_dir, **opts):
        from engine.backends import gguf_cpu
        return gguf_cpu.load(name, model_dir, **opts)
    return make


# ------------------------------------------------------------------------------------------------ entries
_KL_LICENCE = ("Apache-2.0 (LICENSE in the repo and model card front matter); base google/gemma-4-31B-it (Apache-2.0, Google DeepMind). "
               "The front end knowline_server.py / knowline_layout.py is MIT (file header); the engine restates it.")
_KL_ARCH = ("Gemma-4 dense (google/gemma-4-31B-it text stack): 60 layers = 50 sliding-window (1024) + 10 full attention (causal for text), hidden 5376; tied embeddings, no extra head tensor; config.json = the base config except text_config.final_logit_softcapping")


_SPECS = (
    ModelSpec(
        id="sieve-31b-v3", aliases=("sieve", "sieve-letters-v3"),
        hf_repo="sthanika-ai/Sieve-31B-v3", revision="8fcee858f7f20a50bfa3c8f984c22adb3cbb46a2",
        licence="Apache-2.0", licence_notice="Apache-2.0; preserve Sieve author notices and Gemma base terms.",
        params="31.27B", arch="Gemma 4 31B dense: 10 bidirectional global layers, 50 causal sliding-window layers (1024)",
        readout="Sieve letter slots, tied embedding label rows fp32 + softcap 30; half-rotation log-probability mean, then per-category temperature",
        backend_kind="native-gpu", status="native", factory=_sieve, weights_gb=62.55,
        hardware="one 96 GB GPU bf16; CPU synthetic tests only so far; c1 correctness path",
        notes="Native adapter candidate, NOT GPU-parity-verified or released. Published weights are already the 0.3/0.7 merge. "
              "head.pt is inspected with literal-only pickletools, never unpickled. Full request headers preserved; no text truncation. "
              "Shared-prefix cache optimization not yet implemented; recomputation preserves the attention rule. docs/models/NATIVE-sieve-onejev.md"),
    ModelSpec(
        id="onejev1.6g-31b", aliases=("onejev", "onejev-flide-v1"),
        hf_repo="OmniJev/OneJev1.6g-31B", revision="d6aa28a588ca189eef96daeb5afab1af632193e5",
        licence="Apache-2.0", licence_notice="Apache-2.0; preserve OmniJev/Flide and Gemma base notices.",
        params="31.27B", arch="Gemma 4 31B dense, causal full and sliding layers (1024)",
        readout="pinned flide-template-v1 prompt; 256 standalone labels, noul true/false; fp32 tied LM-head rows + softcap 30; T=1",
        backend_kind="native-gpu", status="native", factory=_onejev, weights_gb=62.55,
        hardware="one 96 GB GPU bf16; CPU synthetic tests only so far; c1 correctness path, 131072 prompt cap",
        notes="Native adapter candidate, NOT GPU-parity-verified or released. No midloop, re-read or order averaging in pinned contract. "
              "Template transcribed as Python; author Jinja/Python is never evaluated. Full request header preserved. docs/models/NATIVE-sieve-onejev.md"),
    ModelSpec(
        id="turion-jev-31b", aliases=("turion-v2-native",),
        hf_repo="turion-ai/turion-jev-31b", revision="b32ba16788b8238365c4532d8a4a164af3cb5289",
        licence="Apache-2.0", licence_notice="Keep Turion AI's Apache-2.0 LICENSE and NOTICE; Gemma 4 base.",
        params="31.3B", arch="Gemma 4 dense causal text decoder: 50 sliding-window + 10 full-attention layers",
        readout="turion-v2-native: all questions first, 255 non-word codes, calibrated logits, short request repetition; binary choice order average",
        backend_kind="vllm", status="vllm-backed", factory=_turion, weights_gb=62.55,
        hardware="one RTX PRO 6000 96 GB; bf16 default; c1; author DI preset quantizes weights to FP8",
        notes="CPU implementation only; GPU parity, previews and scoring windows pending. No claim of serving admission."),
    ModelSpec(
        id="logits-sigma-1", aliases=("logits-sigma-v5-native",),
        hf_repo="logitshq/Logits-Sigma-1", revision="5ee69b5ace03c6bdd4e3391ac722993baa7c8d2d",
        licence="Apache-2.0", licence_notice="Keep Logits' Apache-2.0 LICENSE and NOTICE; merged Gemma 4 base, no additional LoRA merge at load.",
        params="31.3B", arch="Gemma 4 dense causal text decoder: 50 sliding-window + 10 full-attention layers",
        readout="logits-sigma-v5-native: numbered all-question header + shared state block, repeat block <=3000 tokens; Answer: space-prefixed codes; T=1",
        backend_kind="vllm", status="vllm-backed", factory=_sigma, weights_gb=62.55,
        hardware="one RTX PRO 6000 96 GB; bf16 default capped 65536 tokens; di-fp8 uses FP8 KV and native 131072 cap; c1",
        notes="CPU implementation only; GPU parity, previews and scoring windows pending. Pinned card-command revision has identical weights and serving code (verified HF object hashes)."),
    ModelSpec(
        id="plumb-4b", aliases=("s1-fast", "plumb"),
        hf_repo="crh225/plumb-4b", revision="55de037801a8a9b9de3db5c0e16cef86210c2186",
        licence="Apache-2.0", licence_notice="Apache-2.0; base Qwen3.5-4B (JevK5 LoRA merged). Keep the model's NOTICE.",
        params="4.2B", arch="Qwen3.5 hybrid: 24 Gated-DeltaNet + 8 full-attention layers (causal), hidden 2560, tied embeddings",
        readout="jevk5 prompt (system + JSON user turn), option letters A..P, last-position letter logits / T=2.07, one token each",
        backend_kind="native-gpu", status="native", factory=_plumb, weights_gb=8.4,
        hardware="one CUDA GPU, ~9 GB used (manifest minimum 24 GB); max 4096 input tokens, 16 options"),
    ModelSpec(
        id="pplx-decider-v1.1-27b", aliases=("pplx", "pplx-decider"),
        hf_repo="perplexity-ai/pplx-decider-v1.1-27b", revision="6195aa55a72ae21e503c8a60198f7b390d42adb5",
        licence="Apache-2.0", licence_notice="Apache-2.0; derived from Qwen/Qwen3.8-27B (Apache-2.0). Keep the repo NOTICE.",
        params="26.1B", arch="Qwen3.8 hybrid: 48 Gated-DeltaNet + 16 NONCAUSAL full-attention layers, hidden 5120, custom code",
        readout="255-way code readout at the last position, T from decision_config.json; prompt adapted from the author's code",
        backend_kind="native-gpu", status="native", factory=_pplx, weights_gb=52,
        hardware="80+ GB card for bf16; FP8 28.7 GiB; 32 GB cards with CIE_LAZY_LOAD=1; measured on RTX PRO 6000 (sm_120), H100/H200/B200, RTX 5090",
        notes="stock vLLM/SGLang/TensorRT-LLM cannot serve it (noncausal attention)",
        production_opts={"budget": 4096, "warm_steps": 200}),
    ModelSpec(
        id="d3", aliases=("vllm-sr-d3",),
        hf_repo="vllm-sr/d3", revision="225be8b1e2270becab69c5fe05b26f99cbbdd66b",
        licence="Apache-2.0", licence_notice="Apache-2.0; (c) vLLM Semantic Router Team; keep upstream/d3/LICENSE and NOTICE. Built on Qwen/Qwen3.8-27B.",
        params="26.1B", arch="Qwen3.5 hybrid (same text stack as pplx-decider): 48 Gated-DeltaNet + 16 NONCAUSAL full-attention layers; vision tower unused",
        readout="d3-code-readout-v1: system + State/Question/Options user turn, 255 single-token codes (A..Z, AA..), fp32 readout, T from decision_config.json",
        backend_kind="native-gpu", status="native", factory=_d3, weights_gb=52,
        hardware="same as pplx-decider; long prompts (64k+ tokens) need the int64 index fixes in this repo",
        notes="decision_config.json says attention_mode=noncausal_full_attention. Contract verified against revisions 5ce995d and 225be8b."),
    ModelSpec(
        id="d3-turbo", aliases=("d3turbo", "vllm-sr-d3-turbo"),
        hf_repo="vllm-sr/d3-turbo", revision="cfa0d41d253467e4742d5aedb46d4f0ef3b84b41",
        licence="Apache-2.0", licence_notice="Apache-2.0; (c) vLLM Semantic Router Team; keep upstream/d3/LICENSE and NOTICE. Built on Qwen/Qwen3.8-27B.",
        params="26.1B", arch="Qwen3.5 hybrid (same text stack as d3): 48 Gated-DeltaNet + 16 full-attention layers with PREFIX_BIDIR attention (the state block attends to itself only, the question block reads the whole row)",
        readout="d3-code-readout-v1 as d3 (system + State/Question/Options user turn, 255 single-token codes, fp32 readout); decision_config.json says attention_mode=prefix_bidir",
        backend_kind="native-gpu", status="native", factory=_d3_turbo, weights_gb=52,
        hardware="same as d3; FP8 ~31 GiB with CIE_LAZY_LOAD=1, step budget 16384 tokens ~35 GiB",
        notes="production recipe of the s1-pro d3-turbo node: state-once through forward_groups for every call (REAX_PROFILE=reference applies it: "
              "shared_state, shared_group, shared_until 64, budget 16384, 8192-token cap per question); without the profile the engine runs plain prefix_bidir.",
        production_opts={"budget": 16384, "max_input_tokens": 8192, "warm_steps": 200, "shared_state": True, "shared_group": True,
                         "shared_until": 64, "shared_mixq": False}),
    ModelSpec(
        id="mammoth-1", aliases=("mammoth",),
        hf_repo="baselabs/mammoth-1", revision="61cec44c281c693992e3d6ebeb44dd3402dfa186",
        licence="MIT", licence_notice="MIT; keep upstream/mammoth/LICENSE. qev contract port: Apache-2.0, OneJev authors (NOTICE).",
        params="27B", arch="Qwen3.5 hybrid: Gated-DeltaNet causal, full attention prefix_bidir",
        readout="qev-labels-v2; A..Z then two-letter slots; slot_lm fp32, T=1.0",
        backend_kind="native-gpu", status="native", factory=_mammoth, weights_gb=54.7,
        hardware="FP8 state-once ~35.2 GB peak; two-engine fit requires GPU check on RTX PRO 6000 96 GB",
        notes="Production private engine 5117ec3; cap 16384, state-once prefix_bidir. CIE_LAZY_LOAD=1 in reference image.",
        production_opts={"linear": "fp8", "compile": "1", "gva": "1", "budget": 16384, "max_input_tokens": 16384,
                         "warm_steps": 200, "shared_state": True, "shared_group": True, "shared_until": 64, "shared_mixq": False}),
    ModelSpec(
        id="reax-1", aliases=("reax1", "decisionmodels-reax-1"),
        hf_repo="decisionmodels/reax-1", revision="ca2a0cc54a537c1f5cf24e5b09387cfb357b6518",
        licence="Apache-2.0", licence_notice="Apache-2.0 (decisionmodels.io REAX 1 release). Keep the repo LICENSE/NOTICE.",
        params="26.1B", arch="Qwen3.5 hybrid as pplx-decider-v1.1-27b (48 Gated-DeltaNet + 16 NONCAUSAL full-attention layers), joint request format (protocol v3)",
        readout="pplx-decider v1.2 joint format: one sequence per request, 255-way code readout at the question marker token, T from decision_config.json; "
                "tokenised by the author's Encoder from the checkpoint's source/src/pplx_decider (run from the read-only weights mount)",
        backend_kind="native-gpu", status="native", factory=_reax1, weights_gb=48.6,
        hardware="same as pplx-decider; FP8 ~31-34.5 GiB on RTX PRO 6000 (production recipe: CIE_LAZY_LOAD=1, budget 8192)",
        notes="served as one question per sequence (the production node's --v12-split single); a question over 8192 tokens gets 422",
        production_opts={"budget": 8192, "max_input_tokens": 8192, "warm_steps": 200}),
    ModelSpec(
        id="qwen3.8-27b", aliases=("qwen38", "qwen3.8"),
        hf_repo="Qwen/Qwen3.8-27B", revision="37561816e66b5b9153b1b64c10968c18c1e6f4a0",
        licence="Apache-2.0", licence_notice='Apache-2.0, "Copyright 2026 Alibaba Cloud" (LICENSE in the repo); official Qwen release, no base model. Keep the licence text and notices on redistribution.',
        params="27.8B",
        arch="Qwen3.5 hybrid, STOCK causal: 48 Gated-DeltaNet + 16 full-attention layers (causal), hidden 5120, untied LM head (vocab 248,320); 27.8B = 26.9B text incl. LM head + 0.46B vision tower + 0.42B MTP head (both unused); same text stack as pplx/d3/reax-1/mammoth (850 text tensors identical in key, shape, dtype)",
        readout="d3-code-readout-v1 prompt (system + State/Question/Options user turn, chat template with thinking off) with 255 single-token codes A..Z, AA.. = the codes of vllm-sr/d3; "
                "readout = lm_head.weight rows of the code tokens in fp32 at the last position, restricted softmax, T=1.0 (no trained readout, no calibration)",
        backend_kind="native-gpu", status="native", factory=_qwen38, weights_gb=55.6,
        hardware="same engine path as d3; bf16 (default) 55.6 GB weights, 56.2 GiB whole-GPU peak on an RTX PRO 6000 96 GB (measured 13 Nov 2026); "
                 "FP8 (opt-in) 34.2 GiB peak",
        notes="Reviewed s1m-supervisor 13 Nov 2026, bf16 default: GPU parity (docs/models/PARITY-qwen3.8-27b.md) bf16 c1 vs HF batch 1 on P300 98.32 % "
              "agreement (bar 96.98 % = HF self-noise 97.98 % - 1 pp), 0 confident flips (HF self-noise 0), accuracy -0.34 pp [-1.68, +0.67] (bar: lower >= -2 pp). "
              "FP8 (linear=fp8) is opt-in and NOT parity-verified (95.62 %, below the bar). Family qwen38 of engine/backends/qwen35.py; "
              "refuses checkpoints with decision_config.json / readout.safetensors (those belong to d3, pplx, reax1, mammoth). No state-once sharing (causal checkpoint). "
              "Served ONE decision per engine step (max_batch_items=1, enforced in Qwen35Backend.run and the serve.py scheduler): the batched path is not parity-verified. "
              "Qwen 3.8 27B line entries (rules v2.3: scored in this template): --opt accept_finetunes=true loads the three head classes "
              "(Qwen3_5ForConditionalGeneration, Qwen3_5ForCausalLM, headless Qwen3_5Model with a 255-row code readout), FP8 compressed-tensors dequantised to bf16.",
        production_opts={"linear": "bf16", "budget": 16384, "max_input_tokens": 8192, "warm_steps": 200, "max_batch_items": 1}),
    ModelSpec(
        id="jeffan-27b-1211", aliases=("jeffan27", "jeffan-27b"),
        hf_repo="tattrongvu/Jeffan-27B-1211", revision="f0ce7043ca32ebfe6613615e573a5010bda7228a",
        licence="Apache-2.0", licence_notice="Apache-2.0 (LICENSE in the repo, weights and inference/ code); base Qwen/Qwen3.8-27B (Apache-2.0).",
        params="26.9B", arch="Qwen3.5 hybrid (Qwen3_5ForCausalLM, text only): 48 Gated-DeltaNet (causal) + 16 NONCAUSAL full-attention layers, untied LM head; "
             "config.json jeffan_loop blocks 24-35,36-47 at passes 1 (= every layer once, the published default)",
        readout="Jeffan state_first code prompt (system line + State/Question/Options, codes A..Z, AA.. as the jeffan-31b template, read 1), "
                "lm_head.weight rows of the 255 codes in fp32 at the last position, restricted softmax T=1, one read, no permutation",
        backend_kind="native-gpu", status="native", factory=_jeffan27, weights_gb=53.8,
        hardware="bf16 53.8 GB weights: RTX PRO 6000 96 GB (prompts up to 65,536 tokens; GPU memory at 65k not yet measured)",
        notes="family jeffan27 of engine/backends/qwen35.py (engine/qwen_natives.py). Author engine inference/jeffan_engine (transformers, bf16, sdpa). "
              "GPU parity NOT yet run (docs/models/qwen-natives-round2.md).",
        production_opts={"linear": "bf16", "budget": 16384, "max_input_tokens": 65536, "warm_steps": 200}),
    ModelSpec(
        id="cerno-27b-v1.1", aliases=("cerno27", "cerno-27b"),
        hf_repo="apertixai/cerno-27b-v1.1", revision="9dc1b3b3385544b3e3c28a082c9a5c1c38a0aea4",
        licence="Apache-2.0", licence_notice="Apache-2.0 (model card); inference code Apache-2.0 incl. the vendored decider subset (keep its NOTICE.md); base Qwen/Qwen3.8-27B.",
        params="26.9B", arch="Qwen3.5 hybrid (Qwen3_5ForCausalLM, text only), STOCK causal attention; FP8 W8A8 compressed-tensors export (per-channel weights, dynamic per-token activations), lm_head bf16",
        readout="decider state_first prompt without chat template (Context / Question / Options (A).. / Answer: (), one row per question; labels A..Z then single-token "
                "two-letter codes; bf16 logits, labels outside the vocabulary top 300 get 0, softmax(logit / 1.059); read twice for requests "
                "whose character estimate is <= 3,000 tokens",
        backend_kind="native-gpu", status="native", factory=_cerno, weights_gb=29.4,
        hardware="FP8 29.4 GB weights + 2.5 GB full LM head for the top-300 cut; one 40+ GB card",
        notes="family cerno of engine/backends/qwen35.py (engine/qwen_natives.py). Author engine inference/evals/decision_index/engine_vllm.py on vLLM 0.31.0 "
              "(prefix caching, rows of a request in one batch). State truncated to 16,384 tokens as there; rows over 20,479 tokens refused. "
              "GPU parity NOT yet run (docs/models/qwen-natives-round2.md).",
        production_opts={"linear": "fp8", "budget": 20480, "max_input_tokens": 20479, "warm_steps": 200}),
    ModelSpec(
        id="d3-ultra", aliases=("vllm-sr-d3-ultra", "d3u"),
        hf_repo="vllm-sr/d3-ultra", revision="37fee01926f3de396620e794201b074fb427ac2d",
        licence="Apache-2.0", licence_notice="Apache-2.0; (c) vLLM Semantic Router Team; keep upstream/d3/LICENSE and NOTICE. Built on Qwen/Qwen3.8-27B.",
        params="26.1B", arch="Qwen3.5 hybrid (same text stack as d3-turbo): 48 Gated-DeltaNet + 16 full-attention layers with PREFIX_BIDIR attention; vision tower unused; every layer once (no loop)",
        readout="d3-code-readout-v1 with prompt_layout header-v1 (the request's question list leads the state block), 255 codes, readout.safetensors in fp32, "
                "T from temperature_by_questions (1.046 for a 1-question request, else 1.0)",
        backend_kind="native-gpu", status="native", factory=_d3u, weights_gb=52.2,
        hardware="same as d3-turbo; bf16 52.2 GB; questions up to 131,072 tokens (the author's validated_length cap; GPU memory at that length not yet measured)",
        notes="family d3u of engine/backends/qwen35.py (engine/qwen_natives.py). Author engine: the repo's d3_runtime.py (sha256 810f88c0...). "
              "Text questions only (box/track/images not served). GPU parity NOT yet run (docs/models/qwen-natives-round2.md).",
        production_opts={"linear": "bf16", "budget": 16384, "max_input_tokens": 131072, "warm_steps": 200}),
    ModelSpec(
        id="wemm-jev-27b", aliases=("wemm-jev", "wemm"),
        hf_repo="Rover00/WeMM-JEV", revision="a463f840c9259ff9139ab02181e01f20aca91b4b",
        licence="Apache-2.0", licence_notice="Apache-2.0 (model card tag); d3 runtime files (c) vLLM Semantic Router Team (Apache-2.0); inference/ MIT (keep inference/NOTICE).",
        params="26.1B", arch="Qwen3.5 hybrid as vllm-sr/d3: 48 Gated-DeltaNet + 16 NONCAUSAL full-attention layers; vision tower unused",
        readout="d3-code-readout-v1 exactly as d3 (d3_format.py byte-identical to vllm-sr/d3@225be8b, d3_runtime.py = vllm-sr/d3 v3.1.1/v3.1.2), readout.safetensors fp32, T=1.0",
        backend_kind="native-gpu", status="native", factory=_wemm, weights_gb=52.2,
        hardware="same as d3 (the author runtime has no input cap; 262,144 = the d3 family default; GPU memory at long lengths not yet measured)",
        notes="family d3 of engine/backends/qwen35.py with WeMM weights; author DI engine inference/engine.py (D3Engine, permutation averaging off). "
              "GPU parity NOT yet run (docs/models/qwen-natives-round2.md).",
        production_opts={"linear": "bf16", "budget": 16384, "max_input_tokens": 262144, "warm_steps": 200}),
    ModelSpec(
        id="quyet-1.0-large", aliases=("quyet", "quyet-1-large"),
        hf_repo="chinhnc/Quyet-1.0-Large", revision="d997d58951e3c0da4486cf0884ca9d4d916e95dc",
        licence="Apache-2.0", licence_notice='Apache-2.0; keep NOTICE including its first line "Quyet by Chinh Nguyen" on redistribution. Base google/gemma-4-31B-it.',
        params="31.3B", arch="Gemma-4 dense: 60 layers = 50 sliding-window (1024) + 10 full attention (causal), hidden 5376, merged LoRA r16",
        readout="prompt v2 (single user turn, compact JSON state), option letters A..J (native max 10 options), per-type temperatures from quyet_config.json (choice 1.3007 / score 1.3159 / noul 1.4957)",
        backend_kind="vllm", status="vllm-backed", factory=_quyet, weights_gb=62.5,
        hardware="80+ GB card (bf16 62.5 GB); measured RTX PRO 6000 96 GB",
        notes="Reference profile uses production FP8 + FP8 KV recipe, utilization 0.45 for two-engine fit (GPU gate pending).",
        production_opts={"preset": "ref-prod", "max_input_tokens": 8000, "max_options": 10, "no_truncation": True}),
    ModelSpec(
        id="jeffan-31b-1710", aliases=("jeffan",),
        hf_repo="tattrongvu/Jeffan-31b-1710", revision="cebfa86c2bed2b5c83b12e44de4374b20c87fd79",
        licence="Apache-2.0", licence_notice="Apache-2.0 (LICENSE in the repo since 22 Oct 2026); base google/gemma-4-31B-it (Apache-2.0).",
        params="31.3B", arch="Gemma-4 dense (Gemma-4-31B base): 60 layers = 50 sliding-window (1024) + 10 full attention (causal), hidden 5376",
        readout="dm_decision_engine answer-code readout (layout state_first): system line + State/Question/Options user turn, single-token codes A..Z, AA.. (255), restricted softmax T=1, conditional read-twice re-read below top-1 0.9",
        backend_kind="vllm", status="vllm-backed", factory=_jeffan, weights_gb=62.6,
        hardware="FP8 weights + FP8 KV: one 96 GB card shared with another model (util 0.44); bf16 needs 80+ GB",
        notes="Served caps: 8,192 tokens first read (gateway limit), read-twice prompt up to 16,440 (else the first read stands, as in the author path).",
        production_opts={"preset": "fp8-kv-colo-bi", "max_input_tokens": 8192, "max_options": 255}),
    ModelSpec(
        id="gemma-4-31b-it", aliases=("gemma-4-31b", "gemma4-code-v1"),
        hf_repo="google/gemma-4-31B-it", revision="842da3794eaa0b77d5f08bae87a17459d91ff475",
        licence="Apache-2.0", licence_notice="Apache-2.0 (Google DeepMind; the model card front matter says apache-2.0 and links ai.google.dev/gemma/docs/gemma_4_license; "
                                             "the repo ships no LICENSE file at this revision). Keep Google's notices and attribution on redistribution of the weights or a fine-tune.",
        params="31B (32.7B with the vision tower)", arch="Gemma-4 dense: 60 layers = 50 sliding-window (1024) + 10 full attention (causal for text), hidden 5376, "
                                                       "final-logit soft-capping 30; same text stack as quyet-1.0-large and jeffan-31b-1710 (equal head sizes and rope; Jeffan's config.json stores the global-layer head fields differently and was re-saved with a newer transformers)",
        readout="gemma4-code-v1: Jeffan's answer-code readout (layout state_first) with ONE read: system line + State/Question/Options user turn, single-token codes "
                "A..Z, AA.. (255), restricted softmax T=1, no conditional re-read; the checkpoint's own chat template with enable_thinking=False",
        backend_kind="vllm", status="vllm-backed", factory=_gemma4, weights_gb=62.5,
        hardware="bf16 (default preset) needs one 96 GB card: 86.2 GiB whole-GPU peak at util 0.9 (RTX PRO 6000, measured 13 Nov 2026); the FP8 presets "
                 "(opt-in, not parity-verified) share a card at util 0.44 (42.3 GiB); presets are Jeffan's flags with --max-model-len 8200",
        notes="The generic Gemma-4-31B template for stock google/gemma-4-31B-it and for fine-tunes of it (set REAX_MODEL / --model gemma4-code-v1 and point the model dir at the "
              "fine-tune). Registry entry only: no reference image, no production profile (production_opts empty). docs/models/gemma-4-31b-it.md."),
    # KnowLine-31B front end (engine/backends/knowline.py; docs/models/knowline-31b.md). One template per release setup; the readout
    # temperature of each release is folded into its weights (final norm weight) and config (final_logit_softcapping), so the
    # engine serves config.json as published. GPU parity not measured yet.
    ModelSpec(
        id="knowline-31b-gen1", aliases=("knowline31-gen1",),
        hf_repo="PelaAI/KnowLine-31B-Gen1", revision="7d21f7832d0db289f533cd0c22b2cc604cd925d5",
        licence="Apache-2.0", licence_notice=_KL_LICENCE,
        params="31.3B incl. the vision tower (62.5 GB bf16)", arch=_KL_ARCH + "; soft-cap 20.8333 = 30 / 1.44",
        readout="knowline31-gen1: KnowLine chat layout (chat template, instruction + Question/Options user turn, prompt text ends 'Answer:'), "
                "read twice up to 3,000 tokens per request, labels ' A'.. (255), softmax over the labels, score questions / 0.6944, others T=1 (T=1.44 in the weights)",
        backend_kind="vllm", status="vllm-backed", factory=_knowline("knowline31-gen1", "knowline-31b-gen1"), weights_gb=62.5,
        hardware="bf16 needs one 96 GB card (62.5 GB weights); preset bf16, --max-model-len 131080",
        notes="Weights byte-identical to knowline-31b-gen1.5. Text only (the author's image / box path is not served). GPU parity pending."),
    ModelSpec(
        id="knowline-31b-gen1.5", aliases=("knowline31-gen1.5",),
        hf_repo="PelaAI/KnowLine-31B-Gen1.5", revision="35e7d7a9073c83151a35b1ff93c4ba1b474e78e2",
        licence="Apache-2.0", licence_notice=_KL_LICENCE,
        params="31.3B incl. the vision tower (62.5 GB bf16)", arch=_KL_ARCH + "; soft-cap 20.8333 = 30 / 1.44",
        readout="knowline31-gen1.5: knowline31-gen1 plus the question header for requests read twice does not cover (read once with "
                "'Questions that will be asked ...' before the state when the longest prompt fits 32,768 tokens)",
        backend_kind="vllm", status="vllm-backed", factory=_knowline("knowline31-gen1.5", "knowline-31b-gen1.5"), weights_gb=62.5,
        hardware="bf16 needs one 96 GB card (62.5 GB weights); preset bf16, --max-model-len 131080",
        notes="Same weight files as knowline-31b-gen1 (equal LFS sha256); only the front end differs. GPU parity pending."),
    ModelSpec(
        id="knowline-31b-gen2", aliases=("knowline31-gen2",),
        hf_repo="PelaAI/KnowLine-31B-Gen2", revision="fd99a9ed2255d8a67dd47a44cc429e638f611593",
        licence="Apache-2.0", licence_notice=_KL_LICENCE,
        params="31.3B incl. the vision tower (62.5 GB bf16)", arch=_KL_ARCH + "; soft-cap 23.6220 = 30 / 1.27",
        readout="knowline31-gen2: the knowline31-gen1 layout and read twice, score questions / 0.7874, others T=1 (T=1.27 in the weights)",
        backend_kind="vllm", status="vllm-backed", factory=_knowline("knowline31-gen2", "knowline-31b-gen2"), weights_gb=62.5,
        hardware="bf16 needs one 96 GB card (62.5 GB weights); preset bf16, --max-model-len 131080",
        notes="Text only. GPU parity pending."),
    ModelSpec(
        id="copernicus-31b", aliases=("copernicus31",),
        hf_repo="Poindexter-Labs/Copernicus-31B", revision="ae28efb0ae759c3494a1078c0a56eda10a9adb38",
        licence="Apache-2.0", licence_notice="Apache-2.0 (model card front matter; the repo ships no LICENSE file at this revision; ATTRIBUTION.md names "
                                             "PelaAI/KnowLine-31B-Gen1 and sthanika-ai/Sieve-31B-v3, both Apache-2.0, base google/gemma-4-31B-it). Keep ATTRIBUTION.md and the upstream notices.",
        params="31.3B incl. the vision tower (62.5 GB bf16)", arch=_KL_ARCH + "; soft-cap 20.8333 (KnowLine Gen1's value) while the final norm is about stock / 1.28",
        readout="copernicus31: the knowline31-gen1 layout and read twice (copernicus_server.py = knowline_server.py renamed), no per-type temperatures (T=1 for every type)",
        backend_kind="vllm", status="vllm-backed", factory=_knowline("copernicus31", "copernicus-31b"), weights_gb=62.5,
        hardware="bf16 needs one 96 GB card (62.5 GB weights); preset bf16, --max-model-len 131080",
        notes="Merge (evolutionary) of KnowLine-31B-Gen1 and Sieve-31B-v3 per ATTRIBUTION.md. Text only. GPU parity pending."),
    ModelSpec(
        id="karpo-decision-31b", aliases=("karpo", "karpo-blocks-v1", "karpo-decision-31B"),
        hf_repo="MachinePulseAI/karpo-decision-31B", revision="b8e6fd7463cea8662c556d6257955d7ef9c10d19",
        licence="Apache-2.0", licence_notice="Apache-2.0, \"Copyright 2026 MachinePulse Pte. Ltd.\" (LICENSE, NOTICE in the repo); a modified "
                                             "google/gemma-4-31B-it, Gemma 4 under its own licence (licenses/Gemma-4-LICENSE). Keep LICENSE, NOTICE and "
                                             "the Gemma licence on redistribution; attribution line requested, not required.",
        params="31.3B bf16 + 255 x 5,376 fp32 readout", arch="Gemma-4 31B dense fine-tune (decoder projections trained): 60 layers = 50 sliding-window "
                                                             "(1024) + 10 global; the global layers attend BIDIRECTIONALLY over the request, branches never "
                                                             "see each other (karpo-blocks-v1); hidden 5376, tied embeddings, final-logit soft cap 30",
        readout="karpo-blocks-v1 (the author's own serving): shared block (system, every question's instructions, \"Context:\" + state) and one branch "
                "per question (options labelled (A).., (IV), reply line, model turn, \"Answer: (\"); readout.safetensors (fp32 rows = the tied embedding "
                "rows of the 255 code tokens) on the last token's final hidden state in fp32, soft cap 30, restricted softmax, T=1 for all types",
        backend_kind="native-gpu", status="native", factory=_karpo, weights_gb=62.5,
        hardware="bf16 needs one 80-96 GB card: 62.5 GB weights (text stack ~61 GB; the vision tower is not loaded) + activations; sdpa with "
                 "explicit masks (no flash path); dtype=fp32 is a reference arm only (does not fit 96 GB)",
        notes="Native torch backend (engine/backends/karpo_gemma.py) on the Transformers Gemma-4 text modules with per-layer-type masks; vLLM cannot "
              "serve it (text attention there is causal). Text only (requests with images are refused). Multi-question /v1/systemone requests use "
              "the author's shared-block + branches layout (encode_request). NOT parity-verified yet: docs/models/karpo-decision-31b.md."),
    ModelSpec(
        id="rune-26b-a4b", aliases=("rune", "s1-pro", "rune-26b-a4b-v3"),
        hf_repo="surogate/rune-26b-a4b-GGUF", revision="c6b360d47895bb77bdf3805a13ee5a5557ab1921",
        licence="Apache-2.0", licence_notice="Apache-2.0 (base google/gemma-4-26B-A4B-it). HF-gated: each operator accepts the gate with their own account; do not mirror the weights.",
        params="~26B (4B active)", arch="Gemma-4 MoE (from the base config: 30 layers, 25 sliding + 5 full attention, 128 experts top-8); the repo name says GGUF but the files are bf16 safetensors",
        readout="Surogate decisions v1 (system line + SHARED STATE JSON user turn), letters A..Z then single-token two-letter codes, raw soft-capped logits / T=2.0",
        backend_kind="vllm", status="vllm-backed", factory=_rune, gated=True, weights_gb=52,
        hardware="80+ GB card (60 GB minimum); measured RTX PRO 6000 97.9 GB",
        notes="Rune's own config.json is not readable without the gate; architecture is taken from the base model's config. "
              "REAX_PROFILE=reference uses the ref-pool preset = the flags of the REAX s1-pro pool runtime (text only; the weights are "
              "verified against manifests/s1-pro-v1.json by the image entrypoint).",
        production_opts={"preset": "ref-pool", "max_input_tokens": 4096, "max_options": 64}),
    ModelSpec(
        id="blink-v0.3-26b-a4b", aliases=("blink", "s1-fast-2"),
        hf_repo="PixilabAI/Blink-v0.3-26B-A4B-NVFP4", revision="08caad20c1574fb76341ca809ff38fdb081f7d4a",
        licence="Apache-2.0", licence_notice="Apache-2.0 per the model card tag (base google/gemma-4-26B-A4B-it, Apache-2.0); the repo ships no LICENSE file. Weights are not mirrored here.",
        params="~26B (4B active)", arch="Gemma-4 MoE, NVFP4 (ModelOpt) checkpoint, 17.5 GB; needs a Blackwell GPU (NVFP4)",
        readout="Surogate decisions v1 (same prompt as Rune), letters A..Z (two-letter codes above 26 options), softmax over processed logprobs / T=1.3",
        backend_kind="vllm", status="vllm-backed", factory=_blink, weights_gb=17.5,
        hardware="Blackwell GPU (NVFP4); 31 GiB peak measured at utilization 0.30, 32k context; measured RTX PRO 6000",
        notes="serving recipe = vLLM with the bi1 preset (batch-invariant, c1 zero flips); the author's own readme serves it with plain vLLM. "
              "REAX_PROFILE=reference uses the ref-prod preset (the s1-fast production flags at gpu_memory_utilization 0.45).",
        production_opts={"preset": "ref-prod", "max_input_tokens": 8000}),
    ModelSpec(
        id="gutsy-0.8b", aliases=("gutsy", "s1-cpu"),
        hf_repo="kouhxp/gutsy", revision="f9995fe26a337f1a4ea3f1a5ed38c9799e5a8f63",
        licence="Apache-2.0", licence_notice="Apache-2.0; base Qwen3.5-0.8B.",
        params="0.8B", arch="Qwen3.5-0.8B GGUF Q8_0 (llama.cpp)",
        readout="author prompt (State/Question/Options), letters A..P, one pass, per-type temperatures (choice 1.0628 / score 1.0 / yes-no 0.7652)",
        backend_kind="gguf-cpu", status="cpu", factory=_gguf("gutsy-0.8b"), weights_gb=0.8,
        hardware="CPU only (AVX2 or NEON), >= 4 cores, 4 GB RAM; ~1 s/decision on 4 cores",
        notes="backend: engine/backends/gguf_cpu.py (llama.cpp CPU)"),
    ModelSpec(
        id="plumb-4b-q8", aliases=("s1-lite", "plumb-q8"),
        hf_repo="crh225/plumb-4b-GGUF", revision="71c1c57e523219124f7be9c486d475d19891185f",
        licence="Apache-2.0", licence_notice="see model card",
        params="4.2B", arch="Plumb-4B, GGUF Q8_0 (llama.cpp)",
        readout="same jevk5 prompt and T=2.07 as plumb-4b; Q8-vs-bf16 mean probability distance 0.115",
        backend_kind="gguf-cpu", status="cpu", factory=_gguf("plumb-4b-q8"), weights_gb=4.5,
        hardware="CPU works but is slow; manifest asks one NVIDIA GPU >= 8 GB",
        notes="backend: engine/backends/gguf_cpu.py (llama.cpp CPU)"),
    ModelSpec(
        id="s1-llm-auto-router", aliases=("llm-auto-router",),
        hf_repo="decisionmodels/s1-llm-auto-router", revision="572c5b6cdb53b77fbb26ed33568ebbc5b71c69c0",
        licence="MIT", licence_notice="MIT; base jhu-clsp/mmBERT-small.",
        params="~0.1B (ONNX, int8 embeddings, 183 MB)", arch="mmBERT-small student encoder (11 layers) with 7 fixed classification heads",
        readout="NOT a letter-logit readout: encoder + 7 fixed heads (category 9-way, difficulty 5, stakes 4, 4 binary flags), softmax / sigmoid with per-head temperatures from meta.json; no prompt, fixed questions only",
        backend_kind="onnx-cpu", status="classifier", model_kind="classifier_heads", factory=_onnx_heads("s1-llm-auto-router"),
        weights_gb=0.2, hardware="CPU (onnxruntime), p50 13.9 ms on 4 pinned cores (model card); see docs/models/s1-llm-auto-router.md",
        notes="classifier_heads kind: served at POST /v1/classify (and the production-compatible /internal/v1/decide, /v1/systemone) by engine/serve.py; execution is identical to the reference path"),
)

REGISTRY: dict[str, ModelSpec] = {s.id: s for s in _SPECS}
_ALIASES = {a: s.id for s in _SPECS for a in s.aliases}


def get(model_id: str) -> ModelSpec:
    mid = _ALIASES.get(model_id, model_id)
    if mid not in REGISTRY:
        raise KeyError(f"unknown model {model_id!r}; known: {', '.join(REGISTRY)}")
    return REGISTRY[mid]


def build(model_id: str, model_dir, **opts):
    """Construct the Backend of a model: build('quyet-1.0-large', '/model', preset='fp8-kv')."""
    spec = get(model_id)
    if spec.factory is None:
        raise NotImplementedError(f"{spec.id} has status {spec.status}: no backend ({spec.notes})")
    return spec.factory(model_dir, **opts)


def table() -> str:
    cols = ("id", "status", "backend", "params", "licence", "weights", "hf repo @ revision")
    rows = [(s.id, s.status, s.backend_kind, s.params, s.licence, f"{s.weights_gb:g} GB" + (" gated" if s.gated else ""),
             f"{s.hf_repo}@{s.revision[:8]}") for s in REGISTRY.values()]
    w = [max(len(c), *(len(r[i]) for r in rows)) for i, c in enumerate(cols)]
    line = lambda r: "  ".join(v.ljust(w[i]) for i, v in enumerate(r)).rstrip()  # noqa: E731
    return "\n".join([line(cols), line(["-" * x for x in w]), *map(line, rows)])


def main(argv=None):
    ap = argparse.ArgumentParser(description="REAX Engine model registry")
    ap.add_argument("--json", action="store_true", help="print full records")
    ap.add_argument("model", nargs="?", help="show one model")
    a = ap.parse_args(argv)
    if a.model:
        print(json.dumps(get(a.model).record(), indent=1))
    elif a.json:
        print(json.dumps([s.record() for s in REGISTRY.values()], indent=1))
    else:
        print(table())


if __name__ == "__main__":
    main()
