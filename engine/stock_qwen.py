# SPDX-License-Identifier: MIT
"""Readout template for the STOCK Qwen3.8-27B (family "qwen38" of Qwen35Backend); torch-free, so CI can test it.

The stock model has no trained readout: no decision_config.json, no readout.safetensors, CAUSAL attention in both layer
types. The template therefore reads the model the way an instruct model answers a code-choice prompt:

  prompt    the d3 prompt contract (engine/d3_contract.py, format id "d3-code-readout-v1": system line + State / Question /
            Options user turn, 255 single-token answer codes A..Z, AA.., chat template with thinking off) rendered with the
            stock tokenizer. d3 is built on this very model, so its prompt and its codes are the closest layout (the codes
            derived from the stock tokenizer equal the `codes` and `token_ids` of vllm-sr/d3's decision_config.json).
  readout   the LM-head rows of the answer-code tokens (lm_head.weight[token_ids], fp32), applied to the last hidden state
            of the last prompt token = exactly the logits an HF `generate` step would put on those tokens; softmax over the
            question's options only, temperature 1.0 (restricted softmax, no calibration).
  attention causal (`PplxEngine(causal=True)`): the DeltaNet layers are causal anyway, the full-attention layers get a causal
            mask; the last layer's readout row attends to the whole prompt as it does in the causal model.

`check_model_dir` / `check_text_config` refuse anything that is not this layout (a decision-trained checkpoint, tied
embeddings, other dimensions), so a mis-registered checkpoint fails at load instead of answering with a wrong readout.

Qwen-line entries (`plan_checkpoint(..., accept_finetunes=True)`, backend option `accept_finetunes=True`): rules v2.3 scores every
Qwen 3.8 27B line start/entry in THIS template (same prompt, causal attention, code-row readout, T=1), whatever its own contract.
The three head classes of the line are normalised to the one text stack (`plan_checkpoint` returns where everything is):
  Qwen3_5ForConditionalGeneration  text under `model.language_model.`, `lm_head.weight`; vision tower / MTP head ignored
  Qwen3_5ForCausalLM               text under `model.language_model.` (or `model.`), `lm_head.weight`
  Qwen3_5Model (headless)          text under `language_model.`, no `lm_head.weight`: the code rows come from the tied
                                   `embed_tokens` if tie_word_embeddings, else from the checkpoint's 255-row code readout
                                   (`readout.safetensors` `weight`, rows = the SAME answer-code tokens, checked against the
                                   template's token ids), else the checkpoint is refused
Per-channel/per-tensor FP8 weights (compressed-tensors "float-quantized", e.g. apertixai/cerno) are dequantised to bf16 at load.
Native readout files (decision_config.json, dm_config.json, ...) and `auto_map` are then reported as ignored, never refused; the
engine never imports repository code.
"""
from __future__ import annotations

import json
from pathlib import Path

FAMILY = "qwen38"
PROMPT_FORMAT_ID = "d3-code-readout-v1"   # prompt/answer contract shared with d3 (engine/d3_contract.py)
TEMPERATURE = 1.0
N_CODES = 255

# The text stack the engine (PplxEngine) is built for: Qwen3.5-hybrid, 48 Gated-DeltaNet + 16 full-attention layers.
# Values of Qwen/Qwen3.8-27B@37561816e6 config.json (text_config); Qwen3.5-27B has the same text config.
TEXT_CONFIG = {
    "model_type": "qwen3_5_text",
    "hidden_size": 5120,
    "intermediate_size": 17408,
    "num_hidden_layers": 64,
    "num_attention_heads": 24,
    "num_key_value_heads": 4,
    "head_dim": 256,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 48,
    "linear_conv_kernel_dim": 4,
    "full_attention_interval": 4,
    "attn_output_gate": True,
    "vocab_size": 248320,
    "rms_norm_eps": 1e-06,
}
# files that make a checkpoint a decision-trained model with its own readout (pplx / d3 / reax1 / mammoth, Jeffan, Plumb, Quyet ...):
# the stock template must never be pointed at them (it would read them causally with a plain LM head)
TRAINED_READOUT_FILES = ("decision_config.json", "readout.safetensors", "joint_config.json", "readout.json", "calibration.json",
                         "dm_config.json", "MODEL_MANIFEST.json", "jevk5_config.json", "quyet_config.json",
                         "decider_config.json")  # decider_config.json: apertixai/cerno (added 21 Nov 2026)
ATTENTION_MODES = ("causal", "noncausal_full_attention")  # "causal" = the stock model; the second = the same LM-head readout with noncausal layers (not used by this family)


def expected_layer_types(n_layers: int = 64, interval: int = 4) -> list[str]:
    return ["full_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(n_layers)]


HEAD_CLASSES = ("Qwen3_5ForConditionalGeneration", "Qwen3_5ForCausalLM", "Qwen3_5Model")
TEXT_PREFIXES = ("model.language_model.", "language_model.", "model.")  # tried in this order; the first holding the text stack wins
NATIVE_CONTRACT_FILES = TRAINED_READOUT_FILES  # recorded as ignored for Qwen-line entries


def check_text_config(config: dict, require_untied: bool = True) -> dict:
    """Validate the parsed config.json of a stock checkpoint; returns a summary, raises ValueError naming every mismatch.
    require_untied=False (Qwen-line entries): tie_word_embeddings may be true or absent (absent = false, the HF default)."""
    text = config.get("text_config", config)
    problems = []
    for key, want in TEXT_CONFIG.items():
        if text.get(key) != want:
            problems.append(f"{key}={text.get(key)!r} (stock layout needs {want!r})")
    ties = [v for v in (text.get("tie_word_embeddings"), config.get("tie_word_embeddings")) if v is not None]
    if require_untied and (not ties or any(ties)):  # the readout rows are lm_head.weight[token_ids]: the head must exist as its own tensor
        problems.append(f"tie_word_embeddings={ties or None!r} (stock layout needs an explicit false: the readout rows come from lm_head.weight)")
    if text.get("layer_types") != expected_layer_types(TEXT_CONFIG["num_hidden_layers"], TEXT_CONFIG["full_attention_interval"]):
        problems.append("layer_types is not 3 x linear_attention + 1 x full_attention, repeated")
    rope = text.get("rope_parameters") or {}
    if rope.get("partial_rotary_factor") != 0.25 or rope.get("rope_theta") != 10000000 or rope.get("rope_type") != "default":
        problems.append(f"rope_parameters={rope!r} (engine expects default rope, theta 1e7, partial_rotary_factor 0.25)")
    if problems:
        raise ValueError("not the stock Qwen3.8-27B text stack: " + "; ".join(problems))
    return {"layers": len(text["layer_types"]), "linear": text["layer_types"].count("linear_attention"),
            "full": text["layer_types"].count("full_attention"), "hidden": text["hidden_size"], "vocab": text["vocab_size"]}


def check_model_dir(model_dir, accept_finetunes: bool = False) -> dict:
    """Refuse a directory that is not a stock Qwen3.5-hybrid checkpoint with an untied LM head (accept_finetunes=False), or not a
    servable Qwen 3.8 27B line checkpoint (True). Cheap: reads small JSON files and safetensors headers. Returns the summary."""
    return plan_checkpoint(model_dir, accept_finetunes)["summary"]


def _st_header(path) -> dict:
    """The JSON header of a safetensors file (no tensor data is read)."""
    import struct
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n > 100_000_000:
            raise ValueError(f"{path}: safetensors header of {n} bytes")
        return json.loads(f.read(n))


def _weight_keys(d: Path) -> dict:
    """tensor name -> shard file, from model.safetensors.index.json or the header of a single model.safetensors"""
    index = d / "model.safetensors.index.json"
    if index.exists():
        return json.loads(index.read_text())["weight_map"]
    single = d / "model.safetensors"
    if single.exists():
        return {k: "model.safetensors" for k in _st_header(single) if k != "__metadata__"}
    raise ValueError(f"{d}: neither model.safetensors.index.json nor model.safetensors")


def _weight_format(config: dict) -> str:
    """"bf16" (no quantization_config) or "fp8-dequant" (compressed-tensors float-quantized 8-bit weights, per channel or
    per tensor, static symmetric weight scales, lm_head not quantized); anything else is refused."""
    q = config.get("quantization_config") or config.get("text_config", {}).get("quantization_config")
    if not q:
        return "bf16"
    ok = q.get("quant_method") == "compressed-tensors" and q.get("format") == "float-quantized"
    groups = list((q.get("config_groups") or {}).values())
    for g in groups:
        w = g.get("weights") or {}
        ok = ok and w.get("num_bits") == 8 and w.get("type") == "float" and w.get("strategy") in ("channel", "tensor") \
            and not w.get("dynamic") and w.get("symmetric", True) and w.get("group_size") in (None, 0)
    if not ok or not groups or "lm_head" not in (q.get("ignore") or []):
        raise ValueError(f"unsupported quantization_config ({q.get('quant_method')}/{q.get('format')}): the template loads bf16 weights "
                         "or compressed-tensors FP8 (8-bit float, per-channel/per-tensor weight scales, lm_head unquantized)")
    return "fp8-dequant"


def plan_checkpoint(model_dir, accept_finetunes: bool = False, check_text: bool = True) -> dict:
    """Where the template finds the text stack and the code rows of a Qwen 3.8 27B line checkpoint (torch-free, reads JSON and
    safetensors headers only). Returns {class, prefix, head, head_tensor, readout_token_ids, weights, ignored, auto_map, summary}.

    accept_finetunes=False: exactly the stock rules of `check_model_dir` (any native readout file or auto_map is refused, untied
    lm_head required). True (Qwen-line entries): native readout files and auto_map are listed in `ignored`, the head is resolved
    per class (module docstring); ValueError when no valid head or stack exists."""
    d = Path(model_dir)
    native = [f for f in NATIVE_CONTRACT_FILES if (d / f).exists()]
    config = json.loads((d / "config.json").read_text())
    if not accept_finetunes:
        trained = [f for f in TRAINED_READOUT_FILES if f in native]
        if trained:
            raise ValueError(f"{d} has {', '.join(trained)}: a decision-trained checkpoint, serve it with its own family (d3, pplx, reax1, mammoth), not qwen38")
        if "auto_map" in config:
            raise ValueError(f"{d}/config.json has auto_map (custom modeling code): not a stock checkpoint, and the engine never runs remote code")
    arch = (config.get("architectures") or [None])[0]
    if accept_finetunes and arch not in HEAD_CLASSES:
        raise ValueError(f"architectures={config.get('architectures')!r}: the Qwen-line template serves {', '.join(HEAD_CLASSES)}")
    # check_text=False only after check_model_dir already validated the stack (Qwen35Backend's stock path)
    summary = check_text_config(config, require_untied=not accept_finetunes) if check_text else {}
    try:
        keys = _weight_keys(d)
    except ValueError:
        if accept_finetunes:
            raise
        keys = {}  # stock rules as before: the weight map is checked only when it is there (PplxEngine fails later without weights)
    prefix = next((p for p in TEXT_PREFIXES if f"{p}embed_tokens.weight" in keys and f"{p}layers.0.input_layernorm.weight" in keys
                   and not (p == "model." and any(k.startswith("model.language_model.") for k in keys))), None)
    if prefix is None:
        if accept_finetunes:
            raise ValueError(f"no text stack under {' / '.join(TEXT_PREFIXES)} (embed_tokens.weight + layers.0.*) in the weight map")
        prefix = "model.language_model."  # stock layout
    text = config.get("text_config", config)
    tied = bool(text.get("tie_word_embeddings", config.get("tie_word_embeddings", False)))
    plan = {"class": arch, "prefix": prefix, "head": None, "head_tensor": None, "readout_token_ids": None,
            "weights": _weight_format(config), "ignored": native + (["auto_map"] if "auto_map" in config else []),
            "auto_map": "auto_map" in config, "summary": summary}
    if "lm_head.weight" in keys or (not keys and not accept_finetunes):
        plan.update(head="lm_head", head_tensor="lm_head.weight")
    elif not accept_finetunes:
        raise ValueError("model.safetensors.index.json has no lm_head.weight (tied embeddings?): the stock readout needs the LM-head rows")
    elif tied:
        plan.update(head="tied_embed", head_tensor=f"{prefix}embed_tokens.weight")
    elif (d / "readout.safetensors").exists():
        h = _st_header(d / "readout.safetensors").get("weight")
        dc = json.loads((d / "decision_config.json").read_text()) if (d / "decision_config.json").exists() else {}
        ids = dc.get("token_ids")
        if not h or h["shape"] != [N_CODES, text["hidden_size"]] or not isinstance(ids, list) or len(ids) != N_CODES:
            raise ValueError(f"{d}: no lm_head.weight, tie_word_embeddings false, and readout.safetensors is not a {N_CODES} x "
                             f"{text['hidden_size']} code readout with decision_config.json token_ids: no code rows to read")
        plan.update(head="readout_rows", head_tensor="readout.safetensors:weight", readout_token_ids=[int(i) for i in ids])
    else:
        raise ValueError(f"{d}: no lm_head.weight, tie_word_embeddings false and no readout.safetensors code readout: "
                         "the template has no LM-head rows to read (refused)")
    return plan


def engine_config(token_ids, temperature: float = TEMPERATURE, attention_mode: str = "causal", plan: dict | None = None) -> dict:
    """The decision_config equivalent handed to PplxEngine(decision_cfg=...): attention mode (causal for the stock model), last-position
    readout of the LM-head rows `slot_ids` (the answer-code token ids, in code order), temperature."""
    ids = [int(i) for i in token_ids]
    if len(ids) != N_CODES or len(set(ids)) != N_CODES or min(ids) < 0:
        raise ValueError(f"need {N_CODES} distinct non-negative answer-code token ids, got {len(ids)} ({len(set(ids))} distinct)")
    if attention_mode not in ATTENTION_MODES:
        raise ValueError(f"attention_mode must be one of {ATTENTION_MODES}, not {attention_mode!r}")
    cfg = {"temperature": float(temperature), "attention_mode": attention_mode, "pooling": "last", "readout": "slot_lm", "slot_ids": ids}
    if plan is not None and (plan["head"] != "lm_head" or plan["weights"] != "bf16" or plan["prefix"] != "model.language_model."):
        # non-stock head class: tell PplxEngine where the stack and the code rows are (stock checkpoints keep the old config)
        if plan["head"] == "readout_rows" and plan["readout_token_ids"] != ids:
            raise ValueError("readout.safetensors rows are not the template's answer-code tokens (decision_config.json token_ids differ): refused")
        cfg.update(text_prefix=plan["prefix"], head=plan["head"], head_tensor=plan["head_tensor"], dequant=plan["weights"] == "fp8-dequant")
    return cfg
