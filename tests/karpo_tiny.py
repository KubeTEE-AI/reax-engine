"""Tiny synthetic karpo checkpoint (Gemma-4-shaped, random weights) and a character-level Gemma-like tokenizer, for CPU tests.

The checkpoint mirrors MachinePulseAI/karpo-decision-31B's files and formats at toy size: config.json (Gemma4ForConditionalGeneration,
string-keyed per_layer_config for the global layers, attention_k_eq_v, proportional rope on the global layers, sliding window,
final_logit_softcapping 30, tied embeddings), safetensors keyed `language_model.*` / `vision_tower.*` (the Gemma4Model body, no
`model.` prefix), decision_config.json ("karpo-blocks-v1", bidirectional), readout.safetensors {"weight": [codes, hidden] F32}.
Layers: 6 = (sliding, sliding, full) x 2, sliding window 6 tokens, so window and bidirectional effects show on short prompts.
"""
from __future__ import annotations

import json
import string
from pathlib import Path

CHAT_PRE = "<bos><|turn>system\n{system}<turn|>\n<|turn>user\n"
CHAT_POST = "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
SPECIALS = ["<bos>", "<eos>", "<pad>", "<mask>", "<|turn>", "<turn|>", "<|channel>", "<channel|>", "<|image|>"]
CODES = list(string.ascii_uppercase)      # single characters = single tokens of the character tokenizer
WINDOW = 6
VOCAB = 65536                             # covers the fullwidth escape brackets (U+FF1C, U+FF1E)


class GemmaLikeTok:
    """One token per character; Gemma-4's chat layout (system turn, user turn, model turn with an empty thought channel)."""
    pad_token_id = 0
    all_special_tokens = SPECIALS

    def get_added_vocab(self):
        return {}

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": self.encode(text)}

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=None):
        assert [m["role"] for m in msgs] == ["system", "user"] and add_generation_prompt and enable_thinking is False
        return CHAT_PRE.format(system=msgs[0]["content"]) + msgs[1]["content"] + CHAT_POST


def config_dict(window=WINDOW):
    types = ["sliding_attention", "sliding_attention", "full_attention"] * 2
    return {
        "architectures": ["Gemma4ForConditionalGeneration"], "model_type": "gemma4", "dtype": "float32",
        "audio_config": None, "audio_token_id": 258881 % VOCAB, "boa_token_id": 256000 % VOCAB, "boi_token_id": 255999 % VOCAB,
        "eoa_token_id": 258883 % VOCAB, "eoa_token_index": 258883 % VOCAB, "eoi_token_id": 258882 % VOCAB, "image_token_id": 258880 % VOCAB,
        "video_token_id": 258884 % VOCAB, "eos_token_id": [1, 106], "initializer_range": 0.02, "tie_word_embeddings": True,
        "vision_soft_tokens_per_image": 4,
        "text_config": {
            "attention_bias": False, "attention_dropout": 0.0, "attention_k_eq_v": True, "bos_token_id": 2, "dtype": "float32",
            "enable_moe_block": False, "eos_token_id": 1, "final_logit_softcapping": 30.0, "head_dim": 8,
            "hidden_activation": "gelu_pytorch_tanh", "hidden_size": 32, "hidden_size_per_layer_input": 0, "initializer_range": 0.5,
            "intermediate_size": 64, "layer_types": types, "max_position_embeddings": 4096, "model_type": "gemma4_text",
            "num_attention_heads": 4, "num_hidden_layers": len(types), "num_key_value_heads": 2, "num_kv_shared_layers": 0,
            "pad_token_id": 0, "per_layer_config": {f"{i:02d}": {"head_dim": 16, "num_key_value_heads": 1}
                                                    for i, t in enumerate(types) if t == "full_attention"},
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional"},
                                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}},
            "sliding_window": window, "tie_word_embeddings": True, "use_bidirectional_attention": "vision", "use_cache": True,
            "use_double_wide_mlp": False, "vocab_size": VOCAB, "vocab_size_per_layer_input": VOCAB,
        },
        "vision_config": {"attention_bias": False, "attention_dropout": 0.0, "default_output_length": 4, "dtype": "float32",
                          "global_head_dim": 8, "head_dim": 8, "hidden_activation": "gelu_pytorch_tanh", "hidden_size": 16,
                          "initializer_range": 0.02, "intermediate_size": 32, "max_position_embeddings": 256,
                          "model_type": "gemma4_vision", "num_attention_heads": 2, "num_hidden_layers": 1, "num_key_value_heads": 2,
                          "patch_size": 4, "pooling_kernel_size": 2, "position_embedding_size": 64, "rms_norm_eps": 1e-6},
    }


def decision_config(codes=CODES, attention="bidirectional", **over):
    dc = {"template": "karpo-blocks-v1", "codes": list(codes), "token_ids": [ord(c) for c in codes], "attention": attention,
          "base_model": "tiny", "marker": "<mask>", "temperatures": {"choice": 1.0, "noul": 1.0, "score": 1.0},
          "max_pixels": 1638400, "readout_dtype": "float32", "backbone": None, "format_version": 1}
    dc.update(over)
    return dc


def make_checkpoint(out, seed=0, window=WINDOW, attention="bidirectional", readout_from_embeddings=True):
    """Write the tiny checkpoint into `out` and return its path."""
    import torch
    from safetensors.torch import save_file
    from transformers import AutoConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4Model
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(config_dict(window), indent=2))
    torch.manual_seed(seed)
    model = Gemma4Model(AutoConfig.from_pretrained(str(out))).eval()
    with torch.no_grad():   # non-trivial norms and layer scalars, so every module matters
        for name, p in model.language_model.named_parameters():
            if name.endswith("norm.weight"):
                p.copy_(1.0 + 0.3 * torch.randn_like(p))
        for layer in model.language_model.layers:
            layer.layer_scalar.fill_(0.8)
    sd = {k: v.contiguous() for k, v in model.state_dict().items()}
    assert "language_model.embed_tokens.weight" in sd and not any(k.startswith("model.") for k in sd)
    save_file(sd, str(out / "model.safetensors"), metadata={"format": "pt"})
    (out / "config.json").write_text(json.dumps(config_dict(window), indent=2))   # save_pretrained would rewrite it; keep the karpo form
    emb = sd["language_model.embed_tokens.weight"]
    rows = emb[[ord(c) for c in CODES]].float()
    if not readout_from_embeddings:
        rows = rows + 0.5 * torch.randn_like(rows)
    save_file({"weight": rows.contiguous()}, str(out / "readout.safetensors"))
    (out / "decision_config.json").write_text(json.dumps(decision_config(attention=attention), indent=1))
    return out
