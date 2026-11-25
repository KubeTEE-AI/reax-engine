"""Qwen 3.8 27B line in the `qwen38` template: the three head classes, FP8 dequantisation, one request per engine step.

Torch-free (CI):  the five named line checkpoints (Qwen/Qwen3.8-27B, tattrongvu/Jeffan-27B-1211, apertixai/cerno-27b-v1.1,
                  vllm-sr/d3-ultra, Rover00/WeMM-JEV at their pinned revisions; fixture = config.json + safetensors header names, no
                  weights) resolve to the right text prefix / code-row source / weight format with accept_finetunes=True and are
                  refused by the strict stock rules; the batch-1 limit in Qwen35Backend.run, its warm-up and the serve.py scheduler.
With torch + safetensors: tiny synthetic checkpoints of each class (the real tensor names, small dims) through the real
                  PplxEngine.__init__ on CPU; the readout rows come from lm_head / tied embed_tokens / readout.safetensors, FP8 weights
                  are dequantised exactly (fp8 value x scale).
"""
import json
import queue
import threading
import time
from pathlib import Path

import pytest

from engine import serve, stock_qwen
from engine.backends import qwen35
from engine.backends.base import Encoded

FIX = Path(__file__).parent / "fixtures"
LINE = json.loads((FIX / "qwen38_line_checkpoints.json").read_text())["repos"]
STOCK_CFG = json.loads((FIX / "qwen38_config.json").read_text())
CODE_IDS = json.loads((FIX / "qwen38_template.json").read_text())["token_ids"]

# what the template must find in each named start (21 Nov 2026 headers)
EXPECTED = {
    "Qwen/Qwen3.8-27B": ("Qwen3_5ForConditionalGeneration", "model.language_model.", "lm_head", "bf16", []),
    "tattrongvu/Jeffan-27B-1211": ("Qwen3_5ForCausalLM", "model.language_model.", "lm_head", "bf16", ["dm_config.json", "auto_map"]),
    "apertixai/cerno-27b-v1.1": ("Qwen3_5ForCausalLM", "model.language_model.", "lm_head", "fp8-dequant", ["decider_config.json"]),
    "vllm-sr/d3-ultra": ("Qwen3_5Model", "language_model.", "readout_rows", "bf16", ["decision_config.json", "readout.safetensors", "MODEL_MANIFEST.json", "auto_map"]),
    "Rover00/WeMM-JEV": ("Qwen3_5Model", "language_model.", "readout_rows", "bf16", ["decision_config.json", "readout.safetensors", "auto_map"]),
}


def _materialise(d: Path, repo: str) -> Path:
    """A weightless directory with the repo's config.json, small JSON files and the full weight map (header names expanded)."""
    r = LINE[repo]
    (d / "config.json").write_text(json.dumps(r["config"]))
    keys = {}
    for pat, t in r["tensors"].items():
        if pat.endswith("visual.*"):
            keys[pat[:-1] + "blocks.0.attn.qkv.weight"] = "vision.safetensors"
            continue
        names = [pat.replace("{i}", str(i)) for i in range(t["n"])] if "{i}" not in pat else []
        if "{i}" in pat:  # layer pattern: the indices of the matching layer type (full_attention every 4th layer)
            types = r["config"].get("text_config", r["config"])["layer_types"]
            kind = "full_attention" if ".self_attn." in pat else "linear_attention" if ".linear_attn." in pat else None
            idx = [i for i, k in enumerate(types) if kind is None or k == kind][: t["n"]] if not pat.startswith("mtp.") else range(t["n"])
            names = [pat.replace("{i}", str(i)) for i in idx]
        for n in names:
            if t["in_index"]:
                keys[n] = "model-00001.safetensors"
    (d / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": keys}))
    for f in r["files"]:
        if f in stock_qwen.NATIVE_CONTRACT_FILES and f != "decision_config.json":
            (d / f).write_text("{}")
    if r["decision_config"]:
        (d / "decision_config.json").write_text(json.dumps(r["decision_config"]))
    if "readout.safetensors" in r["files"]:  # header only (safetensors format: 8-byte length + JSON header), the data is not needed
        t = r["tensors"]["weight"]
        hdr = json.dumps({"weight": {"dtype": t["dtype"], "shape": t["shape"], "data_offsets": [0, 0]}}).encode()
        (d / "readout.safetensors").write_bytes(len(hdr).to_bytes(8, "little") + hdr)
    return d


@pytest.mark.parametrize("repo", sorted(EXPECTED))
def test_named_line_checkpoints_resolve(tmp_path, repo):
    cls, prefix, head, weights, ignored = EXPECTED[repo]
    d = _materialise(tmp_path, repo)
    plan = stock_qwen.plan_checkpoint(d, accept_finetunes=True)
    assert (plan["class"], plan["prefix"], plan["head"], plan["weights"]) == (cls, prefix, head, weights)
    assert sorted(plan["ignored"]) == sorted(ignored) and plan["summary"]["layers"] == 64 and plan["summary"]["linear"] == 48
    if head == "readout_rows":  # the headless d3-format starts carry exactly the template's code tokens
        assert plan["readout_token_ids"] == CODE_IDS
    cfg = stock_qwen.engine_config(CODE_IDS, plan=plan)
    assert cfg["attention_mode"] == "causal" and cfg["temperature"] == 1.0 and cfg["slot_ids"] == CODE_IDS
    if (prefix, head, weights) == ("model.language_model.", "lm_head", "bf16"):  # stock layout (base, Jeffan-27B): the exact
        assert cfg == stock_qwen.engine_config(CODE_IDS)                            # engine config the base passed parity with
    else:
        assert cfg["text_prefix"] == prefix and cfg["head"] == head and cfg["dequant"] == (weights == "fp8-dequant")


@pytest.mark.parametrize("repo", sorted(EXPECTED))
def test_strict_stock_rules_unchanged_for_the_line(tmp_path, repo):
    """Without accept_finetunes only the stock base passes (the reviewed qwen3.8-27b behaviour)."""
    d = _materialise(tmp_path, repo)
    if repo == "Qwen/Qwen3.8-27B":
        assert stock_qwen.check_model_dir(d)["layers"] == 64
        return
    with pytest.raises(ValueError, match="decision-trained|auto_map|tie_word_embeddings|lm_head"):
        stock_qwen.check_model_dir(d)


def test_headless_refusals(tmp_path):
    repo = "vllm-sr/d3-ultra"
    d = _materialise(tmp_path, repo)
    plan = stock_qwen.plan_checkpoint(d, accept_finetunes=True)
    with pytest.raises(ValueError, match="answer-code tokens"):       # readout rows of other tokens: never read as code rows
        stock_qwen.engine_config(list(range(1000, 1255)), plan=plan)
    (d / "readout.safetensors").unlink()                             # no lm_head, untied, no code readout -> refused clearly
    with pytest.raises(ValueError, match="no LM-head rows"):
        stock_qwen.plan_checkpoint(d, accept_finetunes=True)
    cfg = json.loads((d / "config.json").read_text())
    cfg["text_config"]["tie_word_embeddings"] = True                 # tied: the code rows are embed_tokens rows
    (d / "config.json").write_text(json.dumps(cfg))
    p = stock_qwen.plan_checkpoint(d, accept_finetunes=True)
    assert p["head"] == "tied_embed" and p["head_tensor"] == "language_model.embed_tokens.weight"


def test_other_classes_and_quantisations_refused(tmp_path):
    d = _materialise(tmp_path, "tattrongvu/Jeffan-27B-1211")
    cfg = json.loads((d / "config.json").read_text())
    for arch in (["Qwen3NextForCausalLM"], ["JeffanForDecision"]):
        (d / "config.json").write_text(json.dumps({**cfg, "architectures": arch}))
        with pytest.raises(ValueError, match="architectures"):
            stock_qwen.plan_checkpoint(d, accept_finetunes=True)
    for q in ({"quant_method": "gptq", "bits": 4}, {"quant_method": "compressed-tensors", "format": "pack-quantized", "config_groups": {}}):
        (d / "config.json").write_text(json.dumps({**cfg, "quantization_config": q}))
        with pytest.raises(ValueError, match="unsupported quantization_config"):
            stock_qwen.plan_checkpoint(d, accept_finetunes=True)
    (d / "config.json").write_text(json.dumps({**cfg, "hidden_size": 4096}))
    with pytest.raises(ValueError, match="hidden_size"):              # other text dimensions stay refused for entries too
        stock_qwen.plan_checkpoint(d, accept_finetunes=True)


# ---------------------------------------------------------------------------------------------- tiny checkpoints, real engine
def _tiny_text(vocab=300, tie=False):
    t = dict(STOCK_CFG["text_config"])
    t.update(hidden_size=64, intermediate_size=96, num_hidden_layers=4, layer_types=["linear_attention"] * 3 + ["full_attention"],
             num_attention_heads=4, num_key_value_heads=2, head_dim=16, linear_key_head_dim=8, linear_value_head_dim=8,
             linear_num_key_heads=2, linear_num_value_heads=4, vocab_size=vocab, tie_word_embeddings=tie)
    return t


def _tiny_shapes(t):
    from tests.test_qwen38_template import _shapes
    return _shapes(t)


QUANT = {"quant_method": "compressed-tensors", "format": "float-quantized", "ignore": ["lm_head"],
         "config_groups": {"group_0": {"targets": ["Linear"], "weights": {"num_bits": 8, "type": "float", "strategy": "channel",
                                                                           "dynamic": False, "symmetric": True, "group_size": None}}}}
LINEAR_NAMES = ("proj.weight", "in_proj_qkv.weight", "in_proj_z.weight", "in_proj_a.weight", "in_proj_b.weight")


def _write_class(d, torch, kind, *, fp8=False, tie=False, vocab=300):
    """kind: cond (Qwen3_5ForConditionalGeneration), causal (Qwen3_5ForCausalLM, model.language_model.*), causal_plain (model.*),
    headless (Qwen3_5Model, language_model.*, readout.safetensors). Returns (tensors written, head rows source tensor)."""
    from safetensors.torch import save_file
    t = _tiny_text(vocab, tie)
    g = torch.Generator().manual_seed(1)
    rnd = lambda *s: torch.randn(*s, generator=g).to(torch.bfloat16)  # noqa: E731
    prefix = {"cond": "model.language_model.", "causal": "model.language_model.", "causal_plain": "model.", "headless": "language_model."}[kind]
    lin, full = _tiny_shapes(t)
    ts = {prefix + "embed_tokens.weight": rnd(vocab, 64), prefix + "norm.weight": rnd(64)}
    for i, k in enumerate(t["layer_types"]):
        for name, shape in (lin if k == "linear_attention" else full).items():
            w = rnd(*shape)
            if fp8 and name.endswith(LINEAR_NAMES) and len(shape) == 2:
                scale = (w.float().abs().amax(1, keepdim=True) / 448.0).clamp_min(1e-8)
                ts[f"{prefix}layers.{i}.{name}"] = (w.float() / scale).to(torch.float8_e4m3fn)
                ts[f"{prefix}layers.{i}.{name}_scale"] = scale.to(torch.bfloat16)
            else:
                ts[f"{prefix}layers.{i}.{name}"] = w
    head = None
    if kind != "headless" and not tie:
        head = ts["lm_head.weight"] = rnd(vocab, 64)
    if kind == "cond":
        ts["model.visual.blocks.0.attn.qkv.weight"] = rnd(8, 8)
        ts["mtp.fc.weight"] = rnd(4, 4)
    if kind == "headless":
        ts["visual.blocks.0.attn.qkv.weight"] = rnd(8, 8)
    save_file(ts, str(d / "model.safetensors"))
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "model.safetensors" for k in ts}}))
    arch = {"cond": "Qwen3_5ForConditionalGeneration", "causal": "Qwen3_5ForCausalLM", "causal_plain": "Qwen3_5ForCausalLM", "headless": "Qwen3_5Model"}[kind]
    if kind in ("cond", "headless"):
        cfg = {**STOCK_CFG, "architectures": [arch], "text_config": t, "tie_word_embeddings": tie}
    else:
        cfg = {**t, "architectures": [arch]}
    if kind != "cond":
        cfg["auto_map"] = {"AutoModel": "modeling_x.X"}                       # remote code: ignored, never imported
    if fp8:
        cfg["quantization_config"] = QUANT
    (d / "config.json").write_text(json.dumps(cfg))
    if kind == "headless" and not tie:
        head = torch.randn(255, 64, generator=g)
        save_file({"weight": head}, str(d / "readout.safetensors"))
        (d / "decision_config.json").write_text(json.dumps({"token_ids": list(range(10, 265)), "attention_mode": "prefix_bidir", "temperature": 1.3}))
    return ts, head, prefix


def _engine(d, monkeypatch):
    from engine import pplx_engine
    monkeypatch.setattr(stock_qwen, "check_text_config", lambda cfg, require_untied=True: {"layers": 4})   # tiny dims, not the 27B
    plan = stock_qwen.plan_checkpoint(d, accept_finetunes=True)
    cfg = stock_qwen.engine_config(list(range(10, 265)), plan=plan)
    return plan, pplx_engine.PplxEngine(d, device="cpu", linear_mode="bf16", causal=True, decision_cfg=cfg)


@pytest.mark.parametrize("kind", ["cond", "causal", "causal_plain"])
def test_tiny_lm_head_classes_load(tmp_path, monkeypatch, kind):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    ts, head, prefix = _write_class(tmp_path, torch, kind)
    plan, eng = _engine(tmp_path, monkeypatch)
    assert plan["prefix"] == prefix and plan["head"] == "lm_head"
    assert eng.causal is True and not eng.prefix_bidir and eng.temperature == 1.0                     # template, not the native contract
    assert eng.readout.dtype == torch.float32 and torch.equal(eng.readout, head[torch.arange(10, 265)].float())
    assert torch.equal(eng.embed, ts[prefix + "embed_tokens.weight"]) and len(eng.layers) == 4        # __init__ asserts nothing else is left


def test_tiny_headless_class_reads_the_code_readout(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    ts, head, prefix = _write_class(tmp_path, torch, "headless")
    plan, eng = _engine(tmp_path, monkeypatch)
    assert plan["head"] == "readout_rows" and prefix == "language_model."
    assert eng.causal is True and not eng.prefix_bidir and eng.temperature == 1.0                     # decision_config's prefix_bidir / T ignored
    assert eng.readout.dtype == torch.float32 and torch.equal(eng.readout, head)
    # the d3 family path on the same directory is unchanged (its own readout, its own attention mode)
    from engine import pplx_engine
    d3 = pplx_engine.PplxEngine(tmp_path, device="cpu", linear_mode="bf16")
    assert d3.prefix_bidir is True and d3.temperature == 1.3


def test_tiny_tied_headless_reads_embed_rows(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    ts, _, prefix = _write_class(tmp_path, torch, "headless", tie=True)
    plan, eng = _engine(tmp_path, monkeypatch)
    assert plan["head"] == "tied_embed"
    assert torch.equal(eng.readout, ts[prefix + "embed_tokens.weight"][torch.arange(10, 265)].float())


def test_tiny_fp8_checkpoint_is_dequantised_exactly(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    ts, head, prefix = _write_class(tmp_path, torch, "causal", fp8=True)
    plan, eng = _engine(tmp_path, monkeypatch)
    assert plan["weights"] == "fp8-dequant"
    p = prefix + "layers.0.mlp.down_proj.weight"
    want = (ts[p].float() * ts[p + "_scale"].float()).to(torch.bfloat16)
    got = _linear_weight(eng.layers[0]["down"], torch)
    assert got.dtype == torch.bfloat16 and torch.equal(got, want)
    assert torch.equal(eng.readout, head[torch.arange(10, 265)].float())                              # lm_head stays bf16 (ignored by the quantizer)


def _linear_weight(lin, torch):
    for name in ("w", "weight", "W"):
        v = getattr(lin, name, None)
        if torch.is_tensor(v):
            return v
    raise AssertionError(f"no weight tensor on {type(lin).__name__}: {vars(lin).keys()}")


def test_fp8_without_dequant_flag_never_reaches_the_layers(tmp_path, monkeypatch):
    """A quantized checkpoint whose plan is bypassed must not be served with raw fp8 bytes as bf16 weights."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from engine import pplx_engine
    _write_class(tmp_path, torch, "causal", fp8=True)
    cfg = stock_qwen.engine_config(list(range(10, 265)))            # no plan: stock config, no dequant
    try:
        eng = pplx_engine.PplxEngine(tmp_path, device="cpu", linear_mode="bf16", causal=True, decision_cfg=cfg)
    except (AssertionError, KeyError, RuntimeError, ValueError):
        return
    # integrated tree: the round-2 natives' FP8W path (Cerno) takes the stored fp8 weights WITH their scales (W = q x s,
    # dequantised in fp32 for bf16 mode), so raw fp8 bytes still never reach the layers as bf16 weights
    assert eng.prequantized


# ---------------------------------------------------------------------------------------------- one request per engine step
def test_qwen38_defaults_to_one_decision_per_step():
    from engine import registry
    spec = registry.get("qwen3.8-27b")
    assert spec.production_opts["max_batch_items"] == 1
    assert qwen35.default_max_batch_items("qwen38") == 1
    for fam in ("pplx", "d3", "reax1", "mammoth"):                  # the other families keep packing
        assert qwen35.default_max_batch_items(fam) == 0


class _FakeEngine:
    temperature = 1.0

    def __init__(self):
        self.calls = []

    def forward(self, ids, lens, states=None):
        import torch
        self.calls.append(list(lens))
        return torch.zeros(len(lens), 255)

    def probs(self, logits, counts):
        return [[1.0 / n] * n for n in counts]


def _stub_backend(limit):
    pytest.importorskip("torch")
    be = object.__new__(qwen35.Qwen35Backend)
    be.family, be.name, be.engine, be._device, be.steps = "qwen38", "qwen3.8-27b", _FakeEngine(), "cpu", 0
    be.max_batch_items, be.max_batch_tokens, be.max_input_tokens = limit, 16384, 8192
    return be


def test_run_refuses_more_than_one_decision():
    be = _stub_backend(1)
    e = Encoded([1, 2, 3], 3, 2, None)
    assert be.run([e]) == [[0.5, 0.5]]
    with pytest.raises(ValueError, match="at most 1"):
        be.run([e, e])
    assert be.engine.calls == [[3]]
    be.max_batch_items = 0                                          # research arm (explicit max_batch_items=0): packing allowed
    assert len(be.run([e, e])) == 2


def test_warmup_respects_the_limit():
    be = _stub_backend(1)
    be.warmup(steps=30)
    assert be.engine.calls and all(len(c) == 1 for c in be.engine.calls)


class _RecBackend:
    max_batch_tokens = 16384
    name = kind = "rec"

    def __init__(self, cap):
        self.max_batch_items = cap
        self.sizes = []
        self.gate = threading.Event()

    def run(self, batch):
        self.gate.wait(5)
        self.sizes.append(len(batch))
        return [[1.0]] * len(batch)


class _Loop:
    def call_soon_threadsafe(self, fn, *a):
        fn(*a)


class _Fut:
    def __init__(self, q):
        self.q = q

    def done(self):
        return False

    def set_result(self, v):
        self.q.put(v)

    def set_exception(self, e):
        self.q.put(e)


@pytest.mark.parametrize("cap,expect_max", [(1, 1), (0, 6)])
def test_scheduler_steps_follow_the_backend_limit(cap, expect_max):
    be = _RecBackend(cap)
    sched = serve.Scheduler(be)
    done = queue.Queue()
    for _ in range(6):                                              # six requests queued before the first step: a burst
        sched.submit(Encoded([1] * 10, 10, 1, None), _Loop(), _Fut(done))
    sched.start()
    be.gate.set()
    for _ in range(6):
        done.get(timeout=5)
    assert sum(be.sizes) == 6 and max(be.sizes) == expect_max


@pytest.mark.parametrize("kind,fp8", [("headless", False), ("causal", True)])
def test_backend_accept_finetunes_end_to_end(tmp_path, monkeypatch, kind, fp8):
    """Qwen35Backend(family="qwen38", accept_finetunes=True) on a tiny d3-ultra-like (headless) / cerno-like (FP8 ForCausalLM)
    checkpoint with the real tokenizer: codes from the tokenizer, readout rows from the right tensor, one decision per step."""
    import os
    tok_dir = os.environ.get("QWEN38_TOKENIZER_DIR")
    if not tok_dir:
        pytest.skip("QWEN38_TOKENIZER_DIR not set")
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    pytest.importorskip("transformers")
    for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "vocab.json", "merges.txt"):
        (tmp_path / f).write_bytes((Path(tok_dir) / f).read_bytes())
    ts, head, prefix = _write_class(tmp_path, torch, kind, fp8=fp8, vocab=248320)
    if kind == "headless":
        (tmp_path / "decision_config.json").write_text(json.dumps({"token_ids": CODE_IDS, "attention_mode": "prefix_bidir"}))
    monkeypatch.setattr(stock_qwen, "check_text_config", lambda cfg, require_untied=True: {"layers": 4})
    with pytest.raises(ValueError):                                 # the strict (default) template still refuses the fine-tune
        qwen35.Qwen35Backend(tmp_path, family="qwen38", device="cpu", linear="bf16", compile="0", gva="0")
    be = qwen35.Qwen35Backend(tmp_path, family="qwen38", device="cpu", linear="bf16", compile="0", gva="0", accept_finetunes=True)
    want = head if kind == "headless" else head[torch.tensor(CODE_IDS)].float()
    assert be.max_batch_items == 1 and be.engine.causal and not be.prefix_bidir and be.engine.temperature == 1.0
    assert torch.equal(be.engine.readout, want) and be.checkpoint_plan["prefix"] == prefix
    assert "auto_map" in be.checkpoint_plan["ignored"]
