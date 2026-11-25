"""Stock Qwen/Qwen3.8-27B readout template (family `qwen38`, registry id `qwen3.8-27b`): CPU-level checks, no weights, no GPU.

Torch-free (run in CI):    registry entry, stock layout checks (config, tensor names/shapes, refusals), prompt goldens,
                           Qwen35Backend encode/options/answer with a stand-in tokenizer.
With torch + safetensors:  the PplxEngine readout construction (`decision_cfg`) on tiny fake checkpoints, and the unchanged
                           readout/attention resolution of the existing families (decision_config.json d3 / d3-turbo / pplx).
With QWEN38_TOKENIZER_DIR (the pinned tokenizer files of Qwen/Qwen3.8-27B@37561816e6, + `transformers`): the real 255 codes
and the prompt goldens token for token.

Fixtures (tests/fixtures): qwen38_config.json (pinned config.json), qwen38_tensors.json (tensor names/shapes from the safetensors
headers), qwen38_template.json (codes, token ids, rendered prompts; codes and ids are identical to vllm-sr/d3's decision_config.json).
"""
import inspect
import json
import math
import os
from pathlib import Path

import pytest

from engine import d3_contract, registry, stock_qwen
from engine.backends import qwen35
from tests.fake_tok import FakeTok

FIX = Path(__file__).parent / "fixtures"
CONFIG = json.loads((FIX / "qwen38_config.json").read_text())
TENSORS = json.loads((FIX / "qwen38_tensors.json").read_text())
TEMPLATE = json.loads((FIX / "qwen38_template.json").read_text())
REV = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"


# ---------------------------------------------------------------------------------------------- registry
def test_registry_entry():
    s = registry.get("qwen38")
    assert s.id == "qwen3.8-27b" and registry.get("qwen3.8").id == s.id and registry.get("qwen3.8-27b") is s
    assert (s.hf_repo, s.revision, s.licence) == ("Qwen/Qwen3.8-27B", REV, "Apache-2.0")
    assert s.status == "native" and s.backend_kind == "native-gpu" and s.model_kind == "decision" and not s.gated
    assert s.factory is not None and s.weights_gb == pytest.approx(55.6)
    assert "Reviewed s1m-supervisor 13 Nov 2026, bf16 default" in s.notes and "NOT parity-verified" in s.notes   # phase-B review
    assert "NOT reviewed" not in s.notes and s.production_opts["linear"] == "bf16"
    # every production option must be an argument of the backend constructor (serve.py passes them as **opts)
    params = inspect.signature(qwen35.Qwen35Backend.__init__).parameters
    assert set(s.production_opts) <= set(params), set(s.production_opts) - set(params)
    assert "qwen38" in qwen35.FAMILIES and qwen35._DEFAULT_NAMES["qwen38"] == "qwen3.8-27b"


def test_existing_families_unchanged():
    """Additive change: the families and names that existed before keep their order and defaults."""
    assert qwen35.FAMILIES[:4] == ("pplx", "d3", "reax1", "mammoth")
    assert {k: v for k, v in qwen35._DEFAULT_NAMES.items() if k in ("pplx", "d3", "reax1", "mammoth")} == {
        "pplx": "pplx-decider-v1.1-27b", "d3": "d3", "reax1": "reax-1", "mammoth": "mammoth-1"}
    assert qwen35._D3_CONTRACT[:2] == ("d3", "qwen38")  # round-2 natives (d3u) are appended after
    for i, fam in (("pplx-decider-v1.1-27b", "pplx"), ("d3", "d3"), ("d3-turbo", "d3"), ("mammoth-1", "mammoth"), ("reax-1", "reax1")):
        assert registry.get(i).status == "native"
    with pytest.raises(ValueError):
        qwen35.Qwen35Backend("/nowhere", family="gemma")


# ---------------------------------------------------------------------------------------------- stock layout checks
def test_pinned_config_passes():
    info = stock_qwen.check_text_config(CONFIG)
    assert info == {"layers": 64, "linear": 48, "full": 16, "hidden": 5120, "vocab": 248320}
    assert CONFIG["architectures"] == ["Qwen3_5ForConditionalGeneration"] and CONFIG["model_type"] == "qwen3_5"
    assert stock_qwen.expected_layer_types() == CONFIG["text_config"]["layer_types"]


@pytest.mark.parametrize("path,value", [
    (("text_config", "hidden_size"), 4096), (("text_config", "num_hidden_layers"), 62), (("text_config", "vocab_size"), 151936),
    (("text_config", "tie_word_embeddings"), True), (("tie_word_embeddings",), True), (("text_config", "attn_output_gate"), False),
    (("text_config", "linear_num_value_heads"), 32), (("text_config", "model_type"), "qwen3_5_moe_text"),
    (("text_config", "rope_parameters", "rope_theta"), 1000000), (("text_config", "layer_types"), ["full_attention"] * 64),
])
def test_other_text_stacks_refused(path, value):
    cfg = json.loads(json.dumps(CONFIG))
    node = cfg
    for k in path[:-1]:
        node = node[k]
    node[path[-1]] = value
    with pytest.raises(ValueError, match="not the stock Qwen3.8-27B text stack"):
        stock_qwen.check_text_config(cfg)


def test_tie_word_embeddings_must_be_explicit():
    cfg = json.loads(json.dumps(CONFIG))
    del cfg["tie_word_embeddings"], cfg["text_config"]["tie_word_embeddings"]
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        stock_qwen.check_text_config(cfg)


def _write_dir(d, index_keys=("lm_head.weight", "model.language_model.norm.weight"), extra=None):
    (d / "config.json").write_text(json.dumps(CONFIG))
    (d / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": {k: "m.safetensors" for k in index_keys}}))
    for name in extra or ():
        (d / name).write_text("{}")
    return d


def test_check_model_dir(tmp_path):
    assert stock_qwen.check_model_dir(_write_dir(tmp_path))["layers"] == 64
    for f in stock_qwen.TRAINED_READOUT_FILES:       # a decision-trained checkpoint belongs to d3 / pplx / reax1 / mammoth
        d = tmp_path / f.replace(".", "_")
        d.mkdir()
        with pytest.raises(ValueError, match=f.replace(".", r"\.")):
            stock_qwen.check_model_dir(_write_dir(d, extra=[f]))
    d = tmp_path / "tied"
    d.mkdir()
    with pytest.raises(ValueError, match="lm_head"):
        stock_qwen.check_model_dir(_write_dir(d, index_keys=("model.language_model.norm.weight",)))


def test_check_model_dir_refuses_other_checkpoint_kinds(tmp_path):
    """Checkpoints with their own readout config or custom modeling code (dm_config.json, MODEL_MANIFEST.json, auto_map, ...) are not stock."""
    d = tmp_path / "custom"
    d.mkdir()
    cfg = json.loads(json.dumps(CONFIG))
    cfg["auto_map"] = {"AutoModel": "modeling_custom.CustomForDecision"}
    (d / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="auto_map"):
        stock_qwen.check_model_dir(d)
    for f in ("dm_config.json", "MODEL_MANIFEST.json", "jevk5_config.json", "quyet_config.json"):
        d2 = tmp_path / f.replace(".", "_")
        d2.mkdir()
        with pytest.raises(ValueError, match=f.replace(".", r"\.")):
            stock_qwen.check_model_dir(_write_dir(d2, extra=[f]))


def test_engine_config():
    ids = TEMPLATE["token_ids"]
    c = stock_qwen.engine_config(ids)
    assert c == {"temperature": 1.0, "attention_mode": "causal", "pooling": "last", "readout": "slot_lm", "slot_ids": ids}
    assert stock_qwen.engine_config(ids, attention_mode="noncausal_full_attention")["attention_mode"] == "noncausal_full_attention"
    for bad in (ids[:254], ids + [1], ids[:-1] + [ids[0]], [-1] + ids[1:]):
        with pytest.raises(ValueError):
            stock_qwen.engine_config(bad)
    for mode in ("prefix_bidir", "bidirectional", ""):
        with pytest.raises(ValueError, match="attention_mode"):
            stock_qwen.engine_config(ids, attention_mode=mode)


def _shapes(cfg):
    """Tensor shapes of the stock text stack, from the config alone (the formulas the engine's weight code relies on)."""
    H, I, hd = cfg["hidden_size"], cfg["intermediate_size"], cfg["head_dim"]
    nh, nkv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    key = cfg["linear_num_key_heads"] * cfg["linear_key_head_dim"]
    val = cfg["linear_num_value_heads"] * cfg["linear_value_head_dim"]
    conv, lnv, lv = 2 * key + val, cfg["linear_num_value_heads"], cfg["linear_value_head_dim"]
    mlp = {"mlp.gate_proj.weight": [I, H], "mlp.up_proj.weight": [I, H], "mlp.down_proj.weight": [H, I],
           "input_layernorm.weight": [H], "post_attention_layernorm.weight": [H]}
    lin = {**mlp, "linear_attn.A_log": [lnv], "linear_attn.dt_bias": [lnv], "linear_attn.conv1d.weight": [conv, 1, cfg["linear_conv_kernel_dim"]],
           "linear_attn.in_proj_a.weight": [lnv, H], "linear_attn.in_proj_b.weight": [lnv, H], "linear_attn.in_proj_qkv.weight": [conv, H],
           "linear_attn.in_proj_z.weight": [val, H], "linear_attn.norm.weight": [lv], "linear_attn.out_proj.weight": [H, val]}
    full = {**mlp, "self_attn.q_proj.weight": [nh * hd * 2, H], "self_attn.k_proj.weight": [nkv * hd, H], "self_attn.v_proj.weight": [nkv * hd, H],
            "self_attn.o_proj.weight": [H, nh * hd], "self_attn.q_norm.weight": [hd], "self_attn.k_norm.weight": [hd]}
    return lin, full


def test_tensor_layout_follows_config():
    """The pinned checkpoint's tensors (safetensors headers) are what the config formulas give; with the 64 layers they are the
    850 text tensors of d3 / mammoth (checked against vllm-sr/d3's and baselabs/mammoth-1's headers on 13 Nov 2026)."""
    text = CONFIG["text_config"]
    lin, full = _shapes(text)
    assert TENSORS["layers"]["linear_attention"] == lin and TENSORS["layers"]["full_attention"] == full
    assert TENSORS["global"] == {"embed_tokens.weight": [text["vocab_size"], text["hidden_size"]], "norm.weight": [text["hidden_size"]]}
    assert TENSORS["lm_head.weight"] == [text["vocab_size"], text["hidden_size"]]       # untied head: the readout rows live here
    n = sum(len(full if t == "full_attention" else lin) for t in text["layer_types"]) + len(TENSORS["global"])
    assert n == TENSORS["n_text_tensors"] == 850
    assert TENSORS["prefix"] == "model.language_model."
    assert TENSORS["non_text_prefixes"] == ["model.visual", "mtp.fc", "mtp.layers", "mtp.norm", "mtp.pre_fc_norm_embedding", "mtp.pre_fc_norm_hidden"]


# ---------------------------------------------------------------------------------------------- prompt goldens
def _chat(system, user):
    """Qwen3.5 chat template for [system, user] + generation prompt, thinking off (chat_template.jinja, pinned revision)."""
    return f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def test_template_codes_are_the_d3_codes():
    codes, ids = TEMPLATE["codes"], TEMPLATE["token_ids"]
    assert len(codes) == len(ids) == 255 and len(set(codes)) == len(set(ids)) == 255
    assert codes[:26] == list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") and ids[:26] == list(range(32, 58))
    assert codes[26:28] == ["AA", "AB"] and set(codes) <= set(d3_contract.candidate_codes())
    assert ids[-3:] == [81770, 12185, 78382] and codes[-3:] == ["JR", "JS", "JT"]


def test_prompt_goldens_follow_the_d3_contract():
    """Each golden prompt is the d3 contract inside the Qwen chat template, byte for byte (no tokenizer needed)."""
    assert d3_contract.FORMAT_ID == stock_qwen.PROMPT_FORMAT_ID == "d3-code-readout-v1"
    for c in TEMPLATE["cases"]:
        q = d3_contract.normalize_question(c["question"])
        assert c["n_options"] == len(q.keys)
        assert c["text"] == _chat(d3_contract.SYSTEM_PROMPT, d3_contract.user_prompt(c["state"], q.rendered, TEMPLATE["codes"])), c["name"]
        assert c["text"].endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")     # the readout position follows the closed think block
    assert any("—" in c["text"] for c in TEMPLATE["cases"])                       # non-ASCII state is kept, not escaped


def _real_tokenizer():
    d = os.environ.get("QWEN38_TOKENIZER_DIR")
    if not d:
        pytest.skip("QWEN38_TOKENIZER_DIR not set (pinned Qwen3.8-27B tokenizer files)")
    transformers = pytest.importorskip("transformers")
    return transformers.AutoTokenizer.from_pretrained(d), Path(d)


def test_real_tokenizer_codes_and_goldens():
    import hashlib
    tok, d = _real_tokenizer()
    assert hashlib.sha256((d / "tokenizer.json").read_bytes()).hexdigest() == TEMPLATE["tokenizer_json_sha256"]
    codes, ids = d3_contract.answer_codes(tok)
    assert codes == TEMPLATE["codes"] and ids == TEMPLATE["token_ids"]
    for c in TEMPLATE["cases"]:
        q = d3_contract.normalize_question(c["question"])
        text = d3_contract.render(tok, c["state"], q.rendered, codes)
        enc = tok(text, add_special_tokens=False)["input_ids"]
        assert text == c["text"] and len(enc) == c["n_tokens"], c["name"]
        assert hashlib.sha256(json.dumps(enc).encode()).hexdigest() == c["ids_sha256"], c["name"]
        assert all(len(tok.encode(code, add_special_tokens=False)) == 1 for code in codes[: c["n_options"]])


# ---------------------------------------------------------------------------------------------- backend (stand-in tokenizer)
CH = {"type": "choice", "instructions": "i", "criteria": {"a": "x", "b": None}}


def bare(max_tokens=10000):
    be = object.__new__(qwen35.Qwen35Backend)
    be.family, be.name, be.max_input_tokens, be.max_batch_tokens = "qwen38", "qwen3.8-27b", max_tokens, 16384
    be._d3, be._tok, be._codes = d3_contract, FakeTok(), TEMPLATE["codes"]
    return be


def test_backend_encode_options_answer():
    be = bare()
    e = be.encode("state", CH)
    assert e.n_options == 2 and e.n_tokens == len(e.payload) and e.aux is None      # causal: no state block, no prefix_bidir routing
    assert be.options(CH) == ["a", "b"] and be.options({"type": "noul"}) == ["false", "true"]
    assert be.options({"type": "score", "criteria": ["lo", "mid", "hi"]}) == ["0", "1", "2"]
    a = be.answer(CH, [0.75, 0.25])
    assert a["choice"] == "a" and a["probabilities"] == {"a": 0.75, "b": 0.25} and 0 < a["confidence"] < 1
    assert be.answer({"type": "noul"}, [0.4, 0.6]) == {"type": "noul", "noul": 0.6}
    s = be.answer({"type": "score", "criteria": ["lo", "hi"]}, [0.25, 0.75])
    assert s["score"] == pytest.approx(0.75) and s["legend"] == {"0": "lo", "1": "hi"}
    assert not be.prefix_bidir and not be.shared and not be.shared_group     # class defaults: plain forward, no state-once


def test_backend_encode_limits_and_validation():
    with pytest.raises(ValueError, match="maximum context length"):
        bare(20).encode("state" * 20, CH)
    for bad in ({"type": "choice", "criteria": {}}, {"type": "rank"}, {"type": "choice", "criteria": {str(i): "d" for i in range(256)}}, "x"):
        with pytest.raises(ValueError):
            bare().encode("s", bad)
    big = {"type": "choice", "instructions": "i", "criteria": {f"o{i}": "d" for i in range(255)}}
    assert bare().encode("s", big).n_options == 255


def test_backend_rendering_is_the_golden_prompt():
    """The backend's encode() feeds exactly the d3 rendering of the template codes to the tokenizer."""
    be = bare()
    c = TEMPLATE["cases"][0]
    e = be.encode(c["state"], c["question"])
    assert e.payload == FakeTok().encode(d3_contract.render(FakeTok(), c["state"], d3_contract.normalize_question(c["question"]).rendered, TEMPLATE["codes"]))


def test_readout_probabilities_are_restricted_and_normalised():
    torch = pytest.importorskip("torch")
    from engine import pplx_engine
    eng = object.__new__(pplx_engine.PplxEngine)
    eng.temperature = 1.0
    logits = torch.randn(3, 255)
    p = eng.probs(logits, [2, 5, 255])
    assert [len(r) for r in p] == [2, 5, 255] and all(math.isclose(sum(r), 1.0, rel_tol=1e-5) for r in p)
    ref = torch.softmax(logits[0, :2], -1).tolist()                       # only the question's own codes take mass
    assert p[0] == pytest.approx(ref, rel=1e-5)


# ---------------------------------------------------------------------------------------------- engine readout construction
def _tiny_cfg(vocab=300):
    t = dict(CONFIG["text_config"])
    t.update(hidden_size=64, intermediate_size=96, num_hidden_layers=4, layer_types=["linear_attention"] * 3 + ["full_attention"],
             num_attention_heads=4, num_key_value_heads=2, head_dim=16, linear_key_head_dim=8, linear_value_head_dim=8,
             linear_num_key_heads=2, linear_num_value_heads=4, vocab_size=vocab)
    return t


def _write_tiny_checkpoint(d, torch, *, stock=True, vocab=300, prefix="model.language_model."):
    """A 4-layer stock-layout checkpoint (random weights, tiny dims) with the real tensor names; returns lm_head."""
    from safetensors.torch import save_file
    t = _tiny_cfg(vocab)
    g = torch.Generator().manual_seed(0)
    rnd = lambda *s: torch.randn(*s, generator=g).to(torch.bfloat16)  # noqa: E731
    lin, full = _shapes(t)
    ts = {prefix + "embed_tokens.weight": rnd(vocab, 64), prefix + "norm.weight": rnd(64)}
    for i, kind in enumerate(t["layer_types"]):
        for k, shape in (lin if kind == "linear_attention" else full).items():
            ts[f"{prefix}layers.{i}.{k}"] = rnd(*shape)
    head = rnd(vocab, 64)
    if stock:
        ts["lm_head.weight"] = head
        ts["mtp.fc.weight"] = rnd(4, 4)                         # present in the stock checkpoint, never read
    save_file(ts, str(d / "model.safetensors"))
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "model.safetensors" for k in ts}}))
    (d / "config.json").write_text(json.dumps({**CONFIG, "text_config": t}))
    return head


def test_engine_reads_lm_head_rows_and_consumes_the_stock_tensor_names(tmp_path):
    """PplxEngine(decision_cfg=...) on a tiny stock-layout checkpoint: the readout is lm_head[slot_ids] in fp32, attention is causal,
    and __init__ accepts exactly the stock tensor names (it asserts that nothing but mtp.* is left over)."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from engine import pplx_engine
    head = _write_tiny_checkpoint(tmp_path, torch)
    ids = list(range(10, 10 + 255))
    cfg = stock_qwen.engine_config(ids)
    eng = pplx_engine.PplxEngine(tmp_path, device="cpu", linear_mode="bf16", causal=True, decision_cfg=cfg)
    assert eng.causal is True and eng.prefix_bidir is False and eng.temperature == 1.0
    assert eng.readout.dtype == torch.float32 and tuple(eng.readout.shape) == (255, 64)
    assert torch.equal(eng.readout, head[torch.tensor(ids)].to(torch.float32))
    assert [L["type"] for L in eng.layers] == _tiny_cfg()["layer_types"]
    # the causal flag also follows the config alone (attention_mode "causal"); the same LM-head readout with noncausal layers
    eng2 = pplx_engine.PplxEngine(tmp_path, device="cpu", linear_mode="bf16", decision_cfg=cfg)
    assert eng2.causal is True
    eng3 = pplx_engine.PplxEngine(tmp_path, device="cpu", linear_mode="bf16", decision_cfg=stock_qwen.engine_config(ids, attention_mode="noncausal_full_attention"))
    assert eng3.causal is False and eng3.prefix_bidir is False and torch.equal(eng3.readout, eng.readout)


def test_qwen38_defaults_to_bf16_fp8_is_opt_in(monkeypatch):
    """The supervisor review (13 Nov 2026) made bf16 the default; FP8 only when asked for (linear=fp8), never silently."""
    seen = []
    monkeypatch.setattr(qwen35.Qwen35Backend, "__init__", lambda self, model_dir, **kw: seen.append(kw))
    spec = registry.get("qwen3.8-27b")
    spec.factory("/m")
    spec.factory("/m", linear="fp8")
    spec.factory("/m", **spec.production_opts)
    assert [k["linear"] for k in seen] == ["bf16", "fp8", "bf16"] and all(k["family"] == "qwen38" for k in seen)
    for other in ("pplx-decider-v1.1-27b", "d3", "mammoth-1"):       # the other Qwen3.5 families keep their defaults
        seen.clear()
        registry.get(other).factory("/m")
        assert "linear" not in seen[0]


def test_engine_default_paths_unchanged(tmp_path, monkeypatch):
    """No decision_cfg: decision_config.json decides, as before (d3 noncausal, d3-turbo prefix_bidir, pplx noncausal) - not causal."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from safetensors.torch import save_file
    from engine import pplx_engine
    monkeypatch.delenv("PPLX_READOUT_FP32", raising=False)   # Qwen35Backend(d3) sets it for the whole process; other tests may have run first
    for mode, bidir in (("noncausal_full_attention", False), ("prefix_bidir", True)):
        d = tmp_path / mode
        d.mkdir()
        _write_tiny_checkpoint(d, torch, stock=False, prefix="language_model.")
        ro = torch.randn(255, 64)
        save_file({"weight": ro}, str(d / "readout.safetensors"))
        (d / "decision_config.json").write_text(json.dumps({"temperature": 2.5, "attention_mode": mode, "pooling": "last", "readout_dtype": "float32"}))
        eng = pplx_engine.PplxEngine(d, device="cpu", linear_mode="bf16")
        assert eng.causal is False and eng.prefix_bidir is bidir and eng.temperature == 2.5
        assert eng.readout.dtype == torch.bfloat16 and torch.equal(eng.readout, ro.to(torch.bfloat16))     # no PPLX_READOUT_FP32
        monkeypatch.setenv("PPLX_READOUT_FP32", "1")                                                       # d3: fp32 readout from the file
        assert pplx_engine.PplxEngine(d, device="cpu", linear_mode="bf16").readout.dtype == torch.float32
        monkeypatch.delenv("PPLX_READOUT_FP32")
    d = tmp_path / "bad"
    d.mkdir()
    _write_tiny_checkpoint(d, torch, stock=False, prefix="language_model.")
    save_file({"weight": torch.randn(255, 64)}, str(d / "readout.safetensors"))
    (d / "decision_config.json").write_text(json.dumps({"temperature": 1.0, "attention_mode": "bidirectional", "pooling": "last"}))
    with pytest.raises(AssertionError):                       # unknown attention modes are still refused
        pplx_engine.PplxEngine(d, device="cpu", linear_mode="bf16")


def test_backend_constructor_on_a_tiny_checkpoint(tmp_path, monkeypatch):
    """The real Qwen35Backend(family="qwen38") constructor on CPU: real tokenizer and chat template, tiny random weights with the real
    vocabulary (the stock dimension check is bypassed: the tiny model is not the 27B). No forward pass (the DeltaNet kernels need a GPU)."""
    tok_dir = os.environ.get("QWEN38_TOKENIZER_DIR")
    if not tok_dir:
        pytest.skip("QWEN38_TOKENIZER_DIR not set")
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    pytest.importorskip("transformers")
    for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "vocab.json", "merges.txt"):
        (tmp_path / f).write_bytes((Path(tok_dir) / f).read_bytes())
    head = _write_tiny_checkpoint(tmp_path, torch, vocab=248320)
    monkeypatch.setattr(stock_qwen, "check_model_dir", lambda d: {})
    be = qwen35.Qwen35Backend(tmp_path, family="qwen38", device="cpu", linear="bf16", compile="0", gva="0")
    assert be.name == "qwen3.8-27b" and be.max_input_tokens == 8192 and be.family == "qwen38"
    assert be.engine.causal is True and not be.prefix_bidir and be.engine.temperature == 1.0
    assert be._codes == TEMPLATE["codes"] and torch.equal(be.engine.readout, head[torch.tensor(TEMPLATE["token_ids"])].float())
    for c in TEMPLATE["cases"]:                                           # the backend's token ids are the golden prompts' token ids
        e = be.encode(c["state"], c["question"])
        assert e.n_tokens == c["n_tokens"] and e.n_options == c["n_options"] and e.aux is None, c["name"]
    assert be.answer(CH, [0.75, 0.25])["choice"] == "a" and be.options({"type": "noul"}) == ["false", "true"]
    with pytest.raises(ValueError, match="maximum context length"):
        qwen35.Qwen35Backend(tmp_path, family="qwen38", device="cpu", linear="bf16", compile="0", gva="0", max_input_tokens=50).encode("s", CH)


def test_backend_constructor_refuses_a_trained_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    (tmp_path / "config.json").write_text(json.dumps(CONFIG))
    (tmp_path / "decision_config.json").write_text("{}")
    with pytest.raises(ValueError, match="decision-trained checkpoint"):
        qwen35.Qwen35Backend(tmp_path, family="qwen38", device="cpu", linear="bf16", compile="0", gva="0")
