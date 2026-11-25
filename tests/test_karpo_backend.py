"""karpo family backend (engine/backends/karpo_gemma.py) on a tiny synthetic Gemma-4 checkpoint, CPU, float32.

Needs torch + transformers (Gemma-4) + accelerate; skipped otherwise (the stdlib CI runs tests/test_karpo_template.py only).
The reference is bench/karpo_reference.py (loads through Gemma4Model.from_pretrained like the author, builds its masks block by
block): engine == reference is the CPU form of the GPU parity gate.
"""
import asyncio
import json
import math
import shutil

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers.models.gemma4.modeling_gemma4")
pytest.importorskip("accelerate")

from bench.karpo_reference import Reference  # noqa: E402
from engine import karpo_contract as K  # noqa: E402
from engine.backends.karpo_gemma import KarpoGemmaBackend  # noqa: E402
from tests import karpo_golden as G  # noqa: E402
from tests import karpo_tiny as T  # noqa: E402

Q3 = {"type": "choice", "instructions": "Pick one.", "criteria": {"x": "first", "y": None, "z": {"a": 1}}}
STATE = {"a": 1, "b": "some text that is longer than the sliding window of six tokens"}


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    return T.make_checkpoint(tmp_path_factory.mktemp("karpo") / "tiny")


@pytest.fixture(scope="module")
def be(ckpt):
    return KarpoGemmaBackend(ckpt, device="cpu", dtype="fp32", tokenizer=T.GemmaLikeTok(), max_batch_tokens=100000)


@pytest.fixture(scope="module")
def ref(ckpt):
    return Reference(ckpt, "float32", "sdpa", "cpu", tokenizer=T.GemmaLikeTok())


def probs_of(be, state, q):
    return be.run([be.encode(state, q)])[0]


def test_weights_loaded_from_the_checkpoint(be, ckpt):
    from safetensors.torch import load_file
    sd = load_file(str(ckpt / "model.safetensors"))
    m = be.model
    assert torch.equal(m.embed_tokens.weight, sd["language_model.embed_tokens.weight"])
    assert torch.equal(m.layers[2].self_attn.k_proj.weight, sd["language_model.layers.2.self_attn.k_proj.weight"])
    assert m.layers[2].self_attn.v_proj is None and m.layers[0].self_attn.v_proj is not None        # k_eq_v on global layers
    assert m.layers[2].self_attn.head_dim == 16 and m.layers[0].self_attn.head_dim == 8              # per_layer_config "02"/"05"
    assert all(float(layer.layer_scalar) == pytest.approx(0.8) for layer in m.layers)
    assert torch.equal(m.norm.weight, sd["language_model.norm.weight"])
    assert be.readout.dtype == torch.float32 and be.cap == 30.0 and be.window == T.WINDOW


@pytest.mark.parametrize("name", ["single_choice", "single_noul_defaults", "single_score", "escaping"])
def test_engine_equals_reference_single(be, ref, name):
    req = G.REQUESTS[name]
    (qid, q), = req["questions"].items()
    got = probs_of(be, req["state"], q)
    want, _ = ref.decide(req["state"], {qid: q})
    wp = want[qid][0]
    wp = [1 - wp["noul"], wp["noul"]] if q["type"] == "noul" else list(wp["probabilities"].values())
    assert got == pytest.approx(wp, abs=2e-6)
    assert be.answer(q, got)["type"] == q["type"]


def test_engine_equals_reference_multi(be, ref):
    req = G.REQUESTS["multi_three"]
    got = be.decide_request(req["state"], req["questions"])
    want, _ = ref.decide(req["state"], req["questions"])
    for k in req["questions"]:
        a, b = got[k], want[k][0]
        if "probabilities" in a:
            assert list(a["probabilities"].values()) == pytest.approx(list(b["probabilities"].values()), abs=2e-6)
        else:
            assert a["noul"] == pytest.approx(b["noul"], abs=2e-6)


def test_engine_masks_equal_the_rule(be):
    seqs = [be.layout.plan(G.REQUESTS[n])[0] for n in ("multi_three", "single_noul_defaults")]
    L = max(s.length for s in seqs)
    masks, pos = be.masks(seqs, L)
    for b, s in enumerate(seqs):
        for lt in (K.SLIDING, K.GLOBAL):
            m = masks[lt][b, 0] == 0
            rule = torch.tensor(K.mask_rows(s, lt, be.window))
            assert torch.equal(m[:s.length, :s.length], rule)
            assert not m[:s.length, s.length:].any()                      # nothing attends to padding
        assert pos[b, :s.length].tolist() == s.positions


def test_bidirectional_global_layers_matter(be):
    """The same ids read with HF's default (causal) masks give a different answer: the template is not a causal LM readout."""
    (s,) = be.layout.plan({"state": STATE, "questions": {"q": Q3}})
    ids = torch.tensor([s.input_ids])
    with torch.inference_mode():
        h_causal = be.model(input_ids=ids, use_cache=False).last_hidden_state[0, -1]
        masks, pos = be.masks([s], s.length)
        h_native = be.model(input_ids=ids, position_ids=pos, attention_mask=masks, use_cache=False).last_hidden_state[0, -1]
    assert (h_causal - h_native).abs().max() > 1e-3
    # only the global layers differ: with the global mask made causal, the hidden state equals the causal one
    causal_global = dict(masks)
    causal_global[K.GLOBAL] = masks[K.SLIDING].new_full(masks[K.SLIDING].shape, torch.finfo(torch.float32).min).triu(1)
    with torch.inference_mode():
        h = be.model(input_ids=ids, position_ids=pos, attention_mask=causal_global, use_cache=False).last_hidden_state[0, -1]
    assert (h - h_causal).abs().max() < 1e-5


def test_sliding_window_is_applied(ckpt, tmp_path):
    wide = tmp_path / "wide"
    shutil.copytree(ckpt, wide)
    cfg = json.loads((wide / "config.json").read_text())
    cfg["text_config"]["sliding_window"] = 4096
    (wide / "config.json").write_text(json.dumps(cfg))
    a = KarpoGemmaBackend(ckpt, device="cpu", dtype="fp32", tokenizer=T.GemmaLikeTok())
    b = KarpoGemmaBackend(wide, device="cpu", dtype="fp32", tokenizer=T.GemmaLikeTok())
    pa, pb = probs_of(a, STATE, Q3), probs_of(b, STATE, Q3)
    assert max(abs(x - y) for x, y in zip(pa, pb)) > 1e-4


def test_branches_do_not_see_each_other(be):
    req = G.REQUESTS["multi_three"]
    qs = dict(req["questions"])
    base = be.decide_request(req["state"], qs)
    changed = dict(qs, b={**qs["b"], "criteria": {"pay": "Pay later", "back": "Go back home", "wait": "Hold on"}})   # branch b only
    other = be.decide_request(req["state"], changed)
    assert other["a"]["noul"] == pytest.approx(base["a"]["noul"], abs=1e-6)
    assert list(other["c"]["probabilities"].values()) == pytest.approx(list(base["c"]["probabilities"].values()), abs=1e-6)
    assert other["b"]["probabilities"] != base["b"]["probabilities"]
    moved = be.decide_request({"page": "cart"}, qs)                                  # the shared block reaches every branch
    assert abs(moved["a"]["noul"] - base["a"]["noul"]) > 1e-6


def test_multi_question_layout_differs_from_one_question_requests(be):
    req = G.REQUESTS["multi_three"]
    joint = be.decide_request(req["state"], req["questions"])
    alone = be.answer(req["questions"]["a"], probs_of(be, req["state"], req["questions"]["a"]))
    assert abs(joint["a"]["noul"] - alone["noul"]) > 1e-6


def test_batching_and_padding_do_not_change_answers(be):
    items = [(G.REQUESTS[n]["state"], next(iter(G.REQUESTS[n]["questions"].values())))
             for n in ("single_choice", "single_noul_defaults", "single_score", "escaping", "single_noul_criteria")]
    encs = [be.encode(s, q) for s, q in items]
    one = [be.run([e])[0] for e in encs]
    together = be.run(encs)                                    # one padded batch
    for a, b in zip(one, together):
        assert a == pytest.approx(b, abs=1e-5)                   # float32 kernel noise across shapes (measured 1.1e-6)
    small = KarpoGemmaBackend.__new__(KarpoGemmaBackend)       # grouping by the token budget
    small.max_batch_tokens, small.max_batch_items = 2 * max(e.n_tokens for e in encs), 8
    assert all(len(g) <= 2 for g in small.groups([e.payload for e in encs]))
    small.max_batch_tokens = 10 ** 9
    small.max_batch_items = 3
    assert [len(g) for g in small.groups([e.payload for e in encs])] == [3, 2]


def test_readout_file_is_used_in_float32_with_the_soft_cap(ckpt, tmp_path):
    other = tmp_path / "perturbed"
    T.make_checkpoint(other, readout_from_embeddings=False)
    a = KarpoGemmaBackend(ckpt, device="cpu", dtype="fp32", tokenizer=T.GemmaLikeTok())
    b = KarpoGemmaBackend(other, device="cpu", dtype="fp32", tokenizer=T.GemmaLikeTok())
    assert max(abs(x - y) for x, y in zip(probs_of(a, STATE, Q3), probs_of(b, STATE, Q3))) > 1e-4
    r = Reference(other, "float32", "sdpa", "cpu", tokenizer=T.GemmaLikeTok())
    want = r.decide(STATE, {"q": Q3})[0]["q"][0]
    assert probs_of(b, STATE, Q3) == pytest.approx(list(want["probabilities"].values()), abs=2e-6)
    h = torch.full((1, a.readout.shape[1]), 50.0)
    x = a.read(h)
    assert x.dtype == torch.float32 and x.abs().max() <= 30.0
    raw = (h @ a.readout.t()).float()
    assert torch.allclose(x, 30.0 * torch.tanh(raw / 30.0))


def test_temperature_from_decision_config(ckpt, tmp_path):
    hot = tmp_path / "hot"
    shutil.copytree(ckpt, hot)
    dc = json.loads((hot / "decision_config.json").read_text())
    dc["temperatures"] = {"choice": 2.0, "noul": 1.0, "score": 1.0}
    (hot / "decision_config.json").write_text(json.dumps(dc))
    a = KarpoGemmaBackend(ckpt, device="cpu", dtype="fp32", tokenizer=T.GemmaLikeTok())
    b = KarpoGemmaBackend(hot, device="cpu", dtype="fp32", tokenizer=T.GemmaLikeTok())
    (rows,) = a.logits([a.encode(STATE, Q3).payload])
    z = rows[0] / 2.0
    want = [math.exp(v) / sum(math.exp(u) for u in z.tolist()) for v in z.tolist()]
    assert probs_of(b, STATE, Q3) == pytest.approx(want, abs=1e-6)


def test_refusals(ckpt, tmp_path, be):
    bad = tmp_path / "remote"
    shutil.copytree(ckpt, bad)
    cfg = json.loads((bad / "config.json").read_text())
    cfg["auto_map"] = {"AutoModel": "x.Y"}
    (bad / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="auto_map"):
        KarpoGemmaBackend(bad, device="cpu", dtype="fp32", tokenizer=T.GemmaLikeTok())
    joint = tmp_path / "joint"
    shutil.copytree(ckpt, joint)
    (joint / "decision_config.json").write_text(json.dumps(T.decision_config(template="karpo-joint-v1")))
    with pytest.raises(ValueError, match="template"):
        KarpoGemmaBackend(joint, device="cpu", dtype="fp32", tokenizer=T.GemmaLikeTok())
    with pytest.raises(K.ImagesNotSupported):
        be.encode({"viewport_screenshot": "data:image/png;base64,AA=="}, Q3)
    short = KarpoGemmaBackend.__new__(KarpoGemmaBackend)
    short.layout, short.max_input_tokens = be.layout, 50
    with pytest.raises(K.LengthError):
        short.encode(STATE, Q3)


def test_serve_uses_the_request_layout_for_several_questions(be):
    from engine.serve import App, Scheduler
    sched = Scheduler(be)
    sched.start()
    app = App(be, sched, "t", be.name)
    req = G.REQUESTS["multi_three"]

    async def go(questions):
        return await app.decide(req["state"], questions, "/v1/systemone")

    answers, n = asyncio.run(go(req["questions"]))
    want = be.decide_request(req["state"], req["questions"])
    assert answers["a"]["noul"] == pytest.approx(want["a"]["noul"], abs=1e-9)
    assert n == be.encode_block(req["state"], req["questions"]).n_tokens
    plan = be.encode_request(req["state"], req["questions"])            # the unified hook: one block item for the request
    assert len(plan.items) == 1 and plan.items[0].payload == be.encode_block(req["state"], req["questions"]).payload
    plan1 = be.encode_request(req["state"], {"a": req["questions"]["a"]})  # one question: exactly the per-question item
    assert len(plan1.items) == 1 and plan1.items[0].payload == be.encode(req["state"], req["questions"]["a"]).payload
    one, _ = asyncio.run(go({"a": req["questions"]["a"]}))           # one question: the per-question path (one block)
    assert one["a"]["noul"] == pytest.approx(be.answer(req["questions"]["a"], probs_of(be, req["state"], req["questions"]["a"]))["noul"])
    s1, _ = asyncio.run(app.decide(req["state"], {"a": req["questions"]["a"]}, "/internal/v1/decide"))
    assert set(s1["a"]["probabilities"]) == {"false", "true"}


# ------------------------------------------------------------------------- head files (RULES v2.5 4.2): scored dir, else source
def _copy_without_head(src, dst, keep=()):
    shutil.copytree(src, dst)
    for n in ("readout.safetensors", "decision_config.json"):
        if n not in keep:
            (dst / n).unlink()
    return dst


def _mk(d, **kw):
    return KarpoGemmaBackend(d, device="cpu", dtype="fp32", tokenizer=T.GemmaLikeTok(), max_batch_tokens=100000, **kw)


def test_head_files_from_the_scored_model_dir(be, ckpt):
    assert {n: h["origin"] for n, h in be.head_files.items()} == {"decision_config.json": "model", "readout.safetensors": "model"}


def test_head_files_fall_back_to_the_pinned_source_model(be, ckpt, tmp_path, monkeypatch):
    from engine import head_files as HF
    scored = _copy_without_head(ckpt, tmp_path / "ft")
    pins = {n: HF.sha256_file(ckpt / n) for n in ("readout.safetensors", "decision_config.json")}
    fb = _mk(scored, head_dir=ckpt, source_sha256=pins)
    assert {n: h["origin"] for n, h in fb.head_files.items()} == {"decision_config.json": "source", "readout.safetensors": "source"}
    assert probs_of(fb, STATE, Q3) == probs_of(be, STATE, Q3)
    monkeypatch.setenv("REAX_HEAD_DIR", str(ckpt))                         # the environment variable works the same way
    assert _mk(scored, source_sha256=pins).head_files["readout.safetensors"]["origin"] == "source"
    monkeypatch.delenv("REAX_HEAD_DIR")
    with pytest.raises(HF.IncompatibleSetup, match=r"^incompatible setup: .*karpo-decision-31B@b8e6fd74.*REAX_HEAD_DIR"):
        _mk(scored)                                                        # no file, no source dir: refused, never guessed
    with pytest.raises(HF.IncompatibleSetup, match="is not MachinePulseAI/karpo-decision-31B@b8e6fd74"):
        _mk(scored, head_dir=ckpt)                                         # the tiny files are not the pinned source files
    own_cfg = _copy_without_head(ckpt, tmp_path / "ft2", keep=("decision_config.json",))
    m = _mk(own_cfg, head_dir=ckpt, source_sha256=pins)                    # per file: own config, source readout
    assert m.head_files["decision_config.json"]["origin"] == "model" and m.head_files["readout.safetensors"]["origin"] == "source"


def test_head_files_wrong_shape_dtype_or_template_refused(ckpt, tmp_path):
    from safetensors.torch import load_file, save_file
    from engine import head_files as HF
    w = load_file(str(ckpt / "readout.safetensors"))["weight"]
    for name, tensors in (("shape", {"weight": w[:, :-1].contiguous()}), ("rows", {"weight": w[:-1].contiguous()}),
                          ("dtype", {"weight": w.to(torch.bfloat16)}), ("extra", {"weight": w, "bias": w[:, 0].contiguous()})):
        d = _copy_without_head(ckpt, tmp_path / name, keep=("decision_config.json",))
        save_file(tensors, str(d / "readout.safetensors"))
        with pytest.raises(HF.IncompatibleSetup, match="^incompatible setup: "):
            _mk(d)
    d = _copy_without_head(ckpt, tmp_path / "tmpl", keep=("readout.safetensors",))
    (d / "decision_config.json").write_text(json.dumps(T.decision_config(template="other-v1")))
    with pytest.raises(HF.IncompatibleSetup, match="^incompatible setup: .*template"):
        _mk(d)


def test_source_pins_equal_the_weight_manifest():
    from pathlib import Path
    from engine import head_files as HF
    from engine.backends import karpo_gemma as KG
    man = Path(__file__).resolve().parent.parent / "manifests" / "karpo-decision-31b-b8e6fd74.sha256"
    assert HF.pinned_sha256(man, list(KG.SOURCE_SHA256)) == KG.SOURCE_SHA256
    assert KG.SOURCE_SPEC.startswith("MachinePulseAI/karpo-decision-31B@b8e6fd74")
