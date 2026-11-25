"""KnowLine-31B front ends (knowline31-gen1, knowline31-gen1.5, knowline31-gen2, copernicus31). CPU only.

The goldens tests/fixtures/knowline31_golden_{faketok,realtok}.json were written by tests/knowline_golden.py with the REFERENCE
(bench/knowline_reference.py: the release knowline_server.py / knowline_layout.py functions, transcribed verbatim); the engine
(engine/backends/knowline.py + vllm_readout) must reproduce them. Real-tokenizer tests need the KnowLine-31B tokenizer files
(tokenizer.json sha256 cc8d3a0c..., chat_template.jinja 94899c0f..., identical in all four repos): point
KNOWLINE_TOKENIZER_DIR at them, otherwise those tests skip. The tiny-checkpoint test also needs torch and transformers.
"""
import asyncio
import hashlib
import json
import math
import os
import random
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from bench import knowline_reference as R
from engine import registry
from engine.backends import knowline as KL
from engine.backends import vllm_readout as V
from tests import knowline_golden as G
from tests.fake_label_tok import FakeLabelTok

FIX = Path(__file__).parent / "fixtures"
TOKDIR = os.environ.get("KNOWLINE_TOKENIZER_DIR")
needs_tok = pytest.mark.skipif(not TOKDIR, reason="set KNOWLINE_TOKENIZER_DIR to a directory with the KnowLine-31B tokenizer files")
FAMILIES = ("knowline31-gen1", "knowline31-gen1.5", "knowline31-gen2", "copernicus31")
SCORE_T = {"knowline31-gen1": 0.6944, "knowline31-gen1.5": 0.6944, "knowline31-gen2": 0.7874, "copernicus31": 1.0}


def enc(family, tok=None, **ov):
    return V.ReadoutEncoder(tok or FakeLabelTok(), V.load_family_config(family, None, **ov))


def sha(x):
    return hashlib.sha256(json.dumps(x).encode()).hexdigest()


# ---------------------------------------------------------------------------------- the setups, spelled out
def test_frontend_switches_match_the_releases():
    """serve_knowline.sh / temperatures.json of each release (and the Copernicus README: no temperatures file, no header)."""
    fe = KL.FRONTENDS
    assert set(fe) == set(FAMILIES) == set(R.FRONTENDS) == set(V.KNOWLINE_FAMILIES)
    for name, f in fe.items():
        r = R.FRONTENDS[name]
        assert (f.read_twice, f.twice_max_tokens, f.header_when_long, f.temperatures) == \
               (r["read_twice"], r["twice_max_tokens"], r["header_when_long"], r["temperatures"])
        assert f.read_twice and f.twice_max_tokens == 3000 and f.default_temperature == 1.0
        assert f.temperature("score") == SCORE_T[name] and f.temperature("noul") == f.temperature("choice") == 1.0
    assert fe["knowline31-gen1.5"].header_when_long == 32768
    assert all(fe[n].header_when_long == 0 for n in FAMILIES if n != "knowline31-gen1.5")
    assert fe["knowline31-gen1"].source.endswith("@7d21f7832d0db289f533cd0c22b2cc604cd925d5")
    assert fe["copernicus31"].source == "Poindexter-Labs/Copernicus-31B@ae28efb0ae759c3494a1078c0a56eda10a9adb38"


def test_constants_equal_the_reference():
    for k in ("INSTRUCTION", "DEFAULT_QUESTION", "ANSWER", "HEADER_HEAD", "HEADER_ITEM", "READ_AGAIN", "TWICE_MAX_TOKENS",
              "MAX_LABELS", "MAX_QUESTIONS"):
        assert getattr(KL, k) == getattr(R, k), k


def test_family_config_and_presets():
    for f in FAMILIES:
        cfg = V.load_family_config(f)
        assert cfg.max_options == 255 and cfg.max_prompt_tokens == 131072 and cfg.no_truncation
        assert cfg.temperatures == KL.FRONTENDS[f].temperatures and cfg.reread_below == 0.0
        p = V.preset_for(f)
        argv = V.vllm_argv(p, "/m")
        assert p.name == "bf16" and V.DEFAULT_PRESET[f] == "bf16" and set(V.PRESETS[f]) == {"bf16"}
        assert argv[argv.index("--max-model-len") + 1] == "131080" and argv[argv.index("--dtype") + 1] == "bfloat16"
        assert argv[argv.index("--logprobs-mode") + 1] == "processed_logprobs" and argv[argv.index("--max-logprobs") + 1] == "256"
        assert "--quantization" not in argv and "--enable-prefix-caching" in argv and p.env == {"TORCHINDUCTOR_DETERMINISTIC": "1"}
        assert '{"image":0,"audio":0,"video":0}' in argv
    assert int(V._K_MAX_MODEL_LEN) == V.KNOWLINE_MAX_PROMPT_TOKENS + 8


def test_cli_prints_the_knowline_command(capsys):
    V.main(["knowline31-gen2", "/model", "--port", "9"])
    out = capsys.readouterr().out
    assert "vllm serve /model" in out and "--max-model-len 131080" in out and "--port 9" in out and "VLLM_BATCH_INVARIANT" not in out


def test_registry_entries():
    want = {"knowline-31b-gen1": ("knowline31-gen1", "PelaAI/KnowLine-31B-Gen1", "7d21f7832d0db289f533cd0c22b2cc604cd925d5"),
            "knowline-31b-gen1.5": ("knowline31-gen1.5", "PelaAI/KnowLine-31B-Gen1.5", "35e7d7a9073c83151a35b1ff93c4ba1b474e78e2"),
            "knowline-31b-gen2": ("knowline31-gen2", "PelaAI/KnowLine-31B-Gen2", "fd99a9ed2255d8a67dd47a44cc429e638f611593"),
            "copernicus-31b": ("copernicus31", "Poindexter-Labs/Copernicus-31B", "ae28efb0ae759c3494a1078c0a56eda10a9adb38")}
    for mid, (alias, repo, rev) in want.items():
        s = registry.get(alias)
        assert s.id == mid and s.hf_repo == repo and s.revision == rev and s.status == "vllm-backed" and s.backend_kind == "vllm"
        assert s.licence == "Apache-2.0" and s.factory is not None and not s.production_opts and not s.gated
        assert alias in s.readout
    assert "20.8333" in registry.get("knowline-31b-gen1").arch and "23.6220" in registry.get("knowline-31b-gen2").arch
    assert "ATTRIBUTION.md" in registry.get("copernicus-31b").licence_notice


# ---------------------------------------------------------------------------------- labels
def test_labels_fake_tokenizer():
    e = enc("knowline31-gen1")
    assert len(e.codes) == 255 and e.codes[:3] == ["A", "B", "C"] and e.codes[-1] == "IU"
    assert e.codes == R.probe_labels(FakeLabelTok())[0] and e.letter_ids == R.probe_labels(FakeLabelTok())[1]
    assert FakeLabelTok().decode([e.letter_ids[0]]) == " A"       # the label token carries the space after "Answer:"


# ---------------------------------------------------------------------------------- literal prompts (hand-written from the spec)
def test_literal_prompts_fake_tokenizer():
    e = enc("knowline31-gen1")
    st = "Customer: broken."
    one = KL.INSTRUCTION + "\n\nQuestion: Refund?\nOptions:\nA. Yes: yes\nB. No: no"
    got = e.encode_request(st, {"r": {"type": "noul", "instructions": "Refund?"}})["r"]
    text = FakeLabelTok().decode(got.payload.ids)
    assert text == ("<bos><user>" + st + "</><user>" + one + "</><user>Read the same input again before answering:\n" + st
                    + "</><user>" + one + "</><model>Answer:")
    assert got.payload.letter_ids == e.letter_ids[:2] and got.payload.temperature == 1.0 and got.n_tokens == len(got.payload.ids)
    # a long request is read once; Gen1.5 puts the question header before the state
    long_state = "x" * 3100
    sc = {"type": "score", "instructions": None, "criteria": ["low", {"a": 1}]}
    block = KL.INSTRUCTION + "\n\nQuestion: " + KL.DEFAULT_QUESTION + "\nOptions:\nA. 0: low\nB. 1: a: 1"
    t1 = FakeLabelTok().decode(enc("knowline31-gen1").encode_request(long_state, {"s": sc})["s"].payload.ids)
    assert t1 == "<bos><user>" + long_state + "</><user>" + block + "</><model>Answer:"
    it = enc("knowline31-gen1.5").encode_request(long_state, {"s": sc})["s"]
    t15 = FakeLabelTok().decode(it.payload.ids)
    hdr = "Questions that will be asked about the conversation or state below:\n- " + KL.DEFAULT_QUESTION + "\n\n"
    assert t15 == "<bos><user>" + hdr + long_state + "</><user>" + block + "</><model>Answer:"
    assert it.payload.temperature == 0.6944
    assert enc("knowline31-gen2").encode_request(long_state, {"s": sc})["s"].payload.temperature == 0.7874
    assert enc("copernicus31").encode_request(long_state, {"s": sc})["s"].payload.temperature == 1.0


@needs_tok
def test_literal_prompt_real_tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKDIR)
    e = enc("knowline31-gen1", tok)
    assert e.letter_ids[:4] == [562, 603, 565, 622] and len(e.codes) == 255 and e.codes[-1] == "JB"
    st = "Customer: my order arrived broken, I want my money back."
    blk = KL.INSTRUCTION + "\n\nQuestion: Should the agent offer a refund?\nOptions:\nA. Yes: yes\nB. No: no"
    want = ("<bos><|turn>user\n" + st + "<turn|>\n<|turn>user\n" + blk + "<turn|>\n<|turn>user\nRead the same input again before answering:\n"
            + st + "<turn|>\n<|turn>user\n" + blk + "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>Answer:")
    got = e.encode_request(st, {"refund": G.NOUL})["refund"]
    assert got.payload.ids == tok.encode(want, add_special_tokens=False)
    assert tok.decode(got.payload.ids) == want


# ---------------------------------------------------------------------------------- goldens written by the reference
def _check_golden(tok, doc):
    labels = doc["labels"]
    for fam in FAMILIES:
        e = enc(fam, tok)
        assert e.codes == labels and e.letter_ids == doc["label_ids"]
        for name, state, qs in G.requests(1 if doc["meta"]["kind"] == "realtok" else 0.42):
            want = doc["frontends"][fam][name]
            r = KL.render_request(tok, state, qs, KL.FRONTENDS[fam], labels)
            assert (r.twice, r.header, r.once_tokens) == (want["flags"]["twice"], want["flags"]["header"], want["flags"]["once_tokens"]), (fam, name)
            got = e.encode_request(state, qs)
            assert list(got) == list(qs)
            for qid, w in want["questions"].items():
                text, keys = r.prompts[qid]
                assert hashlib.sha256(text.encode()).hexdigest() == w["text_sha256"], (fam, name, qid)
                if w["text"] is not None:
                    assert text == w["text"]
                assert keys == w["keys"] and sha(got[qid].payload.ids) == w["ids_sha256"] and got[qid].n_tokens == w["n_tokens"]
                assert got[qid].payload.temperature == w["temperature"] and got[qid].payload.letter_ids == doc["label_ids"][:len(keys)]


def test_golden_fake_tokenizer():
    _check_golden(FakeLabelTok(), json.loads((FIX / "knowline31_golden_faketok.json").read_text()))


@needs_tok
def test_golden_real_tokenizer():
    from transformers import AutoTokenizer
    doc = json.loads((FIX / "knowline31_golden_realtok.json").read_text())
    assert hashlib.sha256((Path(TOKDIR) / "tokenizer.json").read_bytes()).hexdigest() == doc["meta"]["tokenizer_json_sha256"]
    assert hashlib.sha256((Path(TOKDIR) / "chat_template.jinja").read_bytes()).hexdigest() == doc["meta"]["chat_template_sha256"]
    _check_golden(AutoTokenizer.from_pretrained(TOKDIR), doc)


def test_golden_covers_every_regime():
    """The fixtures exercise read twice, read once, the multi-question cut, Gen1.5's header and its limit."""
    for kind in ("faketok", "realtok"):
        d = json.loads((FIX / f"knowline31_golden_{kind}.json").read_text())["frontends"]
        g1, g15 = d["knowline31-gen1"], d["knowline31-gen1.5"]
        assert g1["near_cut"]["flags"]["twice"] and 2700 < g1["near_cut"]["flags"]["once_tokens"] <= 3000
        assert not g1["over_cut"]["flags"]["twice"] and not g1["over_cut"]["flags"]["header"] and g15["over_cut"]["flags"]["header"]
        assert not g1["over_cut_many_q"]["flags"]["twice"] and g15["over_cut_many_q"]["flags"]["header"]
        assert not g15["too_long_for_header"]["flags"]["header"] and not g15["too_long_for_header"]["flags"]["twice"]
        assert g1["near_cut"] == g15["near_cut"] and g1["str_noul"] == g15["str_noul"]   # Gen1.5 = Gen1 where read twice covers


def test_multi_question_cut_is_per_request():
    """The cut counts the whole request: each question alone would be read twice, together they are read once."""
    tok = FakeLabelTok()
    name, state, qs = [r for r in G.requests(0.42) if r[0] == "over_cut_many_q"][0]
    e = enc("knowline31-gen1")
    labels = e.codes
    assert not KL.render_request(tok, state, qs, KL.KNOWLINE31_GEN1, labels).twice
    assert all(KL.render_request(tok, state, {k: q}, KL.KNOWLINE31_GEN1, labels).twice for k, q in qs.items())
    together = e.encode_request(state, qs)
    alone = {k: e.encode(state, q) for k, q in qs.items()}       # encode() = a one-question request
    assert all(together[k].payload.ids != alone[k].payload.ids for k in qs)


# ---------------------------------------------------------------------------------- fuzz: engine == reference
def _random_request(rng):
    words = ["refund", "late", "broken", "Yes", "No", "A", "ok", "AB", "x", "tone", "\n", "  ", "price", "Zed"]
    s = lambda k: " ".join(rng.choice(words) for _ in range(rng.randint(0, k)))  # noqa: E731
    kind = rng.randint(0, 5)
    if kind == 0:
        state = s(40)
    elif kind == 1:
        state = {"a": s(5), "b": [s(3), {"c": s(4)}], "n": rng.randint(0, 9), "z": None}
    elif kind == 2:
        state = [{"role": rng.choice(["system", "user", "assistant"]), "content": s(10)} for _ in range(rng.randint(1, 4))]
    elif kind == 3:
        state = [{"role": rng.choice(["customer", "agent", "user"]), "content": s(10)} for _ in range(rng.randint(1, 3))]
    elif kind == 4:
        state = s(rng.randint(400, 1200))         # around the read-twice cut of the character-level tokenizer
    else:
        state = {"messages": [{"role": "user", "content": [{"type": "text", "text": s(8)}]}]}
    qs = {}
    for i in range(rng.randint(1, 4)):
        t = rng.choice(["noul", "choice", "score"])
        ins = rng.choice([None, s(6), {"rubric": s(3)}, ""])
        if t == "noul":
            q = {"type": t, "instructions": ins, **({"criteria": {"true": s(3)}} if rng.random() < 0.5 else {})}
        elif t == "choice":
            q = {"type": t, "instructions": ins, "criteria": {f"k{j}": rng.choice([None, s(3), {"d": j}]) for j in range(rng.randint(2, 30))}}
        else:
            q = {"type": t, "instructions": ins, "criteria": [rng.choice([s(3), {"lvl": j}, j]) for j in range(rng.randint(2, 7))]}
        qs[f"q{i}"] = q
    return state, qs


@pytest.mark.parametrize("strict", [False, True])
def test_fuzz_engine_equals_reference(strict):
    rng = random.Random(1121 + strict)
    tok = FakeLabelTok(strict=strict)
    labels, label_ids = R.probe_labels(tok)
    stats = {"twice": 0, "header": 0, "n": 0, "errors": 0}
    for _ in range(200):
        state, qs = _random_request(rng)
        for fam in FAMILIES:
            layout, hwl, temps = R.frontend_layout(fam)
            try:
                _, want, _, flags = R.render_prompts(tok, state, qs, labels, layout, hwl)
            except ValueError as exc:      # the release raises too (e.g. a strict template that rejects every fallback)
                with pytest.raises(ValueError) as got:
                    KL.render_request(tok, state, qs, KL.FRONTENDS[fam], labels)
                assert str(got.value) == str(exc)
                stats["errors"] += 1
                continue
            r = KL.render_request(tok, state, qs, KL.FRONTENDS[fam], labels)
            assert {k: v for k, v in r.prompts.items()} == want and r.twice == flags["twice"] and r.header == flags["header"]
            stats["twice"] += r.twice
            stats["header"] += r.header
            stats["n"] += 1
    assert stats["twice"] > 50 and stats["header"] >= 3 and stats["twice"] < stats["n"]
    assert (stats["errors"] > 0) == strict


# ---------------------------------------------------------------------------------- answers, errors, caps
def test_answers_equal_the_release_shape():
    e = enc("knowline31-gen1")
    for q, probs in ((G.NOUL, [0.7, 0.3]), (G.CHOICE, [0.2, 0.5, 0.3]), (G.SCORE, [0.1, 0.2, 0.7])):
        keys = e.options(q)
        assert keys == R.options_of(q)[0]
        assert e.answer(q, probs) == R.answer(q, keys, probs)
    assert e.options(G.NOUL) == ["true", "false"] and e.answer(G.NOUL, [0.7, 0.3]) == {"type": "noul", "noul": 0.7}
    a = e.answer(G.SCORE, [0.1, 0.2, 0.7])
    assert a["score"] == pytest.approx(1.6) and a["legend"] == {"0": "bad", "1": "ok\nfine", "2": "great"}
    assert 0 <= a["confidence"] <= 1


def test_softmax_matches_the_release():
    vals = [-0.3, -2.1, -5.0]
    for T in (1.0, 0.6944, 0.7874):
        assert KL.softmax(vals, T) == R.softmax(vals, T)
        assert V.softmax_t(vals, T) == pytest.approx(R.softmax(vals, T), abs=1e-15)


def test_errors_and_caps():
    e = enc("knowline31-gen1")
    with pytest.raises(ValueError, match="1..64 questions"):
        e.encode_request("s", {f"q{i}": G.NOUL for i in range(65)})
    with pytest.raises(ValueError, match="choice needs 2..255"):
        e.encode_request("s", {"c": {"type": "choice", "criteria": {f"k{i}": None for i in range(256)}}})
    with pytest.raises(ValueError, match="unknown question type"):
        e.encode_request("s", {"c": {"type": "rank"}})
    with pytest.raises(ValueError) as exc:
        e.encode_request("s", {"b": {"type": "box", "instructions": "the cat"}})
    assert str(exc.value).startswith("unsupported: ")
    with pytest.raises(ValueError) as exc:
        e.encode_request([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:"}}]}], {"r": G.NOUL})
    assert str(exc.value).startswith("unsupported: ")
    small = enc("knowline31-gen1", max_prompt_tokens=500)
    with pytest.raises(ValueError, match="maximum context length exceeded"):
        small.encode_request("x" * 600, {"r": G.NOUL})
    assert len(e.encode_request("s", {"c": {"type": "choice", "criteria": {f"k{i}": None for i in range(255)}}})["c"].payload.letter_ids) == 255


# ---------------------------------------------------------------------------------- end to end: serve.App + backend + fake vLLM
class _Vllm(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    seen = []

    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Vllm.seen.append(body)
        ids = body["allowed_token_ids"]
        top = {f"token_id:{t}": -0.5 * i for i, t in enumerate(ids)}             # logprobs 0, -0.5, -1.0, ...
        raw = json.dumps({"choices": [{"logprobs": {"top_logprobs": [top]}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


@pytest.fixture()
def vllm_url():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Vllm)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    _Vllm.seen.clear()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()
    srv.server_close()


@pytest.mark.parametrize("family", FAMILIES)
def test_serve_app_end_to_end(vllm_url, family):
    """/v1/systemone through engine/serve.py's App: one encode_request per request, the reference prompts, label ids,
    per-type temperature, the release answer shape."""
    eng = str(Path(__file__).resolve().parent.parent / "engine")
    if eng not in sys.path:
        sys.path.insert(0, eng)
    from backends import vllm_readout as SV   # the module object serve.py sees
    from serve import App, Scheduler
    tok = FakeLabelTok()
    be = SV.VllmReadoutBackend("unused", family=family, name=family, base_url=vllm_url, tokenizer=tok)
    assert callable(be.encode_request)
    calls = []
    orig = be.encoder.encode_request
    be.encoder.encode_request = lambda st, qs: calls.append(len(qs)) or orig(st, qs)
    sched = Scheduler(be)
    app = App(be, sched, "tok", family)
    sched.start()
    name, state, qs = [r for r in G.requests(0.42) if r[0] == "over_cut_many_q"][0]
    answers, n = asyncio.run(app.decide(state, qs, "/v1/systemone"))
    assert calls == [len(qs)]
    labels, label_ids = R.probe_labels(tok)
    layout, hwl, temps = R.frontend_layout(family)
    _, want, _, flags = R.render_prompts(tok, state, qs, labels, layout, hwl)
    sent = sorted(json.dumps(b["prompt"]) for b in _Vllm.seen)
    assert sent == sorted(json.dumps(tok.encode(t, add_special_tokens=False)) for t, _ in want.values())
    assert all(b["max_tokens"] == 1 and b["temperature"] == 0 and b["allowed_token_ids"] == label_ids[:len(b["allowed_token_ids"])] for b in _Vllm.seen)
    for qid, q in qs.items():
        keys = want[qid][1]
        probs = R.softmax([-0.5 * i for i in range(len(keys))], temps.get(q["type"], 1.0))
        ref = R.answer(q, keys, probs)
        got = answers[qid]
        assert got.keys() == ref.keys() and got["type"] == ref["type"]
        for k in ("noul", "score", "confidence"):
            if k in ref:
                assert got[k] == pytest.approx(ref[k], abs=1e-12)
        if "probabilities" in ref:
            assert list(got["probabilities"]) == list(ref["probabilities"])
            assert list(got["probabilities"].values()) == pytest.approx(list(ref["probabilities"].values()), abs=1e-12)
    assert n == sum(len(tok.encode(t, add_special_tokens=False)) for t, _ in want.values())
    be.close()


def test_other_backends_keep_per_question_encode():
    assert not hasattr(V.ReadoutEncoder(FakeLabelTok(), V.load_family_config("rune")), "knowline")
    src = (Path(__file__).resolve().parent.parent / "engine" / "serve.py").read_text()
    assert 'callable(getattr(backend, "encode_request", None))' in src      # the one request-level hook
    for fam in ("rune", "quyet", "blink", "jeffan", "gemma4"):            # a property: None outside the KnowLine families
        be = object.__new__(V.VllmReadoutBackend)
        be.family = fam
        assert be.encode_request is None


# ---------------------------------------------------------------------------------- tiny synthetic Gemma-4 checkpoint
@needs_tok
def test_tiny_checkpoint_reference_vs_engine(tmp_path, vllm_url):
    """A 2-layer Gemma-4 text model with the KnowLine tokenizer and Gen1's soft-cap: the reference's hf-run (the release's
    --backend hf path) and the engine (renderer + a vLLM stand-in that evaluates the same model with allowed_token_ids and
    processed logprobs) give the same probabilities; --fp32-head runs with tied embeddings."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    import shutil
    from transformers import AutoTokenizer
    tc = transformers.Gemma4TextConfig(
        vocab_size=262144, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
        head_dim=16, global_head_dim=16, num_global_key_value_heads=1, layer_types=["sliding_attention", "full_attention"],
        sliding_window=16, final_logit_softcapping=20.833333333333336, tie_word_embeddings=True, hidden_size_per_layer_input=0,
        vocab_size_per_layer_input=262144, max_position_embeddings=4096, attention_k_eq_v=True, bos_token_id=2, eos_token_id=1, pad_token_id=0)
    torch.manual_seed(0)
    model = transformers.Gemma4ForCausalLM(tc).eval()
    d = tmp_path / "tiny"
    model.save_pretrained(d)
    for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        shutil.copy(Path(TOKDIR) / f, d / f)
    tok = AutoTokenizer.from_pretrained(d)
    rows = [{"id": f"r{i}", "state": st, "question": q} for i, (st, q) in enumerate(
        [("Customer: broken.", G.NOUL), ({"a": 1, "b": ["x"]}, G.CHOICE), ("Rate it.", G.SCORE), (G._filler(1200), G.NOUL),
         ([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}], G.NOUL_CRIT)])]
    data = tmp_path / "rows.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "ref.jsonl"
    for fam in ("knowline31-gen1", "knowline31-gen2"):
        out.unlink(missing_ok=True)
        assert R.main(["hf-run", "--frontend", fam, "--model-dir", str(d), "--set", "s1", "--data-file", str(data),
                       "--out", str(out), "--dtype", "float32", "--device", "cpu"]) == 0
        ref = {json.loads(l)["key"]: json.loads(l) for l in out.read_text().splitlines()}
        assert len(ref) == 5 and all(r["http"] == 200 for r in ref.values())
        assert [ref[f"r{i}"]["twice"] for i in range(5)] == [True, True, True, False, True]
        e = V.ReadoutEncoder(tok, V.load_family_config(fam))
        for r in rows:
            item = e.encode(r["state"], r["question"])
            with torch.no_grad():
                logits = model(input_ids=torch.tensor([item.payload.ids])).logits[0, -1].double()
            allowed = logits[item.payload.letter_ids]
            values = (allowed - torch.logsumexp(allowed, 0)).tolist()     # vLLM processed_logprobs with allowed_token_ids
            probs = V.softmax_t(values, item.payload.temperature)
            got = e.answer(r["question"], probs)
            want = ref[r["id"]]["answer"]
            if "noul" in want:
                assert got["noul"] == pytest.approx(want["noul"], abs=1e-5)
            else:
                assert list(got["probabilities"].values()) == pytest.approx(list(want["probabilities"].values()), abs=1e-5)
    # Gen1.5 against a Gen1 reference: the four rows read twice are carried over, the long row (header) is computed
    g1 = tmp_path / "ref-gen1.jsonl"
    out.unlink()
    assert R.main(["hf-run", "--frontend", "knowline31-gen1", "--model-dir", str(d), "--set", "s1", "--data-file", str(data),
                   "--out", str(g1), "--dtype", "float32", "--device", "cpu"]) == 0
    assert R.main(["hf-run", "--frontend", "knowline31-gen1.5", "--model-dir", str(d), "--set", "s1", "--data-file", str(data),
                   "--out", str(out), "--dtype", "float32", "--device", "cpu", "--copy-unchanged-from", str(g1)]) == 0
    g15 = {json.loads(l)["key"]: json.loads(l) for l in out.read_text().splitlines()}
    assert [g15[f"r{i}"].get("carried_from") for i in range(5)] == ["knowline31-gen1"] * 3 + [None, "knowline31-gen1"]
    assert g15["r3"]["header"] and not g15["r3"]["twice"]
    out.unlink()
    assert R.main(["hf-run", "--frontend", "knowline31-gen1", "--model-dir", str(d), "--set", "s1", "--data-file", str(data),
                   "--out", str(out), "--dtype", "float32", "--device", "cpu", "--fp32-head"]) == 0
    fp32 = [json.loads(l) for l in out.read_text().splitlines()]
    assert len(fp32) == 5 and all(r["http"] == 200 for r in fp32)
