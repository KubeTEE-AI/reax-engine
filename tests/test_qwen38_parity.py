"""bench/qwen38_parity.py: the pure parts (stdlib only, CI) and the reference arm end to end on a tiny random Qwen3.5 model on CPU
(needs torch + transformers + the pinned tokenizer files in $QWEN38_TOKENIZER_DIR; skipped otherwise). The REAX arm needs a GPU
(phase B, docs/models/qwen3.8-27b.md)."""
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from bench import qwen38_parity as P
from bench import sets

ROWS = {
    "a": {"id": "a", "keys": ["x", "y"], "probs": [0.7, 0.3], "n_tokens": 10},
    "b": {"id": "b", "keys": ["x", "y", "z"], "probs": [0.2, 0.5, 0.3], "n_tokens": 12},
    "c": {"id": "c", "keys": ["false", "true"], "probs": [0.4, 0.6], "n_tokens": 8},
    "u": {"id": "u", "unsupported": "maximum context length exceeded: 9000 > 8192 tokens"},
}


def test_restricted_softmax():
    p = P.restricted_softmax([1.0, 1.0, 50.0], 2)                  # the third code is not an option: it takes no mass
    assert p == pytest.approx([0.5, 0.5]) and math.isclose(sum(p), 1.0)
    assert P.restricted_softmax([0.0, math.log(3.0)], 2) == pytest.approx([0.25, 0.75])
    assert P.restricted_softmax([2.0, 0.0], 2, temperature=2.0) == pytest.approx(P.restricted_softmax([1.0, 0.0], 2))
    assert P.restricted_softmax([1000.0, 0.0], 2)[0] == pytest.approx(1.0)      # no overflow


def test_pack():
    assert P.pack([5, 5, 5, 5, 5], 2, 100) == [[0, 1], [2, 3], [4]]
    assert P.pack([60, 60, 10], 8, 100) == [[0], [1, 2]]               # the token budget splits a step
    assert P.pack([200, 5], 8, 100) == [[0], [1]]                      # an item over the budget runs alone
    assert P.pack([1] * 5, 1, 100) == [[0], [1], [2], [3], [4]] and P.pack([], 4, 10) == []


def test_compare_identical_and_flips():
    same = P.compare(ROWS, {k: dict(v) for k, v in ROWS.items()})
    assert same["n"] == 3 and same["bit_identical"] == 3 and same["top_choice_agreement"] == 1.0 and same["max_abs_dp"] == 0.0
    assert same["unsupported_ref"] == same["unsupported_cand"] == 1 and same["token_count_mismatch"] == 0
    cand = {k: dict(v) for k, v in ROWS.items()}
    cand["a"]["probs"] = [0.45, 0.55]                                 # flips the argmax
    cand["b"]["probs"] = [0.2, 0.52, 0.28]
    cand["c"]["n_tokens"] = 9
    r = P.compare(ROWS, cand)
    assert r["bit_identical"] == 1 and r["argmax_flips"] == ["a"] and r["top_choice_agreement"] == pytest.approx(2 / 3)
    assert r["max_abs_dp"] == pytest.approx(0.25) and r["token_count_mismatch"] == 1
    with pytest.raises(AssertionError, match="option keys differ"):
        P.compare(ROWS, {**cand, "a": {**cand["a"], "keys": ["x", "q"]}})
    assert P.compare(ROWS, {"a": ROWS["a"]})["ref_only"] == 3


def test_compare_gold_accuracy():
    items = [sets.Item("a", "s", "q", {"type": "choice", "criteria": {"x": "", "y": ""}}, gold="x", req="r1"),
             sets.Item("b", "s", "q", {"type": "choice", "criteria": {"x": "", "y": "", "z": ""}}, gold="y", req="r2"),
             sets.Item("c", "s", "q", {"type": "noul"}, gold="true", req="r3")]
    cand = {k: dict(v) for k, v in ROWS.items()}
    cand["a"]["probs"] = [0.45, 0.55]                                 # candidate now wrong on a
    g = P.compare(ROWS, cand, items)["gold"]
    assert g["n"] == 3 and g["ref_acc"] == 1.0 and g["cand_acc"] == pytest.approx(2 / 3)
    assert g["delta"]["delta_pp"] == pytest.approx(-100 / 3) and g["delta"]["n"] == 3


def test_parse_opts_and_cli_surface(tmp_path):
    assert P.parse_opts(["compile=0", "budget=8192", "linear=bf16", "shared-state=true"]) == {"compile": 0, "budget": 8192, "linear": "bf16", "shared_state": True}
    ref, cand = tmp_path / "r.jsonl", tmp_path / "c.jsonl"
    P.write_rows(ref, list(ROWS.values()))
    P.write_rows(cand, list(ROWS.values()))
    out = tmp_path / "o.json"
    assert P.main(["compare", str(ref), str(cand), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["bit_identical"] == 3
    for arm in ("ref", "reax"):
        with pytest.raises(SystemExit):
            P.main([arm])                                               # --model, --out-dir and --tag are required


def test_set_specs(tmp_path):
    assert P.parse_spec("p300") == ("p300", "", 0, 1) and P.parse_spec("di:1000") == ("di", "", 1000, 1)
    assert P.parse_spec("di:1000@5") == ("di", "", 1000, 5) and P.parse_spec("file=/x/y.jsonl@2") == ("file", "/x/y.jsonl", 0, 2)
    assert [P.spec_label(x) for x in ("p300", "di:1000", "di:1000@5", "file=/x/items.jsonl")] == ["p300", "di1000", "di1000e5", "items"]
    for bad in ("s1", "nope", "di:x"):
        with pytest.raises((SystemExit, ValueError)):
            P.parse_spec(bad)
    f = tmp_path / "items.jsonl"
    P.write_rows(f, [{"id": f"i{k}", "state": "s", "question": {"type": "noul"}} for k in range(10)])
    assert [it.key for it in P.load_items(f"file={f}")] == [f"i{k}" for k in range(10)]
    assert [it.key for it in P.load_items(f"file={f}@4")] == ["i0", "i4", "i8"]           # every 4th: a subset of the full list


def test_di_subset_is_a_subset_of_di1000(tmp_path):
    rows = [{"id": f"r{k}", "state": f"s{k}", "questions": {"q1": {"type": "noul"}, "q2": {"type": "noul"}}, "_evaluation": {"run_id": f"r{k}"}}
            for k in range(40)]
    P.write_rows(tmp_path / "di5k-rows.jsonl", rows)
    full = {it.key for it in P.load_items("di:20", tmp_path)}
    sub = {it.key for it in P.load_items("di:20@3", tmp_path)}
    assert len(full) == 40 and sub < full and len(sub) == 14


class FakeBackend:
    """Deterministic stand-in with the Backend surface the REAX arm uses: probabilities depend on the item only, not on the batch."""
    max_batch_tokens = 50

    def __init__(self):
        self.steps = []

    def encode(self, state, question):
        if state == "too long":
            raise ValueError("maximum context length exceeded: 99999 > 8192 tokens")
        return SimpleNamespace(payload=state, n_tokens=len(state), n_options=2)

    def options(self, question):
        return ["false", "true"]

    def run(self, batch):
        self.steps.append(len(batch))
        return [[1 / (1 + e.n_tokens), e.n_tokens / (1 + e.n_tokens)] for e in batch]


def test_reax_rows_modes_agree_and_are_deterministic():
    items = [sets.Item(f"i{k}", "x" * (5 + 3 * k), "q", {"type": "noul"}) for k in range(8)] + [sets.Item("big", "too long", "q", {"type": "noul"})]
    be = FakeBackend()
    c1, st1 = P.reax_rows(be, items, "c1", 8)
    assert be.steps == [1] * 8 and st1["decisions"] == 8 and st1["unsupported"] == 1 and st1["steps"] == 8
    be2 = FakeBackend()
    bt, st2 = P.reax_rows(be2, items, "batched", 4)
    assert be2.steps == [4, 2, 2]                                                            # 4 items per step at most, token budget 50
    assert st2["steps"] < st1["steps"]
    r1, r2 = {r["id"]: r for r in c1}, {r["id"]: r for r in bt}
    cmp = P.compare(r1, r2)
    assert cmp["n"] == 8 and cmp["bit_identical"] == 8 and cmp["unsupported_ref"] == cmp["unsupported_cand"] == 1
    assert P.compare(r1, {r["id"]: r for r in P.reax_rows(FakeBackend(), items, "c1", 8)[0]})["bit_identical"] == 8     # run1 == run2


# ---------------------------------------------------------------------------------------------- reference arm on a tiny model
def _tiny_model(tmp_path, tok_dir):
    torch = pytest.importorskip("torch")
    tf = pytest.importorskip("transformers")
    if not hasattr(tf, "Qwen3_5ForConditionalGeneration"):
        pytest.skip("transformers without Qwen3_5")
    cfg = tf.Qwen3_5Config(
        text_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                         linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4, vocab_size=248320,
                         layer_types=["linear_attention"] * 3 + ["full_attention"], full_attention_interval=4, max_position_embeddings=4096,
                         tie_word_embeddings=False),
        vision_config=dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=32), tie_word_embeddings=False)
    torch.manual_seed(0)
    m = tf.Qwen3_5ForConditionalGeneration(cfg).to(torch.bfloat16)
    d = tmp_path / "tiny"
    m.save_pretrained(d)
    for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "vocab.json", "merges.txt"):
        if (Path(tok_dir) / f).exists():
            (d / f).write_bytes((Path(tok_dir) / f).read_bytes())
    return d


def test_reference_arm_end_to_end_on_cpu(tmp_path):
    tok_dir = os.environ.get("QWEN38_TOKENIZER_DIR")
    if not tok_dir:
        pytest.skip("QWEN38_TOKENIZER_DIR not set")
    tiny = _tiny_model(tmp_path, tok_dir)
    items = [{"id": f"i{k}", "state": {"n": k, "t": "word " * (3 + 5 * k)}, "question": q} for k, q in enumerate([
        {"type": "choice", "instructions": "Pick", "criteria": {"alpha": "first", "beta": "second", "gamma": None}},
        {"type": "noul", "instructions": "True?"}, {"type": "score", "instructions": "Rate", "criteria": ["bad", "ok", "good"]},
        {"type": "choice", "instructions": "Pick", "criteria": {"p": "1", "q": "2"}}])]
    f = tmp_path / "items.jsonl"
    P.write_rows(f, items)
    common = ["--model", str(tiny), "--sets", f"file={f}", "--device", "cpu", "--out-dir", str(tmp_path)]
    for tag, extra in (("r1", []), ("r2", []), ("rf", ["--head", "fp32"]), ("rb", ["--batch", "4"])):
        assert P.main(["ref", *common, "--tag", tag, *extra]) in (0, None)
    r1, r2, rf, rb = (P.read_rows(tmp_path / f"{t}-items.jsonl") for t in ("r1", "r2", "rf", "rb"))
    assert set(r1) == {"i0", "i1", "i2", "i3"} and all("probs" in r for r in r1.values())
    assert [len(r1[i]["probs"]) for i in ("i0", "i1", "i2", "i3")] == [3, 2, 3, 2] and r1["i1"]["keys"] == ["false", "true"]
    assert all(math.isclose(sum(r["probs"]), 1.0, rel_tol=1e-9) for r in r1.values())
    assert P.compare(r1, r2)["bit_identical"] == 4                       # run1 == run2 (same process settings, batch 1)
    for other in (rf, rb):                                               # fp32 head and left-padded batches: same answers within bf16 noise
        c = P.compare(r1, other)
        assert c["n"] == 4 and c["max_abs_dp"] < 0.01, c
    meta = json.loads((tmp_path / "r1.meta.json").read_text())
    assert meta["entries"][f"file={f}"]["answered"] == 4 and meta["versions"]["torch"]
    # over-length items are marked unsupported exactly like the engine's 422 (the engine says: "maximum context length exceeded")
    assert P.main(["ref", *common, "--tag", "rc", "--max-input-tokens", "100"]) in (0, None)
    rc = P.read_rows(tmp_path / "rc-items.jsonl")
    assert any(r.get("unsupported", "").startswith("maximum context length exceeded") for r in rc.values())


# ---------------------------------------------------------------------------------------------- snapshot verifier (offline)
def test_verify_snapshot(tmp_path):
    import hashlib
    from bench import verify_snapshot as V
    blob = b"hello"
    big = b"x" * 1000
    (tmp_path / "a.json").write_bytes(blob)
    (tmp_path / "w.safetensors").write_bytes(big)
    git_oid = hashlib.sha1(b"blob 5\0hello").hexdigest()
    files = [{"path": "a.json", "oid": git_oid, "size": 5},
             {"path": "w.safetensors", "oid": "ignored", "size": 1000, "lfs": {"oid": hashlib.sha256(big).hexdigest(), "size": 1000}}]
    r = V.verify(files, tmp_path)
    assert r["ok"] == 2 and not r["bad"] and not r["missing"] and r["extra"] == []
    assert any(line.endswith("  w.safetensors") and line.startswith(hashlib.sha256(big).hexdigest()) for line in r["manifest"])
    (tmp_path / "w.safetensors").write_bytes(big + b"!")                        # a flipped/extended LFS file fails
    (tmp_path / "stray.txt").write_text("x")
    r = V.verify(files, tmp_path)
    assert r["bad"] == ["w.safetensors"] and r["extra"] == ["stray.txt"]
    (tmp_path / "a.json").unlink()
    assert V.verify(files, tmp_path)["missing"] == ["a.json"] and V.verify(files, tmp_path, only_present=True)["missing"] == []
    with pytest.raises(SystemExit):
        V.listing("Qwen/Qwen3.8-27B", "main")                                   # branch names are refused: pin a commit


# ---------------------------------------------------------------------------------------------- the whole pod-run matrix (fabricated files)
def _fake_run(tmp_path, with_gold=True):
    """A data dir (P300 + DI rows) and an out dir holding every file bench/qwen38_pod_parity.sh writes, with identical answers."""
    data, out = tmp_path / "data", tmp_path / "out"
    data.mkdir()
    out.mkdir()
    q = {"type": "choice", "instructions": "i", "criteria": {"a": "x", "b": "y"}}
    P.write_rows(data / "p300-input.jsonl", [{"task_id": f"p{k}", "state": "s", "question": q} for k in range(6)])
    P.write_rows(data / "p300-gold.jsonl", [{"opaque_id": f"p{k}", "type": "choice", "expected": "a" if k % 2 else "b"} for k in range(6)])
    P.write_rows(data / "di5k-rows.jsonl", [{"id": f"r{k}", "state": "s", "questions": {"q1": q, "q2": {"type": "noul"}}, "expected": {"q1": "a", "q2": "yes"},
                                             "_evaluation": {"run_id": f"r{k}"}} for k in range(20)])
    for name, ref, cand, spec in P.report_pairs(10, 2):
        for f in (ref, cand):
            if not (out / f"{f}.jsonl").exists():
                rows = []
                for it in P.load_items(spec if f == ref or "e2" in f else spec.split("@")[0], data):
                    keys = P.sets.option_keys(it.question)
                    rows.append({"id": it.key, "keys": keys, "probs": [0.7] + [0.3 / (len(keys) - 1)] * (len(keys) - 1), "n_tokens": 7})
                P.write_rows(out / f"{f}.jsonl", rows)
    (out / "reax-fp8-a.meta.json").write_text(json.dumps({"load_seconds": 5, "peak_alloc_gib": 33.1, "entries": {"c1-p300": {"decisions_per_s": 4.2}}}))
    return data, out


def test_report_matrix(tmp_path):
    data, out = _fake_run(tmp_path)
    assert P.main(["report", "--out-dir", str(out), "--data-dir", str(data), "--di", "10", "--sub", "2"]) == 0
    names = [n for n, *_ in P.report_pairs(10, 2)]
    assert len(names) == len(set(names)) == 16
    for n in names:
        r = json.loads((out / f"REPORT-{n}.json").read_text())
        assert r["bit_identical"] == r["n"] > 0 and r["top_choice_agreement"] == 1.0 and r["max_abs_dp"] == 0.0, n
        assert r["token_count_mismatch"] == 0 and "gold" in r
    text = (out / "summary.txt").read_text()
    assert "fp8-c1-vs-ref-b1-p300" in text and "golden-fp8-run1-vs-run2-di10e2" in text and "peak alloc 33.1 GiB" in text
    sub = json.loads((out / "REPORT-bf16-c1-vs-ref-b1-di10e2.json").read_text())
    full = json.loads((out / "REPORT-fp8-c1-vs-ref-b1-di10.json").read_text())
    assert 0 < sub["n"] < full["n"] and sub["ref_only"] == full["n"] - sub["n"]        # the subset arms compare on the shared items only


def test_report_skips_missing_files(tmp_path):
    data, out = _fake_run(tmp_path)
    (out / "reax-bf16-c1-p300.jsonl").unlink()
    assert P.main(["report", "--out-dir", str(out), "--data-dir", str(data), "--di", "10", "--sub", "2"]) == 0
    assert "bf16-c1-vs-ref-b1-p300" in (out / "summary.txt").read_text() and "skipped (missing reax-bf16-c1-p300.jsonl)" in (out / "summary.txt").read_text()
    assert not (out / "REPORT-bf16-c1-vs-ref-b1-p300.json").exists()


def test_report_pairs_public_second_set():
    """SET2=public231 (no DI file on the pod): the same 16 comparisons, DI-1000 and its subset replaced by public231."""
    a, b = P.report_pairs(), P.report_pairs(second="public231")
    assert len(a) == len(b) == 16 and len({x[0] for x in b}) == 16
    assert not any("di" in f for row in b for f in row)
    assert ("golden-fp8-run1-vs-run2-public231", "reax-fp8-a-c1-public231", "reax-fp8-b-c1-public231", "public231") in b
    assert [x[0] for x in a] == [x[0] for x in P.report_pairs(1000, 5, "")]


def test_reference_arm_other_head_classes_on_cpu(tmp_path):
    """The reference arm loads the checkpoint's own head class (never remote code): the same tiny weights saved as
    Qwen3_5ForCausalLM (model.language_model.* + lm_head, like Jeffan-27B / cerno) give the stock answers, and saved as a headless
    Qwen3_5Model (language_model.* + visual.*, 255-row readout.safetensors = the code rows, like d3-ultra / WeMM) give the fp32-head answers."""
    tok_dir = os.environ.get("QWEN38_TOKENIZER_DIR")
    if not tok_dir:
        pytest.skip("QWEN38_TOKENIZER_DIR not set")
    torch = pytest.importorskip("torch")
    from safetensors.torch import load_file, save_file
    from engine import d3_contract
    from transformers import AutoTokenizer
    tiny = _tiny_model(tmp_path, tok_dir)
    sd = load_file(str(tiny / "model.safetensors"))
    cfg = json.loads((tiny / "config.json").read_text())
    _, code_ids = d3_contract.answer_codes(AutoTokenizer.from_pretrained(str(tiny)))
    toks = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "vocab.json", "merges.txt")
    causal, headless = tmp_path / "causal", tmp_path / "headless"
    for d in (causal, headless):
        d.mkdir()
        for f in toks:
            if (tiny / f).exists():
                (d / f).write_bytes((tiny / f).read_bytes())
    save_file({k: v for k, v in sd.items() if not k.startswith(("model.visual.", "mtp."))}, str(causal / "model.safetensors"), metadata={"format": "pt"})
    (causal / "config.json").write_text(json.dumps({**cfg["text_config"], "architectures": ["Qwen3_5ForCausalLM"], "model_type": "qwen3_5_text",
                                                    "auto_map": {"AutoModel": "modeling_never_imported.X"}}))
    save_file({k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}, str(headless / "model.safetensors"), metadata={"format": "pt"})
    save_file({"weight": sd["lm_head.weight"][torch.tensor(code_ids)].float().contiguous()}, str(headless / "readout.safetensors"))
    (headless / "decision_config.json").write_text(json.dumps({"token_ids": code_ids}))
    (headless / "config.json").write_text(json.dumps({**cfg, "architectures": ["Qwen3_5Model"]}))
    items = [{"id": f"i{k}", "state": {"n": k, "t": "word " * (3 + 5 * k)}, "question": q} for k, q in enumerate([
        {"type": "choice", "instructions": "Pick", "criteria": {"alpha": "first", "beta": "second", "gamma": None}},
        {"type": "noul", "instructions": "True?"}])]
    f = tmp_path / "items.jsonl"
    P.write_rows(f, items)
    run = lambda m, tag, *x: P.main(["ref", "--model", str(m), "--sets", f"file={f}", "--device", "cpu", "--out-dir", str(tmp_path), "--tag", tag, *x])  # noqa: E731
    run(tiny, "stock"), run(tiny, "stockf", "--head", "fp32"), run(causal, "causal"), run(headless, "headless")
    stock, stockf, c, h = (P.read_rows(tmp_path / f"{t}-items.jsonl") for t in ("stock", "stockf", "causal", "headless"))
    assert P.compare(stock, c)["max_abs_dp"] < 1e-6, P.compare(stock, c)
    assert P.compare(stockf, h)["max_abs_dp"] < 1e-6, P.compare(stockf, h)
