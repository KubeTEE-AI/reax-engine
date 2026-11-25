"""gemma4-code-v1 (the generic Gemma-4-31B readout) and the guarantee that jeffan-31b-1710 did not change. CPU only.

Two goldens pin Jeffan: tests/fixtures/jeffan_31b_1710_golden_faketok.json and ..._realtok.json were written by
tests/jeffan_golden.py running on main @ 3ef684ed, i.e. BEFORE the generic template existed. Real-tokenizer tests need the
tokenizer files of Jeffan-31b-1710 or of google/gemma-4-31B-it (tokenizer.json and chat_template.jinja are byte-identical in
both repos); point GEMMA4_TOKENIZER_DIR at a directory holding them, otherwise those tests skip.
"""
import json
import math
import os
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from engine import registry
from engine.backends import vllm_readout as V
from tests import jeffan_golden as G
from tests.fake_tok import FakeTok
from tests.test_vllm_readout import CHOICE, NOUL, SCORE, FakeVllm, fake_vllm  # noqa: F401  (fixture re-used)

FIX = Path(__file__).parent / "fixtures"
TOKDIR = os.environ.get("GEMMA4_TOKENIZER_DIR")
needs_tok = pytest.mark.skipif(not TOKDIR, reason="set GEMMA4_TOKENIZER_DIR to a directory with the Gemma-4-31B tokenizer files")


def enc(family, tok=None, **ov):
    return V.ReadoutEncoder(tok or FakeTok(), V.load_family_config(family, None, **ov))


def dump(doc):
    return json.dumps(doc, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


# ---------------------------------------------------------------------------------- Jeffan did not change
def test_jeffan_cpu_golden_fake_tokenizer():
    """Registry record, family config, presets, argv, CLI text, rendered prompts (first read and read-twice), temperatures,
    answers, error messages, caps and the request bodies sent to vLLM: byte-identical to the pre-change golden."""
    assert dump(G.build(FakeTok(), "faketok")) == (FIX / "jeffan_31b_1710_golden_faketok.json").read_text()


@needs_tok
def test_jeffan_cpu_golden_real_tokenizer():
    gold = json.loads((FIX / "jeffan_31b_1710_golden_realtok.json").read_text())
    assert G.file_sha256(Path(TOKDIR) / "tokenizer.json") == gold["meta"]["tokenizer_json_sha256"]
    assert G.file_sha256(Path(TOKDIR) / "chat_template.jinja") == gold["meta"]["chat_template_sha256"]
    doc = G.build(G.load_tokenizer(TOKDIR), "realtok")
    doc["meta"].update(tokenizer_json_sha256=gold["meta"]["tokenizer_json_sha256"], chat_template_sha256=gold["meta"]["chat_template_sha256"])
    assert dump(doc) == (FIX / "jeffan_31b_1710_golden_realtok.json").read_text()


def test_jeffan_golden_is_a_pre_change_artifact():
    """The fixtures say which commit wrote them, and that commit is not this change."""
    for name in ("faketok", "realtok"):
        meta = json.loads((FIX / f"jeffan_31b_1710_golden_{name}.json").read_text())["meta"]
        assert meta["engine_base_commit"] == G.ENGINE_BASE_COMMIT == "3ef684ed488d13c22d683feafec17f7afb5ae385"


def test_jeffan_family_defaults_are_spelled_out():
    """Redundant with the golden on purpose: the numbers a reviewer looks for, in one place."""
    c = V.load_family_config("jeffan")
    assert (c.family, c.max_options, c.max_prompt_tokens, c.reread_below, c.max_reread_tokens) == ("jeffan", 255, 8192, 0.9, 16440)
    assert c.temperatures == {"choice": 1.0, "score": 1.0, "noul": 1.0} and c.default_temperature == 1.0
    assert set(asdict(c)) == {"family", "temperatures", "max_options", "max_prompt_tokens", "max_state_tokens", "min_state_tokens",
                              "no_truncation", "default_temperature", "reread_below", "max_reread_tokens"}   # no field was added
    spec = registry.get("jeffan")
    assert spec.id == "jeffan-31b-1710" and spec.revision == "cebfa86c2bed2b5c83b12e44de4374b20c87fd79"
    assert spec.production_opts == {"preset": "fp8-kv-colo-bi", "max_input_tokens": 8192, "max_options": 255}
    argv = V.vllm_argv(V.preset_for("jeffan", "fp8-kv-colo-bi"), "/m")
    assert argv[argv.index("--max-model-len") + 1] == "16448" and V.preset_for("jeffan", "fp8-kv-colo-bi").env == {"VLLM_BATCH_INVARIANT": "1"}
    assert V.DEFAULT_PRESET["jeffan"] == "fp8-kv"
    assert V.JEFFAN_TEMPLATE.system == V.JEFFAN_SYSTEM and V.JEFFAN_TEMPLATE.closing == V.JEFFAN_CLOSING


# ---------------------------------------------------------------------------------- registry entry
def test_registry_entry_gemma4():
    s = registry.get("gemma-4-31b-it")
    assert registry.get("gemma4-code-v1") is s and registry.get("gemma-4-31b") is s
    assert (s.hf_repo, s.revision, s.licence) == ("google/gemma-4-31B-it", "842da3794eaa0b77d5f08bae87a17459d91ff475", "Apache-2.0")
    assert s.status == "vllm-backed" and s.backend_kind == "vllm" and s.model_kind == "decision" and not s.gated
    assert s.production_opts == {}, "registry entry only: no production / reference-profile recipe"
    assert "gemma4-code-v1" in s.readout and "ONE read" in s.readout
    assert "gemma-4-31b-it" in registry.table()


def test_registry_build_serves_family_gemma4(fake_vllm):
    be = registry.build("gemma4-code-v1", "unused", base_url=fake_vllm, tokenizer=FakeTok())
    assert (be.name, be.family, be.preset.name) == ("gemma-4-31b-it", "gemma4", "bf16")   # bf16 default (s1m-supervisor 13 Nov 2026)
    assert be.cfg.reread_below == 0.0 and be.max_input_tokens == 8192
    be.close()


# ---------------------------------------------------------------------------------- the readout
CASES = {"choice": CHOICE, "score": SCORE, "noul": NOUL,
         "list": {"type": "choice", "instructions": "L", "criteria": ["p", "q"]},
         "noinstr": {"type": "choice", "criteria": {"a": "x", "b": None}}}


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize("state", [{"a": 1}, "raw", None, ""])
def test_gemma4_first_read_is_jeffans_first_read(name, state):
    """Same wording, codes and letter ids; the generic template only drops the re-read and builds no read-twice prompt."""
    g, j = enc("gemma4").encode(state, CASES[name]), enc("jeffan").encode(state, CASES[name])
    assert g.payload.ids == j.payload.ids and g.payload.letter_ids == j.payload.letter_ids and g.n_options == j.n_options
    assert (g.payload.temperature, g.payload.reread_ids, g.payload.reread_below) == (1.0, None, 0.0)
    assert j.payload.reread_ids is not None and j.payload.reread_below == 0.9


def test_gemma4_prompt_text_and_options():
    e = enc("gemma4")
    it = e.encode({"a": 1}, CHOICE)
    body = 'State:\n{"a": 1}\n\nQuestion:\nPick one.\n\nOptions:\nA: x: first\nB: y\nC: z: {"k": 1}'
    assert FakeTok().decode(it.payload.ids) == "<system>" + V.JEFFAN_SYSTEM + "</><user>" + body + "\n\n" + V.JEFFAN_CLOSING + "</><model>"
    assert e.options(NOUL) == ["false", "true"] and e.options(SCORE) == ["0", "1", "2"]
    assert e.answer(NOUL, [0.3, 0.7]) == {"type": "noul", "noul": 0.7, "confidence": 0.7, "probabilities": {"false": 0.3, "true": 0.7}}
    assert e.answer(CHOICE, [0.2, 0.5, 0.3])["choice"] == "y"
    assert e.answer(SCORE, [0.0, 0.5, 0.5])["score"] == 1.5


def test_gemma4_errors_and_limits():
    e = enc("gemma4")
    for bad in ({"type": "x"}, {"type": "choice", "criteria": {}}, {"type": "score", "criteria": {}}, "no"):
        with pytest.raises(V.QuestionError):
            e.encode("s", bad)
    with pytest.raises(V.QuestionError, match="too many options"):
        e.encode("s", {"type": "choice", "criteria": {f"k{i}": None for i in range(27)}})   # FakeTok has 26 codes
    n1 = len(e.encode("w" * 100, CHOICE).payload.ids)
    small = enc("gemma4", max_prompt_tokens=n1)
    small.encode("w" * 100, CHOICE)
    with pytest.raises(ValueError, match="maximum context length"):
        small.encode("w" * 101, CHOICE)


def test_gemma4_family_config():
    c = V.load_family_config("gemma4")
    assert (c.family, c.max_options, c.max_prompt_tokens, c.reread_below, c.max_reread_tokens) == ("gemma4", 255, 8192, 0.0, 0)
    assert c.temperatures == {"choice": 1.0, "score": 1.0, "noul": 1.0}
    j = asdict(V.load_family_config("jeffan"))
    g = asdict(c)
    assert {k: (j[k], g[k]) for k in j if j[k] != g[k]} == {"family": ("jeffan", "gemma4"), "reread_below": (0.9, 0.0), "max_reread_tokens": (16440, 0)}


def test_gemma4_template_is_jeffans_wording_under_its_own_name():
    t, j = V.TEMPLATES["gemma4"], V.TEMPLATES["jeffan"]
    assert (t.name, j.name) == ("gemma4-code-v1", "jeffan-v1")
    assert {k: v for k, v in asdict(t).items() if k != "name"} == {k: v for k, v in asdict(j).items() if k != "name"}
    assert V.CODE_FAMILIES == ("jeffan", "gemma4")


def test_gemma4_never_rereads_even_when_unsure(fake_vllm):
    """The fake server returns logits 3,2,1 (top-1 0.665 < 0.9): Jeffan reads twice, gemma4 reads once."""
    be = V.VllmReadoutBackend("unused", family="gemma4", name="g", base_url=fake_vllm, tokenizer=FakeTok())
    it = be.encode("state", CHOICE)
    out = be.run([it])
    assert len(FakeVllm.seen) == 1 and be.rereads == 0 and FakeVllm.seen[0]["prompt"] == it.payload.ids
    assert FakeVllm.seen[0]["max_tokens"] == 1 and FakeVllm.seen[0]["allowed_token_ids"] == it.payload.letter_ids
    ref = [math.exp(v) for v in (3, 2, 1)]
    assert out[0] == pytest.approx([v / sum(ref) for v in ref])
    FakeVllm.seen.clear()
    be2 = V.VllmReadoutBackend("unused", family="jeffan", name="j", base_url=fake_vllm, tokenizer=FakeTok())
    be2.run([be2.encode("state", CHOICE)])
    assert len(FakeVllm.seen) == 2 and be2.rereads == 1
    be.close(), be2.close()


# ---------------------------------------------------------------------------------- parametrisation
def test_reread_policy_is_a_parameter_of_the_generic_family(fake_vllm):
    be = V.VllmReadoutBackend("unused", family="gemma4", name="g", base_url=fake_vllm, tokenizer=FakeTok(),
                              reread_below=0.9, max_reread_tokens=16440)
    it = be.encode("state", CHOICE)
    assert it.payload.reread_ids is not None and it.payload.reread_ids == enc("jeffan").encode("state", CHOICE).payload.reread_ids
    be.run([it])
    assert len(FakeVllm.seen) == 2 and be.rereads == 1
    be.close()


def test_per_type_temperatures_are_honoured():
    """A KnowLine-style per-type temperature (score levels / 0.6944) is a table entry, not code."""
    t = {"choice": 1.0, "score": 0.6944, "noul": 1.0}
    for fam in ("gemma4", "jeffan"):
        e = enc(fam, temperatures=t)
        assert [e.encode("s", q).payload.temperature for q in (CHOICE, SCORE, NOUL)] == [1.0, 0.6944, 1.0]
        assert [enc(fam).encode("s", q).payload.temperature for q in (CHOICE, SCORE, NOUL)] == [1.0, 1.0, 1.0]


def test_template_wording_is_a_parameter_of_the_renderer():
    t = replace(V.JEFFAN_TEMPLATE, name="x", system="SYS", closing="CLOSE", score_hint="HINT", empty_state="NONE",
                default_question="DQ", noul=(("false", "nope"), ("true", "yep")))
    tok = FakeTok()
    r = V.JeffanRenderer(tok, template=t)
    _, keys, one, two = r.render(None, {"type": "noul", "criteria": None})
    assert keys == ["false", "true"]
    assert tok.decode(one) == "<system>SYS</><user>State:\nNONE\n\nQuestion:\nDQ\n\nOptions:\nA: nope\nB: yep\n\nCLOSE</><model>"
    assert tok.decode(r.render("s", {"type": "score", "instructions": "Q", "criteria": ["a", "b"]})[2]).count("Q\nHINT") == 1
    assert tok.decode(two).count("State:\nNONE") == 2
    # the default renderer is untouched by the existence of other templates
    d = V.JeffanRenderer(tok)
    assert d.template is V.JEFFAN_TEMPLATE
    assert "<system>" + V.JEFFAN_SYSTEM in tok.decode(d.render("s", CHOICE)[2])


# ---------------------------------------------------------------------------------- presets
def test_gemma4_presets_are_jeffans_flags_except_the_context():
    assert set(V.GEMMA4_PRESETS) == set(V.JEFFAN_PRESETS) == {"bf16", "fp8-kv", "fp8-kv-colo", "fp8-kv-colo-bi"}
    assert V.DEFAULT_PRESET["gemma4"] == "bf16" and V.preset_for("gemma4").name == "bf16"     # s1m-supervisor 13 Nov 2026: bf16 default
    for n, p in V.GEMMA4_PRESETS.items():
        jp, ga, ja = V.JEFFAN_PRESETS[n], list(p.args), list(V.JEFFAN_PRESETS[n].args)
        i = ja.index("--max-model-len")
        assert ja[i + 1] == "16448" and ga[i + 1] == "8200"
        assert ga[:i + 1] + ga[i + 2:] == ja[:i + 1] + ja[i + 2:], n          # every other flag identical, same order
        assert p.env == jp.env and p.summary == jp.summary and not p.needs_checkpoint
        assert "measured 13 Nov 2026" in p.measured and "not measured yet" not in p.measured and p.gates
        assert ("NOT parity-verified" in p.measured) == (n != "bf16"), n          # FP8 presets are opt-in and labelled so
    a = V.vllm_argv(V.preset_for("gemma4", "fp8-kv-colo-bi"), "/m")
    assert a[a.index("--quantization") + 1] == "fp8" and a[a.index("--kv-cache-dtype") + 1] == "fp8"
    assert a[a.index("--gpu-memory-utilization") + 1] == "0.44" and a[a.index("--logprobs-mode") + 1] == "processed_logprobs"
    assert V.preset_for("gemma4", "fp8-kv-colo-bi").env == {"VLLM_BATCH_INVARIANT": "1"} and "--quantization" not in V.vllm_argv(V.preset_for("gemma4", "bf16"), "/m")
    with pytest.raises(ValueError):
        V.preset_for("gemma4", "nope")


def test_max_model_len_holds_the_prompt_cap():
    """First read cap 8,192 + the one generated token fits --max-model-len 8200 with the 8-token margin Jeffan keeps."""
    cfg = V.load_family_config("gemma4")
    assert int(V._G_MAX_MODEL_LEN) == cfg.max_prompt_tokens + 8 and cfg.max_prompt_tokens + 1 <= int(V._G_MAX_MODEL_LEN)
    assert int(V._J_BASE[V._J_BASE.index("--max-model-len") + 1]) == V.JEFFAN_DEFAULTS["max_reread_tokens"] + 8


def test_cli_prints_the_gemma4_command(capsys):
    V.main(["gemma4", "fp8-kv-colo-bi", "/model", "--port", "9"])
    out = capsys.readouterr().out
    assert "VLLM_BATCH_INVARIANT=1" in out and "vllm serve /model" in out and "--max-model-len 8200" in out and "--port 9" in out
    V.main(["gemma4", "/model"])
    assert "--max-model-len 8200" in capsys.readouterr().out


ADDED_BY_BRANCHES = ("gemma-4-31b-it", "qwen3.8-27b",
                     "jeffan-27b-1211", "cerno-27b-v1.1", "d3-ultra", "wemm-jev-27b",
                     "karpo-decision-31b",
                     "knowline-31b-gen1", "knowline-31b-gen1.5", "knowline-31b-gen2", "copernicus-31b",
                     "sieve-31b-v3", "onejev1.6g-31b",
                     "turion-jev-31b", "logits-sigma-1")


def test_other_families_are_untouched():
    assert set(V.PRESETS) == {"quyet", "rune", "blink", "jeffan", "gemma4", *V.KNOWLINE_FAMILIES}   # + the KnowLine-31B front ends (test_knowline_template.py)
    assert V.load_family_config("quyet").temperatures == {"choice": 1.3007, "score": 1.3159, "noul": 1.4957}
    assert V.load_family_config("rune").max_options == 64 and V.load_family_config("blink").max_options == 26
    # entries added by the template / native-setup branches are excluded: the pre-existing ones keep their order
    assert [e for e in registry.REGISTRY if e not in ADDED_BY_BRANCHES] == [
        "plumb-4b", "pplx-decider-v1.1-27b", "d3", "d3-turbo", "mammoth-1", "reax-1", "quyet-1.0-large", "jeffan-31b-1710",
        "rune-26b-a4b", "blink-v0.3-26b-a4b", "gutsy-0.8b", "plumb-4b-q8", "s1-llm-auto-router"]


# ---------------------------------------------------------------------------------- real tokenizer (skipped without the files)
@needs_tok
def test_real_tokenizer_codes_and_chat_prompt():
    tok = G.load_tokenizer(TOKDIR)
    e = enc("gemma4", tok)
    assert len(e.codes) == 255 and e.codes[:3] == ["A", "B", "C"] and e.codes[-1] == "IV"
    q = {"type": "choice", "instructions": "Pick one.", "criteria": {"x": "first", "y": None}}
    it = e.encode({"a": 1}, q)
    assert tok.decode(it.payload.ids) == (
        "<bos><|turn>system\n" + V.JEFFAN_SYSTEM + "<turn|>\n<|turn>user\nState:\n{\"a\": 1}\n\nQuestion:\nPick one.\n\nOptions:\nA: x: first\nB: y\n\n"
        + V.JEFFAN_CLOSING + "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>")
    assert it.payload.reread_ids is None and it.payload.letter_ids == e.letter_ids[:2]


@needs_tok
def test_real_tokenizer_gemma4_first_read_equals_the_jeffan_golden():
    """gemma4's first read == the first read pinned in the pre-change Jeffan golden, for every state x question of the golden."""
    gold = json.loads((FIX / "jeffan_31b_1710_golden_realtok.json").read_text())
    tok = G.load_tokenizer(TOKDIR)
    e = enc("gemma4", tok)
    checked = 0
    for r in gold["renders"]:
        if "error" in r:
            continue
        it = e.encode(G.STATES[r["state"]], G.QUESTIONS[r["case"]])
        assert G._sha(it.payload.ids) == r["ids_sha256"] and it.payload.letter_ids == r["letter_ids"], (r["state"], r["case"])
        assert it.payload.reread_ids is None
        checked += 1
    assert checked >= 80


@needs_tok
def test_real_tokenizer_every_code_stays_one_token_after_the_generation_prompt():
    tok = G.load_tokenizer(TOKDIR)
    r = V.JeffanRenderer(tok, template=V.GEMMA4_TEMPLATE)
    probe = V._chat(tok, [{"role": "user", "content": "Choose an option."}])
    ids = tok.encode(probe, add_special_tokens=False)
    assert len(set(r.code_ids)) == 255
    for c, i in zip(r.codes, r.code_ids):
        assert tok.encode(probe + c, add_special_tokens=False) == [*ids, i], c
