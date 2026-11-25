"""bench/gemma4_reference.py (the readout restated without engine code), bench/gemma4_parity_summary.py and the dry run of
bench/gemma4_parity.sh. CPU only, no weights, no network."""
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from bench import gemma4_parity_summary as S
from bench import gemma4_reference as R
from engine.backends import vllm_readout as V
from tests import jeffan_golden as G
from tests.fake_tok import FakeTok

ROOT = Path(__file__).resolve().parent.parent
TOKDIR = os.environ.get("GEMMA4_TOKENIZER_DIR")


def _engine():
    return V.ReadoutEncoder(FakeTok(), V.load_family_config("gemma4"))


@pytest.mark.parametrize("state", list(G.STATES.values()), ids=list(G.STATES))
@pytest.mark.parametrize("qname", [q for q in G.QUESTIONS if q != "many_choice_26"])
def test_reference_renderer_equals_engine_renderer(state, qname):
    tok, q = FakeTok(), G.QUESTIONS[qname]
    assert R.render_ids(tok, state, q) == _engine().encode(state, q).payload.ids


def test_reference_codes_and_answers_equal_the_engine():
    tok, e = FakeTok(), _engine()
    codes, ids = R.option_codes(tok)
    assert codes == e.codes and ids == e.letter_ids and len(codes) == 26     # the stand-in tokenizer has no two-letter code
    for q in (G.QUESTIONS["choice_desc"], G.QUESTIONS["score"], G.QUESTIONS["noul_both"]):
        n = len(R.options(q)[1])
        probs = [(i + 1) / (n * (n + 1) / 2) for i in range(n)]
        assert R.answer(q, probs) == e.answer(q, probs)
        assert R.options(q)[1] == e.options(q)


def test_reference_wording_is_the_engines_wording():
    t = V.GEMMA4_TEMPLATE
    assert (R.SYSTEM, R.CLOSING, R.SCORE_HINT, tuple(R.NOUL_FALLBACK.items())) == (t.system, t.closing, t.score_hint, t.noul)
    assert R.MAX_CODES == V.GEMMA4_DEFAULTS["max_options"] and R.PROMPT_CAP == V.GEMMA4_DEFAULTS["max_prompt_tokens"]


def test_reference_refuses_too_many_options():
    with pytest.raises(ValueError, match="too many options"):
        R.render_ids(FakeTok(), "s", {"type": "choice", "criteria": {f"k{i}": None for i in range(27)}})


@pytest.mark.skipif(not TOKDIR, reason="set GEMMA4_TOKENIZER_DIR")
def test_reference_renderer_on_the_real_tokenizer_matches_the_jeffan_golden():
    tok = G.load_tokenizer(TOKDIR)
    gold = json.loads((ROOT / "tests/fixtures/jeffan_31b_1710_golden_realtok.json").read_text())
    codes, _ = R.option_codes(tok)
    assert len(codes) == 255
    n = 0
    for r in gold["renders"]:
        if "error" not in r:
            assert G._sha(R.render_ids(tok, G.STATES[r["state"]], G.QUESTIONS[r["case"]], codes)) == r["ids_sha256"]
            n += 1
    assert n >= 80


# ---------------------------------------------------------------------------------- summary gates
def _agreement(agree, max_dp, n=100, ci=(-1.0, 1.0)):
    return {"ref": {"answered": n, "unsupported": 0}, "cand": {"answered": n, "unsupported": 0},
            "paired": {"n": n, "top_choice_agreement": agree, "mean_abs_dp": 0.001, "max_abs_dp": max_dp, "frac_max_dp_gt_0.005": 0.1},
            "gold": {"accuracy_delta": {"delta_pp": 0.0, "ci95": list(ci)}, "gold_prob_delta": {"delta_pp": 0.0, "ci95": [0, 0]}}}


def _out(tmp_path, bf16=(0.995, 0.01), fp8=(0.98, 0.1), golden=500, jeffan=500):
    for arm, (a, m) in (("bf16", bf16), ("fp8-kv", fp8)):
        d = tmp_path / f"arm-{arm}"
        d.mkdir()
        (d / "agreement-p300-hf-vs-engine-c1.json").write_text(json.dumps(_agreement(a, m)))
        (d / "agreement-p300-engine-c8-vs-c1.json").write_text(json.dumps(_agreement(0.999, 0.01)))
    ok = {"n": 500, "identical": 500, "max_abs_diff": 0.0, "top_agreement": 1.0, "shape_mismatch": 0, "status_mismatch": 0}
    (tmp_path / "golden-run1-vs-run2.txt").write_text(json.dumps({**ok, "identical": golden}) + "\n")
    (tmp_path / "jeffan-base1-vs-base2.txt").write_text(json.dumps(ok) + "\n")
    (tmp_path / "jeffan-base-vs-branch.txt").write_text(json.dumps({**ok, "identical": jeffan}) + "\n")
    return tmp_path


def test_summary_passes_when_everything_is_within_the_gates(tmp_path):
    g = S.build(_out(tmp_path))["gates"]
    assert g["G2 HF reference vs engine bf16 (concurrency 1 vs batch 1)"] == "pass"
    assert g["G2 HF reference vs engine fp8-kv (concurrency 1 vs batch 1)"] == "pass"
    assert g["G3 gemma4 fp8-kv-colo-bi golden run1 == run2"] == "pass"
    assert g["G4 jeffan-31b-1710 goldens byte-identical (pre-change vs this change)"] == "pass"


@pytest.mark.parametrize("kw,gate", [
    ({"bf16": (0.980, 0.01)}, "G2 HF reference vs engine bf16 (concurrency 1 vs batch 1)"),
    ({"bf16": (0.995, 0.20)}, "G2 HF reference vs engine bf16 (concurrency 1 vs batch 1)"),
    ({"fp8": (0.95, 0.1)}, "G2 HF reference vs engine fp8-kv (concurrency 1 vs batch 1)"),
    ({"golden": 499}, "G3 gemma4 fp8-kv-colo-bi golden run1 == run2"),
    ({"jeffan": 499}, "G4 jeffan-31b-1710 goldens byte-identical (pre-change vs this change)")])
def test_summary_fails_outside_the_gates(tmp_path, kw, gate):
    assert S.build(_out(tmp_path, **kw))["gates"][gate] == "FAIL"


def test_summary_missing_inputs_are_not_run_never_pass(tmp_path):
    g = S.build(tmp_path)["gates"]
    assert set(g.values()) == {"not run"} and len(g) == 3


def test_summary_accuracy_delta_outside_zero_fails(tmp_path):
    out = _out(tmp_path)
    (out / "arm-bf16" / "agreement-p300-hf-vs-engine-c1.json").write_text(json.dumps(_agreement(0.999, 0.001, ci=(0.5, 2.0))))
    assert S.build(out)["gates"]["G2 HF reference vs engine bf16 (concurrency 1 vs batch 1)"] == "FAIL"


# ---------------------------------------------------------------------------------- the pod driver, dry run
def _dry(tmp_path, *args, **env):
    e = {**os.environ, "DRY_RUN": "1", "WORK": str(tmp_path / "w"), "DATA_P300": "/d/p300", "DATA_PUB231": "/d/pub", **env}
    return subprocess.run(["bash", str(ROOT / "bench/gemma4_parity.sh"), *args], capture_output=True, text=True, env=e, timeout=60)


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash")
def test_parity_driver_dry_run_prints_the_whole_plan(tmp_path):
    r = _dry(tmp_path, "all", BASE_ROOT="/work/base", RESTART="1")
    assert r.returncode == 0, r.stderr
    out = r.stdout
    for needle in ("bench.gemma4_reference render-check", "bench.gemma4_reference hf-run", "vllm_readout gemma4 bf16", "vllm_readout gemma4 fp8-kv ",
                   "vllm_readout gemma4 fp8-kv-colo-bi", "vllm_readout jeffan fp8-kv-colo-bi", "--model gemma4-code-v1", "--model jeffan-31b-1710",
                   "--workers 1", "--workers 8", "decide_dump.py compare", "bench.gemma4_parity_summary", "sha256sum --check --strict",
                   "gemma-4-31b-it-842da379.sha256", "jeffan-31b-1710-cebfa86c.sha256", "PYTHONPATH=/work/base", "--limit 0"):
        assert needle in out, needle
    assert out.count("hf-run") == 2 and "--set di" not in out            # the optional DI set is off by default
    assert "--opt max_input_tokens=8192 --opt max_options=255" in out     # jeffan's production_opts


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash")
def test_parity_driver_di_is_opt_in_and_jeffan_golden_needs_base_root(tmp_path):
    r = _dry(tmp_path, "hf-ref", RUN_DI="1", DATA_DI="/d/di")
    assert r.returncode == 0 and "--set di --data-dir /d/di --limit 1000" in r.stdout
    r = _dry(tmp_path, "jeffan-golden")
    assert r.returncode == 2 and "BASE_ROOT" in r.stdout
    assert _dry(tmp_path, "nope").returncode == 2


def test_manifests_match_the_registry_pins_and_the_driver():
    for mid, man in (("gemma-4-31b-it", "gemma-4-31b-it-842da379"), ("jeffan-31b-1710", "jeffan-31b-1710-cebfa86c")):
        from engine import registry
        spec = registry.get(mid)
        assert man.endswith(spec.revision[:8])
        names = [l.split(None, 1)[1].strip() for l in (ROOT / f"manifests/{man}.sha256").read_text().splitlines()]
        assert "tokenizer.json" in names and "model-00001-of-00002.safetensors" in names and names == sorted(names)
        assert all(len(l.split()[0]) == 64 for l in (ROOT / f"manifests/{man}.sha256").read_text().splitlines())
        assert spec.revision in (ROOT / "bench/gemma4_parity.sh").read_text()
