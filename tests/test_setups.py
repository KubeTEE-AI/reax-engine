"""engine/setups.py: RULES v2.4 4.2 setup mapping (pure function) against the frozen start list v2.4, and setup -> registry."""
import json
from pathlib import Path

import pytest

from engine import setups as S

LIST = json.loads((Path(__file__).resolve().parent / "fixtures" / "list-v2.4.json").read_text())
STARTS = {f"{m['repo']}@{m['revision']}": m for m in LIST["models"]}
HK = "5" + "A" * 47
GEMMA = "google/gemma-4-31B-it@842da3794eaa0b77d5f08bae87a17459d91ff475"
JEFFAN = "tattrongvu/Jeffan-31b-1710@cebfa86c2bed2b5c83b12e44de4374b20c87fd79"
KARPO = "MachinePulseAI/karpo-decision-31B@b8e6fd7463cea8662c556d6257955d7ef9c10d19"
SIEVE = "sthanika-ai/Sieve-31B-v3@8fcee858f7f20a50bfa3c8f984c22adb3cbb46a2"
QWEN = "Qwen/Qwen3.8-27B@37561816e66b5b9153b1b64c10968c18c1e6f4a0"
D3 = "vllm-sr/d3-ultra@37fee01926f3de396620e794201b074fb427ac2d"


def par(spec, share=None, kind="list", **kw):
    repo, rev = spec.split("@")
    p = {"kind": kind, "repo": repo, "revision": rev, **kw}
    if share is not None:
        p["share"] = share
    return p


def rec(*parents):
    return {"schema": "reax-lineage/2", "hotkey": HK, "parents": list(parents)}


def test_fixture_is_the_frozen_list():
    import hashlib
    raw = (Path(__file__).resolve().parent / "fixtures" / "list-v2.4.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "1b9f7030975b6fe939e08c6c09369fb9f4d9b471fd6222a59f1f7cbf68cd0d73"
    assert len(LIST["models"]) == 16


def test_every_listed_setup_is_known_with_its_family():
    listed = {m["setup"]: m["family"] for m in LIST["models"]}
    assert set(listed) == set(S.SETUPS)
    for sid, fam in listed.items():
        assert S.SETUPS[sid].family == fam, sid


def test_served_setups_are_exactly_the_vllm_ones():
    served = {m["setup"] for m in LIST["models"] if m["served"]}
    assert served == {"jeffan", "gemma4", "qwen38"}
    assert {s.id for s in S.SETUPS.values() if s.serve == "vllm"} == served
    assert all(s.one_at_a_time == (s.family == "qwen3.5-hybrid-27b") for s in S.SETUPS.values())


@pytest.mark.parametrize("spec", sorted(STARTS))
def test_fine_tune_of_each_start_gets_its_setup(spec):
    d = S.setup_for_entry(rec(par(spec, 1.0)), LIST)
    assert (d.setup, d.rule, d.via) == (STARTS[spec]["setup"], "fine-tune", spec)
    assert d.served is STARTS[spec]["served"]


def test_fine_tune_without_share_is_fine():
    assert S.setup_for_entry(rec(par(KARPO)), LIST).setup == "karpo"


def test_merge_largest_share_wins():
    d = S.setup_for_entry(rec(par(GEMMA, 0.3), par(KARPO, 0.5), par(SIEVE, 0.2)), LIST)
    assert (d.setup, d.rule, d.via, d.served) == ("karpo", "merge", KARPO, False)


def test_merge_tie_first_named_wins_and_order_decides():
    a = S.setup_for_entry(rec(par(SIEVE, 0.5), par(JEFFAN, 0.5)), LIST)
    b = S.setup_for_entry(rec(par(JEFFAN, 0.5), par(SIEVE, 0.5)), LIST)
    assert (a.setup, b.setup) == ("sieve", "jeffan")
    assert any("named first" in t for t in a.trace)


def test_merge_share_compared_as_declared():
    assert S.setup_for_entry(rec(par(SIEVE, 0.33), par(JEFFAN, 0.34), par(GEMMA, 0.33)), LIST).setup == "jeffan"


def test_merge_needs_numeric_shares():
    for bad in (None, "0.5", True, float("nan")):
        with pytest.raises(S.SetupError) as e:
            S.setup_for_entry(rec(par(SIEVE, 0.5), par(JEFFAN, bad) if bad is not None else par(JEFFAN)), LIST)
        assert e.value.code == "bad-share"


def test_from_scratch_gets_architecture_default():
    r = {"hotkey": HK, "from_scratch": True}
    assert S.setup_for_entry(r, LIST, architecture="gemma-4-31b").setup == "gemma4"
    assert S.setup_for_entry(r, LIST, architecture="qwen3.5-hybrid-27b").setup == "qwen38"
    for arch in (None, "llama-70b"):
        with pytest.raises(S.SetupError) as e:
            S.setup_for_entry(r, LIST, architecture=arch)
        assert e.value.code == "no-architecture-default"
    with pytest.raises(S.SetupError):
        S.setup_for_entry({"hotkey": HK, "from_scratch": True, "parents": [par(GEMMA, 1.0)]}, LIST, architecture="gemma-4-31b")


def test_record_without_parents_is_an_error():
    with pytest.raises(S.SetupError) as e:
        S.setup_for_entry({"hotkey": HK}, LIST)
    assert e.value.code == "no-parents"


def test_list_parent_must_match_revision():
    wrong = KARPO.split("@")[0] + "@" + "0" * 40
    with pytest.raises(S.SetupError) as e:
        S.setup_for_entry(rec(par(wrong, 1.0)), LIST)
    assert e.value.code == "not-a-start"
    with pytest.raises(S.SetupError) as e:
        S.setup_for_entry(rec({"kind": "list", "repo": "x", "revision": "abc", "share": 1.0}), LIST)
    assert e.value.code == "bad-parent"


def test_earlier_entry_known_or_pending():
    entry = par("someone/child@" + "1" * 40, 1.0, kind="entry", uid=42)
    assert S.setup_for_entry(rec(entry), LIST, known={"uid:42": "karpo"}).setup == "karpo"
    assert S.setup_for_entry(rec(entry), LIST, known={"someone/child@" + "1" * 40: "d3"}).setup == "d3"
    with pytest.raises(S.SetupPending):
        S.setup_for_entry(rec(entry), LIST)
    d = S.setup_for_entry(rec(entry, par(QWEN, 0.4)), LIST, known={"uid:42": "jeffan-27b"})
    assert (d.setup, d.via) == ("jeffan-27b", "uid:42")


def test_own_model_known_or_first_parent():
    own = par("me/mine@" + "2" * 40, 1.0, kind="own", parents=[par(D3), par(QWEN)])
    assert S.setup_for_entry(rec(own), LIST).setup == "d3"
    assert S.setup_for_entry(rec(own), LIST, known={"me/mine@" + "2" * 40: "cerno"}).setup == "cerno"
    nested = par("me/v2@" + "3" * 40, 1.0, kind="own", parents=[{"kind": "own", "repo": "me/mine", "revision": "2" * 40, "parents": [par(QWEN)]}])
    assert S.setup_for_entry(rec(nested), LIST).setup == "qwen38"
    with pytest.raises(S.SetupError) as e:
        S.setup_for_entry(rec(par("me/x@" + "4" * 40, 1.0, kind="own")), LIST)
    assert e.value.code == "own-without-parents"


def test_cli(tmp_path, capsys):
    r = tmp_path / "r.json"
    r.write_text(json.dumps(rec(par(SIEVE, 0.6), par(KARPO, 0.4))))
    lp = Path(__file__).resolve().parent / "fixtures" / "list-v2.4.json"
    assert S.main([str(r), str(lp)]) == 0
    assert json.loads(capsys.readouterr().out)["setup"] == "sieve"
    r.write_text(json.dumps(rec(par("a/b@" + "5" * 40, 1.0, kind="entry", uid=1))))
    assert S.main([str(r), str(lp)]) == 3


@pytest.mark.parametrize("sid", sorted(S.SETUPS))
def test_every_setup_resolves_in_the_registry(sid):
    """Every setup names the registry id that serves it, and that registry entry is pinned to a listed model of the setup.
    A setup whose branch is not merged into this tree is SKIPPED with reason 'pending-merge' (integrate.sh fails the
    integration while any such skip is left). The explicit id matters: setup `d3` (vllm-sr/d3-ultra) is NOT registry `d3`
    (vllm-sr/d3@225be8b)."""
    from engine import registry
    s = S.SETUPS[sid]
    if s.registry_id is None:
        pytest.skip(f"pending-merge: setup {sid} arrives with {s.source}")
    spec = registry.get(s.registry_id)
    listed = {k for k, m in STARTS.items() if m["setup"] == sid}
    assert f"{spec.hf_repo}@{spec.revision}" in listed, (sid, spec.hf_repo, spec.revision)
    # "reax": the REAX engine server serves it, with a native torch backend or an engine-managed vLLM behind its own
    # front end (knowline, turion, sigma: backend_kind "vllm")
    want = {"vllm": {"vllm"}, "reax": {"native-gpu", "vllm"}}[s.serve]
    if sid == "qwen38":
        want = {"native-gpu", "vllm"}          # the engine serves qwen38 natively; the preview kit keeps its own vLLM path
    assert spec.backend_kind in want, (sid, spec.backend_kind)
    assert S.registry_spec(sid) is spec
    for start, rid in s.start_registry:      # per-start front ends: every mapped id is pinned to exactly that listed start
        assert start in listed, (sid, start)
        sp = registry.get(rid)
        assert f"{sp.hf_repo}@{sp.revision}" == start, (sid, start, rid)
        assert S.registry_spec(sid, start) is sp
    if s.start_registry:
        assert {st for st, _ in s.start_registry} == listed   # no listed start of the setup left without its own id


def test_registry_d3_is_not_setup_d3():
    from engine import registry
    old = registry.get("d3")
    assert f"{old.hf_repo}@{old.revision}" not in {k for k, m in STARTS.items() if m["setup"] == "d3"}
    assert S.SETUPS["d3"].registry_id != "d3"


# ------------------------------------------------------------------------------------------------ head files / transformers pin
def test_declared_head_files_are_the_ones_the_backends_read():
    """Setup.head_files (what the preview runner stages) agrees with engine/head_files.py: the nine SOURCES setups declare exactly the
    files of their pinned source, copernicus reads none, karpo / sieve / onejev keep their own (contract modules) names."""
    from engine import head_files as HF
    for s in S.SETUPS.values():
        if s.serve != "reax":
            assert s.head_files == (), s.id
            continue
        ids = {s.registry_id, *(rid for _, rid in s.start_registry)}
        for rid in ids:
            if rid in HF.SOURCES:
                assert tuple(sorted(HF.SOURCES[rid].sha256)) == tuple(sorted(s.head_files)), (s.id, rid)
        if s.registry_id in HF.NO_HEAD_FILES:
            assert s.head_files == (), s.id
    assert S.SETUPS["karpo"].head_files == ("readout.safetensors", "decision_config.json")
    assert S.SETUPS["sieve"].head_files == ("head.pt",)
    assert S.SETUPS["onejev"].head_files == ("decision_config.json",)
    assert S.SETUPS["copernicus"].head_files == ()


def test_the_qwen_natives_carry_their_parity_transformers_pin():
    pinned = {s.id for s in S.SETUPS.values() if s.transformers_pin}
    assert pinned == {"jeffan-27b", "cerno", "d3"} and {S.SETUPS[i].transformers_pin for i in pinned} == {"5.17.0"}
    assert all(S.SETUPS[i].family == "qwen3.5-hybrid-27b" and S.SETUPS[i].serve == "reax" for i in pinned)
