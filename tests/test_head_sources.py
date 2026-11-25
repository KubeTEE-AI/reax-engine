"""engine/head_files.py start_sources(): the start head files the engine does not bundle (what the preview runner fetches as REAX_HEAD_DIR)."""
import pytest

from engine import head_files as HF
from engine import setups as S


def test_karpo_sieve_onejev_pins_equal_their_contract_modules():
    from engine.backends import karpo_gemma as KG
    from engine.contracts import native_gemma as NGC
    karpo = {d["name"]: d for d in HF.start_sources("karpo-decision-31b")}
    assert {d["repo"] + "@" + d["revision"] for d in karpo.values()} == {KG.SOURCE_SPEC}
    assert {n: d["sha256"] for n, d in karpo.items()} == KG.SOURCE_SHA256
    (sieve,) = HF.start_sources("sieve-31b-v3")
    assert (sieve["name"], sieve["repo"] + "@" + sieve["revision"], sieve["sha256"]) == ("head.pt", NGC.SIEVE_SOURCE, NGC.SIEVE_HEAD_SHA256)
    (onejev,) = HF.start_sources("onejev1.6g-31b")
    assert (onejev["name"], onejev["repo"] + "@" + onejev["revision"], onejev["sha256"]) == (
        "decision_config.json", NGC.ONEJEV_SOURCE, NGC.ONEJEV_SPEC_SHA256)


def test_the_sources_setups_list_only_what_is_not_bundled():
    for rid in ("d3-ultra", "wemm-jev-27b"):
        (d,) = HF.start_sources(rid)
        assert d["name"] == "readout.safetensors" and d["sha256"] == HF.SOURCES[rid].sha256["readout.safetensors"]
        assert d["repo"] + "@" + d["revision"] == HF.SOURCES[rid].spec and len(d["revision"]) == 40
    for rid in ("knowline-31b-gen1", "knowline-31b-gen1.5", "knowline-31b-gen2", "turion-jev-31b", "logits-sigma-1", "jeffan-27b-1211",
                "cerno-27b-v1.1", "copernicus-31b", "gemma-4-31b-it", "no-such-id"):
        assert HF.start_sources(rid) == []                          # bundled in engine/head_sources, or no head file at all


def test_every_start_source_is_a_declared_head_file_of_its_setup():
    by_rid = {}
    for s in S.SETUPS.values():
        for rid in {s.registry_id, *(r for _, r in s.start_registry)}:
            if rid:
                by_rid[rid] = s
    for rid, s in by_rid.items():
        for d in HF.start_sources(rid):
            assert d["name"] in s.head_files, (rid, d["name"])
            assert len(d["sha256"]) == 64 and len(d["revision"]) == 40 and "/" in d["repo"]
