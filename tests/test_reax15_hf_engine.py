# SPDX-License-Identifier: MIT
"""This branch's upstream files equal the REAX 1.5 engine published on Hugging Face (kubetee/reax15-hf-engine.json),
except the files the KubeTEE commits change on purpose (kubetee/hf_engine.KUBETEE_CHANGED). Offline: the manifest is
written once from the Hub (`python kubetee/hf_engine.py write <revision>`) and reviewed with the pull request."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "kubetee") not in sys.path:
    sys.path.insert(0, str(ROOT / "kubetee"))

import hf_engine  # noqa: E402

DOCKERFILE_INPUTS = ("engine/", "reax14/", "reax13/fast_fp8_gemm.py", "reax13/autotune_guard.py",
                     "reax13/third_party/finegrained-fp8/", "LICENSE", "NOTICE", "LICENSES/", "upstream/d3/")


def _manifest():
    return json.loads(hf_engine.MANIFEST.read_text())


def test_manifest_pins_a_full_revision_of_the_model_repository():
    doc = _manifest()
    assert doc["repo"] == "decisionmodels/REAX-1.5" and doc["directory"] == "engine/"
    assert len(doc["revision"]) == 40 and int(doc["revision"], 16) >= 0
    assert len(doc["files"]) > 200
    for rec in doc["files"].values():
        assert len(rec["git_blob"]) == 40 and len(rec["sha256"]) == 64


def test_checkout_matches_the_hugging_face_engine():
    assert hf_engine.check() == []


def test_every_upstream_build_input_comes_from_the_hugging_face_engine():
    """Each upstream file the Dockerfile copies is in the manifest; anything else it copies is KubeTEE's own."""
    files = _manifest()["files"]
    added = set()
    for prefix in DOCKERFILE_INPUTS:
        here = [p.relative_to(ROOT).as_posix() for p in (ROOT / prefix).rglob("*") if p.is_file()] \
            if prefix.endswith("/") else [prefix]
        assert here, prefix
        added |= {p for p in here if p not in files and "__pycache__" not in p}
    assert added == {"engine/backends/karpo_kernels.py", "engine/req_profile.py", "reax14/kubetee_evidence.py",
                     "reax14/reax14-b200-kernels.json", "reax14/reax14-b200.json", "reax14/reax15-b200.json",
                     "reax14/reax15-b200-unfused.json",
                     "reax14/requirements-blackwell.txt"}, sorted(added)


def test_check_sees_a_changed_file(tmp_path):
    doc = _manifest()
    path, rec = next((p, r) for p, r in sorted(doc["files"].items()) if p not in hf_engine.KUBETEE_CHANGED)
    root = tmp_path / "tree"
    for p in doc["files"]:
        dst = root / p
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((ROOT / p).read_bytes())
    assert hf_engine.check(root, hf_engine.MANIFEST) == []
    (root / path).write_bytes((root / path).read_bytes() + b"\n")
    assert hf_engine.check(root, hf_engine.MANIFEST) == [
        f"{path}: differs from the Hugging Face engine and is not in KUBETEE_CHANGED"]


def test_git_blob_id_matches_git():
    assert hf_engine.git_blob_id(b"") == "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"      # git hash-object /dev/null
    assert hf_engine.git_blob_id(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"
