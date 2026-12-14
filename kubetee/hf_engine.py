# SPDX-License-Identifier: MIT
"""The REAX 1.5 engine as published on Hugging Face, pinned: source of truth for the upstream files of this branch.

REAX ships the 1.5 engine as the ``engine/`` directory of the model repository ``decisionmodels/REAX-1.5``. This branch
starts from the GitHub commit that directory was cut from; ``kubetee/reax15-hf-engine.json`` records, for one model
repository revision, every file of that directory with its git blob id (the Hub's own ``oid``) and its sha256.

    python kubetee/hf_engine.py write <revision>   # fetch the Hub tree and files (network), write the manifest
    python kubetee/hf_engine.py check              # offline: compare this checkout with the manifest

``check`` passes when every manifest file that KubeTEE does not change is byte-identical here, and the files KubeTEE
does change are exactly ``KUBETEE_CHANGED``. Files KubeTEE adds are not in the manifest. Standard library only.
"""
from __future__ import annotations

import hashlib
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "kubetee" / "reax15-hf-engine.json"
REPO = "decisionmodels/REAX-1.5"
PREFIX = "engine/"
HUB = "https://huggingface.co"

# Upstream files this branch changes on purpose (the KubeTEE commits); every other manifest file must be identical.
KUBETEE_CHANGED = frozenset({
    "engine/backends/karpo_packed.py",
    "engine/backends/qwen35.py",
    "engine/pplx_engine.py",
    "reax14/Dockerfile",
    "reax14/README.md",
    "reax14/SHA256SUMS",
    "reax14/reax14_core.py",
    "reax14/reax14_engine.py",
    "reax14/reax14_parts.py",
    "reax14/serve.py",
    "tests/test_reax14.py",
})


def git_blob_id(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "kubetee-hf-engine/1"})
    with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310 (fixed https host)
        return r.read()


def write(revision: str) -> dict:
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise SystemExit("revision must be a full 40-hex commit id")
    limit = 1000                                   # the Hub's largest page; one page must hold the whole directory
    tree = json.loads(_get(f"{HUB}/api/models/{REPO}/tree/{revision}/{PREFIX.rstrip('/')}?recursive=true&limit={limit}"))
    if len(tree) >= limit:
        raise SystemExit(f"the engine directory has {limit} or more entries: paging is not implemented")
    files = {}
    for e in sorted((e for e in tree if e["type"] == "file"), key=lambda e: e["path"]):
        if e.get("lfs"):
            raise SystemExit(f"{e['path']}: LFS file in the engine directory, not expected")
        data = _get(f"{HUB}/{REPO}/resolve/{revision}/{urllib.parse.quote(e['path'])}")
        if git_blob_id(data) != e["oid"]:
            raise SystemExit(f"{e['path']}: downloaded bytes do not match the Hub's blob id {e['oid']}")
        files[e["path"][len(PREFIX):]] = {"git_blob": e["oid"], "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
    doc = {"repo": REPO, "revision": revision, "directory": PREFIX, "files": files}
    body = json.dumps(doc, indent=1, sort_keys=True) + "\n"
    MANIFEST.write_text(body)
    return doc


def check(root: Path = ROOT, manifest: Path = MANIFEST) -> list[str]:
    """Problems found (empty = the checkout matches the pinned Hugging Face engine, apart from KUBETEE_CHANGED)."""
    doc = json.loads(manifest.read_text())
    problems, changed = [], set()
    for path, rec in doc["files"].items():
        f = root / path
        if not f.is_file():
            problems.append(f"{path}: in the Hugging Face engine, missing here")
            continue
        if hashlib.sha256(f.read_bytes()).hexdigest() != rec["sha256"]:
            changed.add(path)
    for path in sorted(changed - KUBETEE_CHANGED):
        problems.append(f"{path}: differs from the Hugging Face engine and is not in KUBETEE_CHANGED")
    for path in sorted(KUBETEE_CHANGED - changed):
        problems.append(f"{path}: listed in KUBETEE_CHANGED but identical to (or absent from) the Hugging Face engine")
    return problems


def main(argv: list[str]) -> int:
    if argv[:1] == ["write"] and len(argv) == 2:
        doc = write(argv[1])
        print(f"{len(doc['files'])} files, {doc['repo']}@{doc['revision']}")
        return 0
    if argv == ["check"]:
        problems = check()
        print("\n".join(problems) or "ok: matches the pinned Hugging Face engine")
        return 1 if problems else 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
