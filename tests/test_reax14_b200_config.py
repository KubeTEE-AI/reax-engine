# SPDX-License-Identifier: MIT
"""reax14/reax14-b200.json must stay reax14-release.json with exactly one change: `triton_attention` off on the parts that
turn it on (karpo-decision's Triton kernel for the global layers runs on sm_120 GPUs only). Any other difference, or a
release-config change that is not carried over, fails here."""
from __future__ import annotations

import json
import sys
from pathlib import Path

R14 = Path(__file__).resolve().parents[1] / "reax14"
if str(R14) not in sys.path:
    sys.path.insert(0, str(R14))

import reax14_core as core  # noqa: E402  (torch-free)

RELEASE = R14 / "reax14-release.json"
B200 = R14 / "reax14-b200.json"


def _diff(a, b, path=()):
    """Every (path, a value, b value) where the two JSON trees differ; list items are matched by position."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for key in sorted(set(a) | set(b)):
            out += _diff(a.get(key, KeyError), b.get(key, KeyError), path + (key,))
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out += _diff(x, y, path + (i,))
        return out
    return [] if a == b and type(a) is type(b) else [(path, a, b)]


def test_b200_config_differs_only_in_triton_attention():
    release, b200 = json.loads(RELEASE.read_text()), json.loads(B200.read_text())
    turned_on = {p["name"] for p in release["parts"] if p.get("opts", {}).get("triton_attention") is True}
    assert turned_on == {"utopia", "karpo"}, turned_on  # the parts that set it in the release config
    names = [p["name"] for p in release["parts"]]
    expected = sorted((("parts", names.index(n), "opts", "triton_attention"), True, False) for n in turned_on)
    assert sorted(_diff(release, b200)) == expected


def test_b200_config_is_valid_and_has_no_triton_attention_left():
    cfg = core.validate_config(json.loads(B200.read_text()))
    assert not any(p.get("opts", {}).get("triton_attention") for p in cfg["parts"])


def test_diff_helper_sees_every_kind_of_change():
    base = {"a": [{"x": 1}], "b": True}
    assert _diff(base, {"a": [{"x": 1}], "b": True}) == []
    assert _diff(base, {"a": [{"x": 2}], "b": True}) == [(("a", 0, "x"), 1, 2)]
    assert _diff(base, {"a": [{"x": 1}], "b": 1}) == [(("b",), True, 1)]  # bool vs int is a change
    assert _diff(base, {"a": [{"x": 1}], "b": True, "c": 0}) == [(("c",), KeyError, 0)]
    assert _diff(base, {"a": [], "b": True}) == [(("a",), [{"x": 1}], [])]
