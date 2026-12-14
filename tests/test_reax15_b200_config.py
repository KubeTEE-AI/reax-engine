# SPDX-License-Identifier: MIT
"""reax14/reax15-b200.json must stay reax15-pf3-30-55-calnv4.json (the REAX 1.5 PF3 30/55 config) with exactly one
change: `triton_attention` off on the parts that turn it on (karpo-decision's Triton kernel for the global layers runs
on sm_120 GPUs only). Any other difference, or a change of the PF3 config that is not carried over, fails here.

The second half serves a three-stage per-field cascade of the same shape over HTTP with fake backends and checks the
response against the fields this fork adds (usage, confidence, legend) and the ones the cascade adds (field_parts,
per-part fields, coverage)."""
from __future__ import annotations

import importlib.util
import json
import sys
import threading
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
R14 = ROOT / "reax14"
for path in (str(ROOT), str(R14)):
    if path not in sys.path:
        sys.path.insert(0, path)

import reax14_core as core  # noqa: E402  (torch-free)
from tests.litellm_decisions_schema import check_response  # noqa: E402
from tests.test_reax14 import QS, FakeBackend, Reax14Engine, part  # noqa: E402  (test_reax14 stubs the kit first)
from tests.test_reax14_b200_config import _diff  # noqa: E402

PF3 = R14 / "reax15-pf3-30-55-calnv4.json"
B200 = R14 / "reax15-b200.json"
UNFUSED = R14 / "reax15-b200-unfused.json"


def test_b200_config_differs_only_in_triton_attention():
    pf3, b200 = json.loads(PF3.read_text()), json.loads(B200.read_text())
    turned_on = {p["name"] for p in pf3["parts"] if p.get("opts", {}).get("triton_attention") is True}
    assert turned_on == {"k78", "soup"}, turned_on  # the two NVFP4 31B stages
    names = [p["name"] for p in pf3["parts"]]
    expected = sorted((("parts", names.index(n), "opts", "triton_attention"), True, False) for n in turned_on)
    assert sorted(_diff(pf3, b200)) == expected


def test_b200_config_is_valid_and_keeps_the_cascade():
    cfg = core.validate_config(json.loads(B200.read_text()))
    assert not any(p.get("opts", {}).get("triton_attention") for p in cfg["parts"])
    assert [(p["name"], p["precision"]) for p in cfg["parts"]] == [("k78", "nvfp4"), ("soup", "nvfp4"), ("d3u", "fp8")]
    gate = cfg["gate"]
    assert gate["enabled"] is True and gate["per_field"] is True and gate["uncertainty"] == "margin"
    assert gate["stages"] == [{"part": "k78", "tau": 0.3}, {"part": "soup", "tau": 0.55}, {"part": "d3u"}]
    # the NVFP4 options of the 1.5 config that do not depend on the GPU generation stay as released
    for p in cfg["parts"][:2]:
        assert p["opts"]["nvfp4_fused"] is True and p["opts"]["nvfp4_gelu_fused"] is False
    assert cfg["parts"][2]["max_item_tokens"] == 131072


def test_unfused_fallback_differs_only_in_nvfp4_fused():
    """reax15-b200-unfused.json is the B200 config with the shared NVFP4 activation quantization off on k78 and soup:
    the fallback if the Decision Index gate on a B200 shows the fused path differs from the unfused one."""
    b200, unfused = json.loads(B200.read_text()), json.loads(UNFUSED.read_text())
    names = [p["name"] for p in b200["parts"]]
    expected = sorted((("parts", names.index(n), "opts", "nvfp4_fused"), True, False) for n in ("k78", "soup"))
    assert sorted(_diff(b200, unfused)) == expected
    core.validate_config(unfused)


class TestCascadeResponse(unittest.TestCase):
    """POST /v1/systemone through a k78 -> soup -> d3u per-field cascade (fake backends)."""

    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("reax15_serve", R14 / "serve.py")
        serve = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(serve)
        gate = json.loads(B200.read_text())["gate"]
        gate["stages"][0]["tau"] = gate["stages"][1]["tau"] = 0.0     # tau <= 0: every field goes on to the next stage
        parts = [part("k78", FakeBackend(seed=1, max_input_tokens=200), weight=1.0),
                 part("soup", FakeBackend(seed=2, max_input_tokens=200), weight=1.0),
                 part("d3u", FakeBackend(seed=3, max_input_tokens=100_000), weight=1.0)]
        cls.engine = Reax14Engine(config=str(B200), ensemble=core.Ensemble(parts, gate=gate))
        cls.server = serve.build_server(cls.engine, "127.0.0.1", 0)
        cls.port = cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def post(self, body):
        req = Request(f"http://127.0.0.1:{self.port}/v1/systemone", data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except HTTPError as e:
            return e.code, json.loads(e.read())

    def check(self, body):
        check_response(body, QS)
        prov = body["provenance"]
        used = [p["tokens"] for p in prov["parts"].values() if p["status"] == "used"]
        self.assertEqual(body["usage"], {"input_tokens": max(used), "output_tokens": 0})
        self.assertEqual(body["answers"]["c"]["legend"], {"0": "low", "1": "mid", "2": "high"})
        self.assertNotIn("confidence", body["answers"]["b"])
        self.assertEqual(set(prov["field_parts"]), set(QS))
        return prov

    def test_all_stages_answer(self):
        code, body = self.post({"state": "short", "questions": QS})
        self.assertEqual(code, 200, body)
        prov = self.check(body)
        self.assertEqual(prov["coverage"], "all")
        self.assertEqual({n: p["status"] for n, p in prov["parts"].items()}, {"k78": "used", "soup": "used", "d3u": "used"})
        self.assertEqual({n: p["fields"] for n, p in prov["parts"].items()}, {"k78": 3, "soup": 3, "d3u": 3})
        self.assertEqual(prov["field_parts"], {q: ["k78", "soup", "d3u"] for q in QS})
        self.assertEqual(prov["gate"]["per_field"], True)

    def test_long_request_is_answered_by_the_last_stage_alone(self):
        code, body = self.post({"state": "x" * 4000, "questions": QS})    # beyond the two 31B stages' window
        self.assertEqual(code, 200, body)
        prov = self.check(body)
        self.assertEqual(prov["coverage"], "partial")
        self.assertEqual({n: p["status"] for n, p in prov["parts"].items()},
                         {"k78": "unsupported", "soup": "unsupported", "d3u": "used"})
        self.assertEqual(prov["field_parts"], {q: ["d3u"] for q in QS})
        self.assertEqual(prov["weights_used"], {"d3u": 1.0})
