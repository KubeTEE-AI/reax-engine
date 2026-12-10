"""CPU tests of the reax14 HTTP response shape: usage, confidence and legend (reax14/serve.py).

The confidence values are checked against the worked examples of the public System One
confidence definition; the full responses are checked against the field checks LiteLLM's
decisions provider applies (vendored in tests/litellm_decisions_schema.py).
"""

from __future__ import annotations

import copy
import importlib.util
import math
from pathlib import Path

import pytest

from tests.litellm_decisions_schema import check_response

R14 = Path(__file__).resolve().parents[1] / "reax14"


def _load_serve():
    spec = importlib.util.spec_from_file_location("reax14_serve_shape", R14 / "serve.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


serve = _load_serve()

QUESTIONS = {
    "route": {"type": "choice", "instructions": "Where does it go?",
              "criteria": {"billing": "A billing question", "bug": "A bug report", "other": None}},
    "severity": {"type": "score", "instructions": "How severe is it?",
                 "criteria": ["Cosmetic", "Degraded, with a workaround", {"what": "Blocking", "examples": ["no login"]}]},
    "paid": {"type": "noul", "instructions": "Is the customer on a paid plan?"},
}

DISTS = {
    "route": {"billing": 0.05, "bug": 0.9, "other": 0.05},
    "severity": {"0": 0.0, "1": 0.52, "2": 0.48},
    "paid": {"false": 0.0012, "true": 0.9988},
}


def _answers():
    return {
        "route": {"type": "choice", "choice": "bug", "probabilities": dict(DISTS["route"])},
        "severity": {"type": "score", "score": 1.48, "probabilities": dict(DISTS["severity"])},
        "paid": {"type": "noul", "noul": DISTS["paid"]["true"]},
    }


def _diagnostics(tokens=None, status=None):
    tokens = tokens or {"utopia": 130, "karpo": 130, "d3u": 110}
    status = status or {}
    return {
        "coverage": "all",
        "parts": {name: {"status": status.get(name, "used"), "tokens": n, "tta": False, "reads": 1, "pack": "serve"}
                  for name, n in tokens.items()},
        "weights_used": {name: 1 / len(tokens) for name in tokens},
    }


class FakeEngine:
    def __init__(self, diagnostics=None):
        self.diagnostics = diagnostics or _diagnostics()

    def __call__(self, state, questions):
        return ({"model": "reax14", "answers": {qid: _answers()[qid] for qid in questions}},
                copy.deepcopy(self.diagnostics))


def infer(questions=QUESTIONS, diagnostics=None):
    return serve.EngineService(FakeEngine(diagnostics)).infer({"state": "ticket", "questions": questions})


# ------------------------------------------------------------------------------------------------ confidence
@pytest.mark.parametrize(("probabilities", "expected"), [
    ({"a": 0.75, "b": 0.25}, 0.5),                                   # the documented table: 2 options, top 0.75
    ({"a": 2 / 3, "b": 1 / 6, "c": 1 / 6}, 0.5),                     # 3 options, top 0.67
    ({"a": 0.6, "b": 0.3, "c": 0.1}, 0.4),                           # only the top probability counts
    ({"a": 0.6, "b": 0.2, "c": 0.2}, 0.4),
    ({"a": 0.5, "b": 0.5}, 0.0),                                     # even split
    ({"a": 1.0, "b": 0.0, "c": 0.0}, 1.0),                           # certain
])
def test_choice_confidence_follows_the_published_formula(probabilities, expected):
    assert serve.choice_confidence(probabilities) == pytest.approx(expected)


def test_choice_confidence_with_ten_options():
    probabilities = {str(i): 0.05 for i in range(10)}
    probabilities["0"] = 0.55
    assert serve.choice_confidence(probabilities) == pytest.approx(0.5)


@pytest.mark.parametrize(("probabilities", "expected"), [
    ([0.0, 0.52, 0.48], 0.28),                                       # the documented bug_severity example
    ([0.0, 0.5, 0.5], 0.25),                                         # torn between neighbours
    ([0.5, 0.0, 0.5], 0.0),                                          # torn between ends
    ([0.0, 0.87, 0.13], 0.805),
    ([0.0, 0.0, 0.0, 1.0], 1.0),
    ([1 / 3, 1 / 3, 1 / 3], 0.0),                                    # floored at 0
])
def test_score_confidence_follows_the_published_formula(probabilities, expected):
    keyed = {str(i): p for i, p in enumerate(probabilities)}
    assert serve.score_confidence(keyed) == pytest.approx(expected, abs=1e-9)


def test_confidence_stays_in_range_for_rounding_noise():
    assert serve.choice_confidence({"a": 0.5 - 1e-17, "b": 0.5 + 1e-17}) >= 0.0
    assert 0.0 <= serve.score_confidence({"0": 1.0 + 1e-16, "1": 0.0}) <= 1.0


# ------------------------------------------------------------------------------------------------ the response
def test_each_question_type_passes_the_litellm_decisions_checks():
    out = infer()
    check_response(out, QUESTIONS)


@pytest.mark.parametrize("qid", list(QUESTIONS))
def test_a_request_with_one_question_type_passes_the_litellm_decisions_checks(qid):
    questions = {qid: QUESTIONS[qid]}
    check_response(infer(questions), questions)


def test_the_old_response_fails_the_litellm_decisions_checks():
    """Without this change: no confidence and no legend, which the proxy rejects."""
    old = {"model": "reax14", "answers": _answers(), "usage": None}
    with pytest.raises(AssertionError, match="no confidence"):
        check_response(old, QUESTIONS)
    old["answers"]["route"]["confidence"] = 0.85
    old["answers"]["severity"]["confidence"] = 0.28
    with pytest.raises(AssertionError, match="legend"):
        check_response(old, QUESTIONS)


def test_confidence_is_computed_from_the_answer_probabilities():
    answers = infer()["answers"]
    assert answers["route"]["confidence"] == pytest.approx((0.9 - 1 / 3) / (1 - 1 / 3))
    assert answers["severity"]["confidence"] == pytest.approx(1 - 0.48 / (2 / 3))
    assert answers["route"]["confidence"] == serve.choice_confidence(answers["route"]["probabilities"])
    assert answers["severity"]["confidence"] == serve.score_confidence(answers["severity"]["probabilities"])


def test_the_legend_is_the_request_criteria_by_level():
    legend = infer()["answers"]["severity"]["legend"]
    assert legend == {"0": "Cosmetic", "1": "Degraded, with a workaround",
                      "2": {"what": "Blocking", "examples": ["no login"]}}


def test_existing_fields_are_unchanged():
    out = infer()
    route, severity, paid = (out["answers"][k] for k in ("route", "severity", "paid"))
    assert (route["choice"], route["probabilities"]) == ("bug", DISTS["route"])
    assert (severity["score"], severity["probabilities"]) == (1.48, DISTS["severity"])
    assert paid == {"type": "noul", "noul": 0.9988, "probabilities": {"false": 1 - 0.9988, "true": 0.9988}}
    assert "confidence" not in paid and "legend" not in route
    assert out["provenance"]["coverage"] == "all"
    assert out["provenance"]["parts"]["utopia"] == {"status": "used", "tokens": 130, "tta": False, "reads": 1}


# ------------------------------------------------------------------------------------------------ usage
def test_usage_is_the_largest_token_count_among_the_parts_used():
    out = infer(diagnostics=_diagnostics({"utopia": 130, "karpo": 141, "d3u": 110}))
    assert out["usage"] == {"input_tokens": 141, "output_tokens": 0}
    assert out["usage"]["input_tokens"] == max(p["tokens"] for p in out["provenance"]["parts"].values())


def test_usage_leaves_out_parts_that_did_not_answer():
    diagnostics = _diagnostics({"utopia": 130, "karpo": 900, "d3u": 110}, status={"karpo": "skipped_by_gate"})
    assert infer(diagnostics=diagnostics)["usage"] == {"input_tokens": 130, "output_tokens": 0}
    diagnostics = {"coverage": "partial", "weights_used": {"d3u": 1.0},
                   "parts": {"karpo": {"status": "unsupported", "reason": "too long"},
                             "d3u": {"status": "used", "tokens": 4012, "tta": False, "reads": 1}}}
    assert infer(diagnostics=diagnostics)["usage"] == {"input_tokens": 4012, "output_tokens": 0}


def test_a_response_without_a_token_count_is_an_engine_error():
    diagnostics = {"coverage": "all", "parts": {"karpo": {"status": "used"}}, "weights_used": {"karpo": 1.0}}
    with pytest.raises(serve.ResponseError, match="token count"):
        infer(diagnostics=diagnostics)


def test_score_stays_the_expectation_of_its_probabilities():
    severity = infer()["answers"]["severity"]
    assert severity["score"] == pytest.approx(math.fsum(int(k) * p for k, p in severity["probabilities"].items()))
