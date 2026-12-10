"""The response checks LiteLLM's decisions provider applies to a System One answer, vendored.

LiteLLM is not a dependency of this repository. This module restates, as plain Python, the field
checks of ``litellm/types/decisions.py`` (``DecisionsResponse`` and its answer and usage models) and
the parts of ``litellm/llms/base_llm/decisions/transformation.py`` that read the answers:

- a score ``legend`` given as a list is turned into ``{"0": ..., "1": ...}`` first;
- every score level the request asked about must have a probability under its index;
- a choice or score answer without ``confidence`` is rejected (HTTP 500 in the proxy).

``check_response`` raises ``AssertionError`` with the failing field path.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_json(value: Any) -> bool:
    """DecisionsJSON: str | Mapping[str, object] | Sequence[object]."""
    return isinstance(value, (str, Mapping)) or (isinstance(value, Sequence) and not isinstance(value, (bytes, str)))


def _probabilities(path: str, value: Any) -> Mapping[str, float]:
    assert isinstance(value, Mapping), f"{path}: must be an object"
    for key, p in value.items():
        assert isinstance(key, str), f"{path}: keys must be strings"
        assert _is_number(p), f"{path}.{key}: must be a number"
    return value


def _confidence(path: str, answer: Mapping[str, Any]) -> None:
    assert answer.get("confidence") is not None, f"{path}: a choice or score answer has no confidence"
    assert _is_number(answer["confidence"]), f"{path}.confidence: must be a number"


def _noul(path: str, answer: Mapping[str, Any]) -> None:
    assert _is_number(answer.get("noul")), f"{path}.noul: must be a number"


def _choice(path: str, answer: Mapping[str, Any], question: Mapping[str, Any]) -> None:
    assert isinstance(answer.get("choice"), str), f"{path}.choice: must be a string"
    _confidence(path, answer)
    probabilities = _probabilities(f"{path}.probabilities", answer.get("probabilities"))
    assert answer["choice"] in question["criteria"], f"{path}.choice: not one of the request's options"
    assert set(probabilities) <= set(question["criteria"]), f"{path}.probabilities: unknown option"


def _score(path: str, answer: Mapping[str, Any], question: Mapping[str, Any]) -> None:
    assert _is_number(answer.get("score")), f"{path}.score: must be a number"
    _confidence(path, answer)
    legend = answer.get("legend")
    if isinstance(legend, list):                       # transformation._normalize_answer
        assert all(isinstance(label, str) for label in legend), f"{path}.legend: list entries must be strings"
        legend = {str(index): label for index, label in enumerate(legend)}
    assert isinstance(legend, Mapping), f"{path}.legend: field required"
    for key, label in legend.items():
        assert isinstance(key, str) and _is_json(label), f"{path}.legend.{key}: must be JSON text, object or array"
    probabilities = _probabilities(f"{path}.probabilities", answer.get("probabilities"))
    for index in range(len(question["criteria"])):     # transformation._ir_score_answer
        assert str(index) in probabilities, f"{path}.probabilities.{index}: missing"


def _usage(value: Any) -> None:
    if value is None:
        return
    assert isinstance(value, Mapping), "usage: must be an object"
    for field in ("input_tokens", "output_tokens"):
        if field in value:
            assert isinstance(value[field], int) and not isinstance(value[field], bool), f"usage.{field}: must be an integer"


def check_response(payload: Any, questions: Mapping[str, Mapping[str, Any]]) -> None:
    assert isinstance(payload, Mapping), "response: must be an object"
    assert payload.get("model") is None or isinstance(payload["model"], str), "model: must be a string"
    answers = payload.get("answers")
    assert isinstance(answers, Mapping), "answers: field required"
    for qid, question in questions.items():
        answer = answers.get(qid)
        path = f"answers.{qid}"
        assert isinstance(answer, Mapping), f"{path}: missing"
        assert answer.get("type") == question["type"], f"{path}.type: does not match the question"
        {"noul": lambda: _noul(path, answer),
         "choice": lambda: _choice(path, answer, question),
         "score": lambda: _score(path, answer, question)}[question["type"]]()
    _usage(payload.get("usage"))
