"""Backend API of the REAX multi-model decision server (engine/serve.py).

A *decision model* answers a structured question about a state with ONE forward pass and a readout over the answer
options at the last prompt position (no generation): probabilities = softmax(option logits / T).

The server tokenises in request threads (`encode`), packs queued items into batches and calls `run` from a single
scheduler thread, so a backend never needs its own locking.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass
class Encoded:
    payload: Any  # backend-specific, e.g. token ids (list[int]) or a prompt string
    n_tokens: int  # prompt length in model tokens (0 if unknown)
    n_options: int  # number of answer options
    aux: Any = None  # backend-specific extra, e.g. the state-block token count of d3-turbo or the marker row of reax-1
    temperature: float | None = None  # per-item readout temperature (d3-ultra: set per request); None = the model's own


class Backend(Protocol):
    name: str  # registry id, e.g. "plumb-4b"
    kind: str  # "native-gpu" | "vllm" | "gguf-cpu" | "onnx-cpu"
    max_input_tokens: int
    max_batch_tokens: int  # the scheduler packs encoded items up to this many tokens per run(); 0 = one item per run()

    def encode(self, state, question: dict) -> Encoded:
        """CPU work, thread-safe, called in request threads. Raises ValueError for bad or too long input."""

    def run(self, batch: list[Encoded]) -> list[list[float]]:
        """Option probabilities (sum 1, in the option order of `options(question)`) for each item.
        Called from ONE scheduler thread."""

    def options(self, question: dict) -> list[str]:
        """Option keys in model order."""

    # Optional: `encode_request(state, questions) -> RequestPlan` (see RequestLevel below) for setups whose prompt or
    # temperature depends on the whole request (d3-ultra's header-v1 list and per-request temperature, Cerno's read-twice
    # rule, multi-question blocks, option-order averaging).


@dataclass
class RequestPlan:
    """What a request-level backend makes of ONE request (the unified hook, see `RequestLevel` and engine/serve.py).

    items    scheduler items (any number >= 1; each one is packed and run like a per-question item, so `max_batch_tokens`,
             `max_batch_items` and the one-request-at-a-time setups apply to them unchanged)
    combine  combine(results) -> {qid: probabilities in the order of options(question)}; `results` are the outputs of
             `run` for `items`, in the order of `items` (a backend may return any per-item object from `run`, e.g. a dict
             of several questions' probabilities for a multi-question block)."""
    items: list
    combine: Any


class RequestLevel(Protocol):
    """Optional hook of a Backend: setups whose prompt is built per REQUEST, not per question (a multi-question block read
    in one prefill, two option orders averaged, several reads of the same question combined).

    def encode_request(self, state, questions: dict) -> RequestPlan:
        CPU work, thread-safe (called in a request thread or on the event loop like `encode`). Raises ValueError for bad
        or too long input (the server maps it to 400/422 exactly as for `encode`).

    Semantics (one for every setup): serve.py calls `encode_request` once per request INSTEAD of `encode` per question,
    submits every item of the plan to the one scheduler, awaits all of them, calls `combine` and shapes each question's
    probabilities with the route's usual answer shape. usage.input_tokens = sum of the items' n_tokens. A backend
    without `encode_request` keeps the per-question path unchanged (byte-identical answers). Image requests always use
    the per-question path. `max_batch_items` (optional int attribute) caps the items per run(); 1 = one item at a time."""

    def encode_request(self, state, questions: dict) -> RequestPlan: ...


def sidecar_answer(question: dict, keys: list[str], probs: list[float]) -> dict:
    """Answer shape of the s1 runtime sidecar (`POST /internal/v1/decide`)."""
    p = {k: float(v) for k, v in zip(keys, probs)}
    answer = {"type": question["type"], "probabilities": p, "confidence": max(p.values())}
    if question["type"] == "noul":
        answer["noul"] = p["true"]
    elif question["type"] == "choice":
        answer["choice"] = max(p, key=p.get)
    else:
        answer["score"] = sum(int(k) * v for k, v in p.items())
    return answer
