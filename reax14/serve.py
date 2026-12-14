# SPDX-License-Identifier: MIT
"""HTTP adapter for Reax14Engine (derived from reax13/serve.py; same contract, model name reax14).

The parts are loaded once at process start. Each POST body is passed directly to
Reax14Engine(state, questions); this module validates and serializes the
JevBench/System One request and response contract and adds the request's coverage
provenance (which parts answered, refused or were gated, and the weights used).

Transport (optional, off by default): ``--ssl-certfile``/``--ssl-keyfile`` serve the
main listener over TLS 1.3 only; ``--ssl-ca-certs`` additionally requires every client
to present a certificate signed by that CA (the handshake fails without one). With a
client-certificate listener, ``--health-only-port`` opens a second, plain-HTTP listener
that answers only ``GET /healthz`` (same readiness as the main listener; 404 for any
other method or path), for probes that cannot present a certificate, and
``GET /kubetee/evidence`` is served on the main listener (``kubetee_evidence.py``).
Request handling of ``POST /v1/systemone`` is unchanged. Each listener serves a bounded
number of connections, and a connection must send its request headers within a deadline
(``MAIN_*`` / ``HEALTH_*`` below).

Timing (off by default): with ``REAX14_TIMINGS=1`` in the environment, each answered request also
writes one ``reax14-timing {json}`` line to stderr: the server's own time from a parsed body to
the finished response, the wait for the engine lock, the engine call, the engine's per-part
breakdown and the request's GPU peak memory. No request content is logged and the response body
is the same byte for byte. It separates the engine's time from the gateway's and the network's.

Profiling (off by default): with ``REAX14_PROFILE=1`` each answered request also writes one
``reax14-profile {json}`` line (engine/req_profile.py: per part, planning, each backend call's
sections, CUDA-graph replay or eager path, thread CPU time; ``seq`` joins it with the timing line),
and loading writes one ``reax14_profile_load`` record (guest CPUs and threads, scheduling, per-part
graphs and packing, a launch/sync/copy micro-benchmark). ``REAX14_PROFILE_TRACE_EVERY=N`` adds a
torch.profiler summary (CUDA API call counts) to every Nth request. Answers are unchanged.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import socket
import ssl
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
DEFAULT_MAX_BODY_BYTES = 16 * 1024 * 1024
# Connection limits (per listener). A connection must finish its TLS handshake and send its
# request line and headers within the request deadline, counted from accept; after that each
# socket read or write may wait at most the I/O timeout. Connections over the cap are closed
# at accept. The main listener and the health-only listener each have their own cap, so one
# cannot starve the other.
MAIN_MAX_CONNECTIONS = 128
MAIN_REQUEST_DEADLINE_S = 10.0
MAIN_IO_TIMEOUT_S = 30.0  # upstream 1.5 handler timeout
HEALTH_MAX_CONNECTIONS = 16
HEALTH_REQUEST_DEADLINE_S = 5.0
HEALTH_IO_TIMEOUT_S = 5.0
QUESTION_TYPES = {"choice", "noul", "score"}


class RequestError(ValueError):
    """A malformed or unsupported System One request."""


class ResponseError(RuntimeError):
    """The local engine did not satisfy the HTTP response contract."""


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant {value}")


def validate_request(payload: Any) -> tuple[Any, dict[str, dict[str, Any]]]:
    if not isinstance(payload, dict):
        raise RequestError("request body must be a JSON object")
    extra = set(payload) - {"state", "questions", "model"}
    if extra:
        raise RequestError("unsupported request field(s): " + ", ".join(sorted(extra)))
    model = payload.get("model")
    if model is not None and model != "reax14":
        raise RequestError("model must be 'reax14' when supplied")
    state = payload.get("state", "")
    questions = payload.get("questions")
    if not isinstance(questions, dict) or not questions:
        raise RequestError("questions must be a non-empty object keyed by question id")
    if len(questions) > 64:
        raise RequestError("one request supports at most 64 questions")

    for qid, question in questions.items():
        if not isinstance(qid, str) or not qid:
            raise RequestError("question ids must be non-empty strings")
        if not isinstance(question, dict):
            raise RequestError(f"question {qid!r} must be an object")
        kind = question.get("type")
        if not isinstance(kind, str) or kind not in QUESTION_TYPES:
            raise RequestError(f"question {qid!r} has unsupported type {kind!r}")
        criteria = question.get("criteria")
        if kind == "choice":
            if not isinstance(criteria, dict) or not 2 <= len(criteria) <= 255:
                raise RequestError(f"choice question {qid!r} needs 2..255 criteria")
        elif kind == "noul":
            if criteria is not None and not isinstance(criteria, dict):
                raise RequestError(f"noul question {qid!r} criteria must be an object when supplied")
        elif kind == "score":
            if not isinstance(criteria, list) or not 2 <= len(criteria) <= 10:
                raise RequestError(f"score question {qid!r} needs 2..10 ordered criteria")
    return state, questions


def _number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RequestError(f"{field} must be numeric")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise RequestError(f"{field} must be numeric") from exc
    if not math.isfinite(result) or not 0 <= result <= 1:
        raise RequestError(f"{field} must be finite and between 0 and 1")
    return result


def _distribution(answer: dict[str, Any], expected_keys: list[str], field: str) -> dict[str, float]:
    probabilities = answer.get("probabilities")
    if not isinstance(probabilities, dict) or set(probabilities) != set(expected_keys):
        raise RequestError(f"{field} must contain exactly the supplied option keys")
    result = {key: _number(probabilities[key], f"{field}.{key}") for key in expected_keys}
    if abs(math.fsum(result.values()) - 1.0) > 1e-9:
        raise RequestError(f"{field} must sum to 1")
    return result


def validate_response(questions: dict[str, dict[str, Any]], response: Any) -> dict[str, Any]:
    if not isinstance(response, dict) or response.get("model") != "reax14" or not isinstance(response.get("answers"), dict):
        raise RequestError("engine returned an invalid response object")
    answers = response["answers"]
    if set(answers) != set(questions):
        raise RequestError("engine response question ids do not match the request")

    for qid, question in questions.items():
        answer = answers[qid]
        if not isinstance(answer, dict) or answer.get("type") != question["type"]:
            raise RequestError(f"engine returned an invalid answer for question {qid!r}")
        kind = question["type"]
        if kind == "choice":
            keys = list(question["criteria"])
            probabilities = _distribution(answer, keys, f"answers.{qid}.probabilities")
            if answer.get("choice") not in question["criteria"]:
                raise RequestError(f"engine returned an unknown choice for question {qid!r}")
            if answer["choice"] != max(sorted(probabilities), key=probabilities.get):
                raise RequestError(f"engine choice for question {qid!r} does not match its probability argmax")
        elif kind == "noul":
            # Preserve the native scalar field and expose its normalized binary
            # distribution as well, so callers can consume every option uniformly.
            p_true = _number(answer.get("noul"), f"answers.{qid}.noul")
            answer["probabilities"] = {"false": 1.0 - p_true, "true": p_true}
        else:
            keys = [str(i) for i in range(len(question["criteria"]))]
            probabilities = _distribution(answer, keys, f"answers.{qid}.probabilities")
            expected_score = math.fsum(int(key) * probabilities[key] for key in keys)
            if isinstance(answer.get("score"), bool) or not isinstance(answer.get("score"), (int, float)):
                raise RequestError(f"answers.{qid}.score must be numeric")
            try:
                score = float(answer.get("score"))
            except (TypeError, ValueError, OverflowError) as exc:
                raise RequestError(f"answers.{qid}.score must be numeric") from exc
            if not math.isfinite(score) or abs(score - expected_score) > 1e-8:
                raise RequestError(f"answers.{qid}.score must equal the distribution expectation")
    return response


def choice_confidence(probabilities: dict[str, float]) -> float:
    """How far the top probability sits above an even split, 0 (even) to 1 (all on one option).

    The System One confidence statistic for a choice answer: (p_max - 1/n) / (1 - 1/n),
    computed from the answer's own ``probabilities`` and nothing else.
    """
    n = len(probabilities)
    even = 1.0 / n
    return min(1.0, max(0.0, (max(probabilities.values()) - even) / (1.0 - even)))


def score_confidence(probabilities: dict[str, float]) -> float:
    """1 minus the expected distance from the most likely level, relative to an even spread; floored at 0.

    The System One confidence statistic for a score answer, computed from the answer's own
    ``probabilities`` (keyed "0".."n-1"). The most likely level is the lowest one on a tie.
    """
    values = [probabilities[str(i)] for i in range(len(probabilities))]
    n = len(values)
    top = values.index(max(values))
    spread = math.fsum(p * abs(i - top) for i, p in enumerate(values))
    even_spread = math.fsum(abs(i - (n - 1) / 2) for i in range(n)) / n
    return min(1.0, max(0.0, 1.0 - spread / even_spread))


def add_answer_statistics(questions: dict[str, dict[str, Any]], response: dict[str, Any]) -> dict[str, Any]:
    """Add ``confidence`` to choice and score answers and ``legend`` to score answers.

    Every existing field stays as it is. Noul answers get no confidence: their ``noul``
    probability is already the statistic to read.
    """
    for qid, question in questions.items():
        answer = response["answers"][qid]
        if question["type"] == "choice":
            answer["confidence"] = choice_confidence(answer["probabilities"])
        elif question["type"] == "score":
            answer["confidence"] = score_confidence(answer["probabilities"])
            answer["legend"] = {str(i): level for i, level in enumerate(question["criteria"])}
    return response


def usage_of(diagnostics: Any) -> dict[str, int]:
    """Token usage for billing: ``input_tokens`` is the LARGEST token count among the parts that answered.

    Each part tokenizes the request with its own tokenizer and prompt layout, so the parts report
    different counts for the same input; the request is counted once, at the largest of them, not
    summed over parts. Parts that refused the request or were skipped by the gate are not counted.
    This number sets the price of a request. ``output_tokens`` is 0: the engine reads option
    probabilities and generates no text.
    """
    parts = diagnostics.get("parts", {}) if isinstance(diagnostics, dict) else {}
    used = [rec["tokens"] for rec in parts.values()
            if isinstance(rec, dict) and rec.get("status") == "used"
            and isinstance(rec.get("tokens"), int) and not isinstance(rec.get("tokens"), bool)]
    if not used:
        raise ResponseError("engine reported no token count for the parts that answered")
    return {"input_tokens": max(used), "output_tokens": 0}


def public_provenance(diagnostics: Any) -> dict[str, Any]:
    """Per-request coverage record for the HTTP response (prompt text and probabilities stay out)."""
    if not isinstance(diagnostics, dict):
        return {}
    parts = {name: {k: v for k, v in rec.items() if k in ("status", "reason", "tokens", "tta", "reads", "fields")}
             for name, rec in diagnostics.get("parts", {}).items()}
    out = {"coverage": diagnostics.get("coverage"), "parts": parts, "weights_used": diagnostics.get("weights_used")}
    if "gate" in diagnostics:
        out["gate"] = diagnostics["gate"]
    if "field_parts" in diagnostics:
        out["field_parts"] = diagnostics["field_parts"]
    return out


TIMINGS_ENV = "REAX14_TIMINGS"


def timing_record(diagnostics: Any, server_ms: float, lock_wait_ms: float, engine_ms: float) -> dict[str, Any]:
    """Per-request times in milliseconds (0.1 ms), with the engine's own breakdown: encode_ms (every part's prompt
    rendering and tokenization), <part>_ms (each part's forward, CUDA-synchronized; parts in different stream groups
    overlap), total_ms (planning, forwards and mix), and the GPU peak memory of the request."""
    rec: dict[str, Any] = {"server_ms": round(server_ms, 1), "lock_wait_ms": round(lock_wait_ms, 1),
                           "engine_ms": round(engine_ms, 1)}
    if isinstance(diagnostics, dict):
        for key, value in (diagnostics.get("timings_ms") or {}).items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                rec[key] = round(float(value), 1)
        for key in ("peak_allocated_bytes", "peak_reserved_bytes"):
            if isinstance(diagnostics.get(key), int):
                rec[key] = diagnostics[key]
        tokens = [r.get("tokens") for r in (diagnostics.get("parts") or {}).values() if isinstance(r, dict)]
        tokens = [t for t in tokens if isinstance(t, int) and not isinstance(t, bool)]
        if tokens:
            rec["max_part_tokens"] = max(tokens)
    return rec


class EngineService:
    def __init__(self, engine: Any, timings: bool | None = None):
        self.engine = engine
        self.lock = threading.Lock()
        self.timings = os.environ.get(TIMINGS_ENV) == "1" if timings is None else bool(timings)

    def infer(self, payload: Any) -> dict[str, Any]:
        t0 = time.perf_counter()
        state, questions = validate_request(payload)
        with self.lock:
            t_lock = time.perf_counter()
            response, diagnostics = self.engine(state, questions)
            t_engine = time.perf_counter()
        try:
            out = add_answer_statistics(questions, validate_response(questions, response))
        except RequestError as exc:
            raise ResponseError(str(exc)) from exc
        out["usage"] = usage_of(diagnostics)
        out["provenance"] = public_provenance(diagnostics)
        profile = diagnostics.get("profile") if isinstance(diagnostics, dict) else None
        if self.timings:
            rec = timing_record(diagnostics, 1000 * (time.perf_counter() - t0), 1000 * (t_lock - t0),
                                1000 * (t_engine - t_lock))
            if isinstance(profile, dict) and "seq" in profile:
                rec["seq"] = profile["seq"]
            sys.stderr.write("reax14-timing " + json.dumps(rec, separators=(",", ":")) + "\n")
            sys.stderr.flush()
        if isinstance(profile, dict):
            # REAX14_PROFILE=1 (engine/req_profile.py): clocks and counts only, no request content
            sys.stderr.write("reax14-profile " + json.dumps(profile, separators=(",", ":"), default=str) + "\n")
            sys.stderr.flush()
        return out


def tls_context(certfile: str, keyfile: str, ca_certs: str | None = None) -> ssl.SSLContext:
    """Server context: TLS 1.3 only; with ``ca_certs`` a client certificate is required."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.load_cert_chain(certfile, keyfile)
    if ca_certs:
        ctx.load_verify_locations(cafile=ca_certs)
        ctx.verify_mode = ssl.CERT_REQUIRED
    return ctx


class _ConnectionDeadlines:
    """Total deadlines for connections, enforced by one watcher thread per listener.

    A per-operation socket timeout does not bound a client that sends one byte at a
    time; at the deadline the watcher shuts the socket down, which ends any blocked
    read or handshake in the connection's thread.
    """

    POLL_S = 0.25

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._due: dict[socket.socket, float] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def arm(self, sock: socket.socket, seconds: float) -> None:
        with self._lock:
            self._due[sock] = time.monotonic() + seconds
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name="connection-deadlines", daemon=True)
                self._thread.start()

    def disarm(self, sock: socket.socket) -> bool:
        """Stop watching ``sock``; False if its deadline had already passed."""
        with self._lock:
            return self._due.pop(sock, None) is not None

    def close(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.wait(self.POLL_S):
            now = time.monotonic()
            with self._lock:
                expired = [sock for sock, due in self._due.items() if due <= now]
                for sock in expired:
                    del self._due[sock]
            for sock in expired:
                try:
                    # The plain socket's shutdown, also for an SSLSocket: it leaves the TLS
                    # object to the connection's own thread.
                    socket.socket.shutdown(sock, socket.SHUT_RDWR)
                except OSError:
                    pass


class _TLSThreadingServer(ThreadingHTTPServer):
    """ThreadingHTTPServer with optional TLS and bounded connections.

    The accepted socket is wrapped without a handshake, and the handshake runs in the
    request thread, so a slow or failing client never blocks the accept loop. A failed
    handshake (no client certificate, wrong CA, TLS < 1.3, plain HTTP) closes the
    connection before any request is read. At most ``max_connections`` connections are
    served at once (more are closed at accept), and each must complete the handshake and
    send its request headers within ``request_deadline_s``.
    """

    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 64
    ssl_context: ssl.SSLContext | None = None

    def __init__(self, address: tuple[str, int], handler: type[BaseHTTPRequestHandler],
                 max_connections: int, request_deadline_s: float):
        if max_connections < 1 or request_deadline_s <= 0:
            raise ValueError("max_connections and request_deadline_s must be positive")
        self.max_connections = max_connections
        self.request_deadline_s = request_deadline_s
        self._slots = threading.BoundedSemaphore(max_connections)
        self.deadlines = _ConnectionDeadlines()
        super().__init__(address, handler)

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._slots.acquire(blocking=False):
            self.shutdown_request(request)  # over the cap: closed at once
            return
        self.deadlines.arm(request, self.request_deadline_s)
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.deadlines.disarm(request)
            self._slots.release()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.deadlines.disarm(request)
            self._slots.release()

    def handle_error(self, request: Any, client_address: Any) -> None:
        # A client that drops, stalls past its deadline or fails TLS is routine here:
        # one line, no traceback.
        exc = sys.exc_info()[1]
        if isinstance(exc, OSError):
            sys.stderr.write(f"connection from {client_address[0]} closed: {type(exc).__name__}\n")
            return
        super().handle_error(request, client_address)

    def server_close(self) -> None:
        self.deadlines.close()
        super().server_close()

    def get_request(self) -> tuple[socket.socket, Any]:
        sock, addr = super().get_request()
        if self.ssl_context is None:
            return sock, addr
        try:
            return self.ssl_context.wrap_socket(sock, server_side=True, do_handshake_on_connect=False), addr
        except BaseException:
            sock.close()
            raise

    def finish_request(self, request: Any, client_address: Any) -> None:
        if isinstance(request, ssl.SSLSocket):
            request.settimeout(self.request_deadline_s)  # the watcher also bounds the total
            try:
                request.do_handshake()
            except (ssl.SSLError, OSError):
                return  # process_request_thread's shutdown_request closes the socket
            request.settimeout(None)
        super().finish_request(request, client_address)


class ReaxHTTPServer(_TLSThreadingServer):
    # Upstream 1.5: server_close() waits for requests in flight before the engine is closed. Each connection is
    # still bounded by its deadline and the per-read timeout, so the wait is bounded too.
    daemon_threads = False

    def __init__(self, address: tuple[str, int], service: EngineService, max_body_bytes: int,
                 ssl_context: ssl.SSLContext | None = None, evidence: Any = None,
                 max_connections: int = MAIN_MAX_CONNECTIONS,
                 request_deadline_s: float = MAIN_REQUEST_DEADLINE_S):
        self.ssl_context = ssl_context
        super().__init__(address, ReaxHandler, max_connections, request_deadline_s)
        self.service = service
        self.max_body_bytes = max_body_bytes
        # The KubeTEE evidence module, only on a client-certificate listener (else 404).
        self.evidence = evidence


def _health(engine: Any) -> tuple[HTTPStatus, dict[str, Any]]:
    alive = getattr(engine, "alive", None)
    if callable(alive) and not alive():
        return HTTPStatus.SERVICE_UNAVAILABLE, {"status": "unavailable", "model": "reax14", "mode": "reax14"}
    return HTTPStatus.OK, {"status": "ready", "model": "reax14", "mode": "reax14"}


_NOT_FOUND = {"error": {"code": "not_found", "message": "unknown endpoint"}}


class ReaxHandler(BaseHTTPRequestHandler):
    server_version = "reax14-http/1"
    sys_version = ""
    timeout = MAIN_IO_TIMEOUT_S  # per socket read/write once the request headers are in

    def parse_request(self) -> bool:
        ok = super().parse_request()
        # Headers are in: the connection's total deadline no longer applies. If it already
        # passed, the socket was shut down while they were read, so drop the request.
        if not self.server.deadlines.disarm(self.connection):
            self.close_connection = True
            return False
        return ok

    def log_message(self, fmt: str, *args: Any) -> None:
        # Keep request bodies and prompt/state values out of logs.
        super().log_message(fmt, *args)

    def _send_json(self, status: HTTPStatus, value: Any) -> None:
        try:
            data = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
        except (TypeError, ValueError):
            status = HTTPStatus.INTERNAL_SERVER_ERROR
            data = b'{"error":{"code":"internal_error","message":"response was not valid JSON"}}'
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        url = urlsplit(self.path)
        if url.path == "/healthz":
            self._send_json(*_health(self.server.service.engine))
            return
        evidence = getattr(self.server, "evidence", None)
        if evidence is not None and url.path == evidence.EVIDENCE_PATH:
            self._send_json(*evidence.handle_request(url.query))
            return
        self._send_json(HTTPStatus.NOT_FOUND, _NOT_FOUND)

    def do_POST(self) -> None:
        if urlsplit(self.path).path != "/v1/systemone":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": {"code": "not_found", "message": "unknown endpoint"}})
            return
        content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        if content_type != "application/json":
            self._send_json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": {"code": "content_type", "message": "Content-Type must be application/json"}})
            return
        length_text = self.headers.get("Content-Length")
        if length_text is None or not length_text.isascii() or not length_text.isdecimal():
            self._send_json(HTTPStatus.LENGTH_REQUIRED, {"error": {"code": "content_length", "message": "a valid Content-Length is required"}})
            return
        if len(length_text) > 9:
            self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": {"code": "body_too_large", "message": "request body exceeds the configured size limit"}})
            return
        length = int(length_text)
        if length > self.server.max_body_bytes:
            self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": {"code": "body_too_large", "message": "request body exceeds the configured size limit"}})
            return
        raw = self.rfile.read(length)
        if len(raw) != length:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"code": "incomplete_body", "message": "request body ended before Content-Length"}})
            return
        try:
            payload = json.loads(raw.decode("utf-8"), parse_constant=_reject_json_constant)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"code": "invalid_json", "message": str(exc)}})
            return
        try:
            response = self.server.service.infer(payload)
        except RequestError as exc:
            self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": {"code": "invalid_request", "message": str(exc)}})
            return
        except RuntimeError as exc:
            if type(exc).__name__ == "EngineUnavailable":
                self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": {"code": "engine_unavailable", "message": "native backend is not running"}})
                return
            self.log_error("inference failed (%s)", type(exc).__name__)
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": {"code": "inference_error", "message": "inference failed"}})
            return
        except ValueError as exc:
            # Reax14Engine uses Decision Index's Unsupported (a ValueError)
            # for native capacity/context refusals.
            if type(exc).__name__ == "Unsupported":
                self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": {"code": "unsupported", "message": str(exc)}})
                return
            self.log_error("inference failed (%s)", type(exc).__name__)
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": {"code": "inference_error", "message": "inference failed"}})
            return
        except Exception as exc:  # noqa: BLE001 - keep a failing request from stopping the server
            self.log_error("inference failed (%s)", type(exc).__name__)
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": {"code": "inference_error", "message": "inference failed"}})
            return
        self._send_json(HTTPStatus.OK, response)

    def do_PUT(self) -> None:
        self._method_not_allowed()

    def do_DELETE(self) -> None:
        self._method_not_allowed()

    def _method_not_allowed(self) -> None:
        self.send_response(HTTPStatus.METHOD_NOT_ALLOWED)
        self.send_header("Allow", "GET, POST")
        self.send_header("Content-Length", "0")
        self.end_headers()


class HealthOnlyHandler(ReaxHandler):
    """Plain-HTTP probe listener: ``GET /healthz`` only, 404 for every other method or path."""

    timeout = HEALTH_IO_TIMEOUT_S

    def do_GET(self) -> None:
        if urlsplit(self.path).path == "/healthz":
            self._send_json(*_health(self.server.engine))
            return
        self._send_json(HTTPStatus.NOT_FOUND, _NOT_FOUND)

    def _not_found(self) -> None:
        self._send_json(HTTPStatus.NOT_FOUND, _NOT_FOUND)

    do_POST = do_PUT = do_DELETE = _not_found

    def do_HEAD(self) -> None:
        self.send_response(HTTPStatus.NOT_FOUND)  # no body for HEAD
        self.send_header("Content-Length", "0")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

    def __getattr__(self, name: str) -> Any:
        # BaseHTTPRequestHandler dispatches to do_<METHOD> and answers 501 when it is
        # missing; on this listener every other method (HEAD, PATCH, OPTIONS, ...) is 404.
        if name.startswith("do_"):
            return self._not_found
        raise AttributeError(name)


class HealthOnlyHTTPServer(_TLSThreadingServer):
    def __init__(self, address: tuple[str, int], engine: Any,
                 max_connections: int = HEALTH_MAX_CONNECTIONS,
                 request_deadline_s: float = HEALTH_REQUEST_DEADLINE_S):
        super().__init__(address, HealthOnlyHandler, max_connections, request_deadline_s)
        self.engine = engine


def load_evidence_module() -> Any:
    """kubetee_evidence.py next to this file (stdlib only), imported once."""
    module = sys.modules.get("kubetee_evidence")
    if module is None:
        spec = importlib.util.spec_from_file_location("kubetee_evidence", ROOT / "kubetee_evidence.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules["kubetee_evidence"] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            del sys.modules["kubetee_evidence"]
            raise
    return module


def build_server(engine: Any, host: str = "0.0.0.0", port: int = 8080,
                 max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
                 ssl_certfile: str | None = None, ssl_keyfile: str | None = None,
                 ssl_ca_certs: str | None = None) -> ReaxHTTPServer:
    if not 0 < max_body_bytes <= 128 * 1024 * 1024:
        raise ValueError("max_body_bytes must be in 1..134217728")
    if bool(ssl_certfile) != bool(ssl_keyfile):
        raise ValueError("--ssl-certfile and --ssl-keyfile go together")
    if ssl_ca_certs and not ssl_certfile:
        raise ValueError("--ssl-ca-certs needs --ssl-certfile and --ssl-keyfile")
    ctx = tls_context(ssl_certfile, ssl_keyfile, ssl_ca_certs) if ssl_certfile else None
    evidence = None
    if ssl_ca_certs:  # served only on the client-certificate listener
        evidence = load_evidence_module()
        evidence.configure(ssl_certfile)
    return ReaxHTTPServer((host, port), EngineService(engine), max_body_bytes, ctx, evidence)


def build_health_server(engine: Any, host: str, port: int) -> HealthOnlyHTTPServer:
    return HealthOnlyHTTPServer((host, port), engine)


def _check_transport_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if bool(args.ssl_certfile) != bool(args.ssl_keyfile):
        parser.error("--ssl-certfile and --ssl-keyfile go together")
    if args.ssl_ca_certs and not args.ssl_certfile:
        parser.error("--ssl-ca-certs needs --ssl-certfile and --ssl-keyfile")
    if args.health_only_port is not None:
        if not 0 < args.health_only_port <= 65535:
            parser.error("--health-only-port must be between 1 and 65535")
        if args.health_only_port == args.port:
            parser.error("--health-only-port must differ from --port")
        if not args.ssl_ca_certs:
            parser.error("--health-only-port requires client certificates on the main listener "
                         "(--ssl-certfile, --ssl-keyfile and --ssl-ca-certs)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Serve the reax14 Engine API over HTTP.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--model", default=None, help="model root holding each part's directory (see reax14.json)")
    parser.add_argument("--config", default=str(ROOT / "reax14.json"))
    parser.add_argument("--max-body-bytes", type=int, default=DEFAULT_MAX_BODY_BYTES)
    parser.add_argument("--warmup-rows", default=None, help="optional JSONL rows for the extra warm-up (as the kit option)")
    parser.add_argument("--ssl-certfile", default=None, help="serve the main listener over TLS 1.3 with this certificate (PEM chain)")
    parser.add_argument("--ssl-keyfile", default=None, help="private key of --ssl-certfile (PEM)")
    parser.add_argument("--ssl-ca-certs", default=None,
                        help="CA bundle (PEM); every client must present a certificate it signed")
    parser.add_argument("--health-only-port", type=int, default=None,
                        help="plain-HTTP listener answering only GET /healthz (needs --ssl-ca-certs)")
    args = parser.parse_args(argv)
    _check_transport_args(parser, args)

    # Import only at startup so schema tests run on CPU without the GPU kit.
    from reax14_engine import Reax14Engine

    extra = {"warmup_rows": args.warmup_rows} if args.warmup_rows else {}
    engine = Reax14Engine(config=args.config, model=args.model, **extra)
    server = health = None
    try:
        engine.warmup()
        server = build_server(engine, args.host, args.port, args.max_body_bytes,
                              args.ssl_certfile, args.ssl_keyfile, args.ssl_ca_certs)
        if args.health_only_port is not None:
            health = build_health_server(engine, args.host, args.health_only_port)
    except BaseException:
        for listener in (server, health):
            if listener is not None:
                listener.server_close()
        engine.close()
        raise
    host, port = server.server_address[:2]
    scheme = "https" if args.ssl_certfile else "http"
    print(f"reax14 ready at {scheme}://{host}:{port}/v1/systemone; health {scheme}://{host}:{port}/healthz", flush=True)
    if health is not None:
        hhost, hport = health.server_address[:2]
        print(f"reax14 health-only listener at http://{hhost}:{hport}/healthz", flush=True)
        # Same process lifetime as the main listener: it stops when the main one stops.
        threading.Thread(target=health.serve_forever, name="health-only", daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if health is not None:
            health.shutdown()
            health.server_close()
        server.server_close()
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
