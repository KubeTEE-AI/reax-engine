# SPDX-License-Identifier: MIT
"""CPU tests of reax14/serve.py's optional transport: TLS 1.3 on the main listener, a required client certificate when
a CA is given, the plain-HTTP health-only listener, and the KubeTEE evidence route on the client-certificate listener.
Certificates come from the openssl CLI; the engine is a fake; the attestation agent is a loopback fake."""
from __future__ import annotations

import base64
import hashlib
import http.client
import importlib.util
import json
import socket
import ssl
import subprocess
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

R14 = Path(__file__).resolve().parents[1] / "reax14"


def _load_serve():
    spec = importlib.util.spec_from_file_location("reax14_serve_transport", R14 / "serve.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


serve = _load_serve()

QUESTIONS = {"q": {"type": "choice", "criteria": {"a": "first", "b": "second"}}}


class FakeEngine:
    def __init__(self):
        self.up = True

    def alive(self):
        return self.up

    def __call__(self, state, questions):
        answers = {qid: {"type": "choice", "choice": "a", "probabilities": {"a": 0.75, "b": 0.25}} for qid in questions}
        return {"model": "reax14", "answers": answers}, {"coverage": "all", "weights_used": {"p": 1.0},
                                                         "parts": {"p": {"status": "used", "tokens": 12}}}


def openssl(*args):
    subprocess.run(("openssl", *map(str, args)), check=True, capture_output=True)


def _ca(d: Path, name: str) -> None:
    openssl("req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", d / f"{name}.key", "-out", d / f"{name}.pem",
            "-days", "2", "-subj", f"/CN={name}", "-addext", "basicConstraints=critical,CA:TRUE",
            "-addext", "keyUsage=critical,keyCertSign,cRLSign")


def _leaf(d: Path, name: str, ca: str, ext: str) -> None:
    openssl("req", "-newkey", "rsa:2048", "-nodes", "-keyout", d / f"{name}.key", "-out", d / f"{name}.csr",
            "-subj", f"/CN={name}")
    # Key identifiers: Python 3.13+ verifies with VERIFY_X509_STRICT, which needs the AKI.
    (d / f"{name}.ext").write_text(ext + "subjectKeyIdentifier=hash\nauthorityKeyIdentifier=keyid,issuer\n")
    openssl("x509", "-req", "-in", d / f"{name}.csr", "-CA", d / f"{ca}.pem", "-CAkey", d / f"{ca}.key",
            "-CAcreateserial", "-out", d / f"{name}.pem", "-days", "2", "-extfile", d / f"{name}.ext")


@pytest.fixture(scope="module")
def pki(tmp_path_factory):
    d = tmp_path_factory.mktemp("pki")
    _ca(d, "ca")
    _ca(d, "rogue-ca")
    # The serving leaf is dual-EKU with loopback SANs, as the deployment's east-west leaves are.
    _leaf(d, "server", "ca", "basicConstraints=CA:FALSE\nextendedKeyUsage=serverAuth,clientAuth\n"
                             "subjectAltName=IP:127.0.0.1,DNS:localhost\n")
    _leaf(d, "client", "ca", "basicConstraints=CA:FALSE\nextendedKeyUsage=clientAuth\n")
    _leaf(d, "rogue", "rogue-ca", "basicConstraints=CA:FALSE\nextendedKeyUsage=clientAuth\n")
    return d


def _start(server):
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.fixture
def mtls(pki):
    engine = FakeEngine()
    server = _start(serve.build_server(engine, "127.0.0.1", 0, ssl_certfile=str(pki / "server.pem"),
                                       ssl_keyfile=str(pki / "server.key"), ssl_ca_certs=str(pki / "ca.pem")))
    health = _start(serve.build_health_server(engine, "127.0.0.1", 0))
    yield engine, server.server_address[1], health.server_address[1]
    for s in (server, health):
        s.shutdown()
        s.server_close()


def client_ctx(pki, cert: str | None = "client", ca: str = "ca", max_version=None) -> ssl.SSLContext:
    ctx = ssl.create_default_context(cafile=str(pki / f"{ca}.pem"))
    if max_version is not None:
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.maximum_version = max_version
    if cert:
        ctx.load_cert_chain(str(pki / f"{cert}.pem"), str(pki / f"{cert}.key"))
    return ctx


def https(port, ctx, method="GET", path="/healthz", body=None, headers=None):
    conn = http.client.HTTPSConnection("127.0.0.1", port, context=ctx, timeout=10)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        data = resp.read()
        return resp.status, (json.loads(data) if data else None)
    finally:
        conn.close()


def plain(port, method="GET", path="/healthz", body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        data = resp.read()
        return resp.status, (json.loads(data) if data else None)
    finally:
        conn.close()


def _refused(fn) -> None:
    """The connection must fail during or right after the handshake, before any HTTP response."""
    with pytest.raises((ssl.SSLError, ConnectionError, http.client.RemoteDisconnected, OSError)):
        fn()


# ------------------------------------------------------------------------------------------------ main listener
def test_mtls_serves_with_a_client_certificate(pki, mtls):
    _, port, _ = mtls
    assert https(port, client_ctx(pki)) == (200, {"status": "ready", "model": "reax14", "mode": "reax14"})
    body = json.dumps({"state": "s", "questions": QUESTIONS}).encode()
    status, out = https(port, client_ctx(pki), "POST", "/v1/systemone", body, {"Content-Type": "application/json"})
    assert status == 200 and out["answers"]["q"]["choice"] == "a" and out["provenance"]["coverage"] == "all"


def test_handshake_refused_without_client_certificate(pki, mtls):
    _, port, _ = mtls
    _refused(lambda: https(port, client_ctx(pki, cert=None)))


def test_handshake_refused_with_a_certificate_from_another_ca(pki, mtls):
    _, port, _ = mtls
    _refused(lambda: https(port, client_ctx(pki, cert="rogue")))


def test_tls12_refused(pki, mtls):
    _, port, _ = mtls
    _refused(lambda: https(port, client_ctx(pki, max_version=ssl.TLSVersion.TLSv1_2)))


def test_plain_http_on_the_tls_port_gets_no_response(mtls):
    _, port, _ = mtls
    _refused(lambda: plain(port))


def test_negotiated_protocol_is_tls13(pki, mtls):
    _, port, _ = mtls
    with socket.create_connection(("127.0.0.1", port), timeout=10) as raw:
        with client_ctx(pki).wrap_socket(raw, server_hostname="127.0.0.1") as tls:
            assert tls.version() == "TLSv1.3"


def test_a_stalled_handshake_does_not_block_other_clients(pki, mtls):
    _, port, _ = mtls
    with socket.create_connection(("127.0.0.1", port), timeout=10):  # connects, never says hello
        assert https(port, client_ctx(pki))[0] == 200


def test_tls_without_ca_is_server_auth_only_and_has_no_evidence_route(pki):
    server = _start(serve.build_server(FakeEngine(), "127.0.0.1", 0, ssl_certfile=str(pki / "server.pem"),
                                       ssl_keyfile=str(pki / "server.key")))
    try:
        port = server.server_address[1]
        assert https(port, client_ctx(pki, cert=None))[0] == 200
        assert https(port, client_ctx(pki, cert=None), path="/kubetee/evidence")[0] == 404
    finally:
        server.shutdown()
        server.server_close()


def test_default_is_plain_http_as_upstream():
    server = _start(serve.build_server(FakeEngine(), "127.0.0.1", 0))
    try:
        port = server.server_address[1]
        assert plain(port)[0] == 200
        assert plain(port, path="/kubetee/evidence")[0] == 404
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("kwargs,match", [
    ({"ssl_certfile": "c.pem"}, "go together"),
    ({"ssl_keyfile": "k.pem"}, "go together"),
    ({"ssl_ca_certs": "ca.pem"}, "needs --ssl-certfile"),
])
def test_build_server_rejects_incomplete_tls(kwargs, match):
    with pytest.raises(ValueError, match=match):
        serve.build_server(FakeEngine(), "127.0.0.1", 0, **kwargs)


@pytest.mark.parametrize("argv,match", [
    (["--ssl-certfile", "c.pem"], "go together"),
    (["--ssl-ca-certs", "ca.pem"], "needs --ssl-certfile"),
    (["--health-only-port", "8000"], "requires client certificates"),
    (["--ssl-certfile", "c", "--ssl-keyfile", "k", "--health-only-port", "8000"], "requires client certificates"),
    (["--ssl-certfile", "c", "--ssl-keyfile", "k", "--ssl-ca-certs", "a", "--health-only-port", "8080"], "differ"),
    (["--ssl-certfile", "c", "--ssl-keyfile", "k", "--ssl-ca-certs", "a", "--health-only-port", "0"], "between"),
])
def test_cli_rejects_unsafe_transport_flags(argv, match, capsys):
    with pytest.raises(SystemExit) as exc:
        serve.main(argv)  # argument errors exit before the engine is imported
    assert exc.value.code == 2 and match in capsys.readouterr().err


# ------------------------------------------------------------------------------------------------ health-only listener
def test_health_port_serves_healthz(mtls):
    _, _, hport = mtls
    assert plain(hport) == (200, {"status": "ready", "model": "reax14", "mode": "reax14"})
    assert plain(hport, path="/healthz?x=1")[0] == 200


@pytest.mark.parametrize("method,path", [
    ("GET", "/"), ("GET", "/kubetee/evidence"), ("GET", "/kubetee/evidence?role=nim-terminator"),
    ("GET", "/v1/systemone"), ("GET", "/healthz/"), ("GET", "/healthzx"),
    ("POST", "/v1/systemone"), ("POST", "/healthz"), ("PUT", "/healthz"), ("DELETE", "/healthz"),
    ("PATCH", "/healthz"), ("OPTIONS", "/healthz"),
])
def test_health_port_serves_nothing_else(mtls, method, path):
    _, _, hport = mtls
    body = json.dumps({"state": "s", "questions": QUESTIONS}).encode() if method == "POST" else None
    status, out = plain(hport, method, path, body, {"Content-Type": "application/json"})
    assert status == 404 and out == {"error": {"code": "not_found", "message": "unknown endpoint"}}


def _raw_exchange(port: int, data: bytes) -> bytes:
    """Send ``data`` on a plain connection and read until the server closes it."""
    with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
        sock.sendall(data)
        out = b""
        while chunk := sock.recv(65536):
            out += chunk
    return out


@pytest.mark.parametrize("path", ["/healthz", "/other"])
def test_health_port_head_is_404_without_a_body(mtls, path):
    _, _, hport = mtls
    head, _, body = _raw_exchange(hport, f"HEAD {path} HTTP/1.0\r\n\r\n".encode()).partition(b"\r\n\r\n")
    assert head.startswith(b"HTTP/1.0 404 ") and b"Content-Length: 0" in head.split(b"\r\n")
    assert body == b""


def test_health_port_is_not_tls(pki, mtls):
    _, _, hport = mtls
    _refused(lambda: https(hport, client_ctx(pki)))


def test_both_listeners_report_the_same_readiness(pki, mtls):
    engine, port, hport = mtls
    engine.up = False
    assert plain(hport)[0] == 503 and https(port, client_ctx(pki))[0] == 503
    engine.up = True
    assert plain(hport)[0] == 200 and https(port, client_ctx(pki))[0] == 200


# ------------------------------------------------------------------------------------------------ evidence on mTLS
class FakeAgent:
    def __init__(self):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                rd = parse_qs(urlsplit(self.path).query)["runtime_data"][0]
                body = json.dumps({"quote": base64.b64encode(b"QUOTE:" + rd.encode()).decode(),
                                   "cc_eventlog": "AAAA"}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = _start(ThreadingHTTPServer(("127.0.0.1", 0), Handler))
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"


def test_evidence_route_on_the_mtls_listener(pki, mtls, monkeypatch):
    _, port, _ = mtls
    evidence = serve.load_evidence_module()
    agent = FakeAgent()
    monkeypatch.setattr(evidence, "_AA_BASE", agent.base)
    monkeypatch.setattr(evidence, "_epoch", None)
    try:
        status, env = https(port, client_ctx(pki), path="/kubetee/evidence?role=nim-terminator&nonce=" + "ab" * 32)
        assert status == HTTPStatus.OK and env["subject"] == "nim-terminator" and env["counter"] >= 1
        assert env["signature"] and env["tee_pubkey"]["name"] == "tee-pubkey"
        # The keyset names the serving leaf of this listener.
        spki, _ = evidence.cert_spki_and_not_after((pki / "server.pem").read_bytes())
        assert env["keyset"]["tls_public_keys"][0]["spki_sha256"] == hashlib.sha256(spki).hexdigest()
        assert https(port, client_ctx(pki), path="/kubetee/evidence?role=other")[0] == 404
        assert https(port, client_ctx(pki), path="/kubetee/evidence?nonce=xyz")[0] == 400
        _refused(lambda: https(port, client_ctx(pki, cert=None), path="/kubetee/evidence"))
    finally:
        agent.server.shutdown()
        agent.server.server_close()


def test_evidence_route_fails_closed_without_the_agent(pki, mtls, monkeypatch):
    _, port, _ = mtls
    evidence = serve.load_evidence_module()
    monkeypatch.setattr(evidence, "_AA_BASE", "http://127.0.0.1:9")
    monkeypatch.setattr(evidence, "_epoch", None)
    status, body = https(port, client_ctx(pki), path="/kubetee/evidence")
    assert status == 503 and set(body) == {"error"}


# ------------------------------------------------------------------------------------------------ connection limits
def _closed_by_server(sock: socket.socket, within: float) -> bool:
    """True if the server closes ``sock`` (EOF or reset) within ``within`` seconds, sending nothing."""
    sock.settimeout(within)
    try:
        return sock.recv(1) == b""
    except ConnectionResetError:
        return True
    except TimeoutError:
        return False


def _idle(port: int, n: int) -> list[socket.socket]:
    return [socket.create_connection(("127.0.0.1", port), timeout=10) for _ in range(n)]


def test_listener_limits_are_separate_and_sized():
    assert serve.HEALTH_MAX_CONNECTIONS >= 8 and serve.MAIN_MAX_CONNECTIONS >= 64
    health = serve.build_health_server(FakeEngine(), "127.0.0.1", 0)
    main = serve.build_server(FakeEngine(), "127.0.0.1", 0)
    try:
        assert (health.max_connections, health.request_deadline_s) == (serve.HEALTH_MAX_CONNECTIONS, serve.HEALTH_REQUEST_DEADLINE_S)
        assert (main.max_connections, main.request_deadline_s) == (serve.MAIN_MAX_CONNECTIONS, serve.MAIN_REQUEST_DEADLINE_S)
        assert health._slots is not main._slots
        assert serve.HealthOnlyHandler.timeout == serve.HEALTH_IO_TIMEOUT_S
        assert serve.ReaxHandler.timeout == serve.MAIN_IO_TIMEOUT_S
    finally:
        health.server_close()
        main.server_close()


def test_connections_over_the_cap_are_closed_at_accept():
    # Long deadline: here only the cap can close the extra connection.
    health = _start(serve.HealthOnlyHTTPServer(("127.0.0.1", 0), FakeEngine(), max_connections=4, request_deadline_s=60))
    hport = health.server_address[1]
    try:
        idle = _idle(hport, 4)
        time.sleep(0.2)  # let the server accept all four
        with socket.create_connection(("127.0.0.1", hport), timeout=10) as extra:
            assert _closed_by_server(extra, 2.0)
        for sock in idle:
            sock.close()  # their slots come back once the server sees the close
        deadline = time.monotonic() + 5
        while True:
            try:
                assert plain(hport)[0] == 200
                break
            except (ConnectionError, http.client.RemoteDisconnected):
                assert time.monotonic() < deadline
                time.sleep(0.05)
    finally:
        health.shutdown()
        health.server_close()


def test_idle_connections_on_the_health_port_are_dropped_at_the_deadline():
    health = _start(serve.HealthOnlyHTTPServer(("127.0.0.1", 0), FakeEngine(), max_connections=4, request_deadline_s=0.5))
    hport = health.server_address[1]
    try:
        idle = _idle(hport, 4)  # the whole cap
        for sock in idle:
            assert _closed_by_server(sock, 5.0)  # dropped without a response
            sock.close()
        assert plain(hport) == (200, {"status": "ready", "model": "reax14", "mode": "reax14"})
    finally:
        health.shutdown()
        health.server_close()


def test_header_trickle_on_the_health_port_is_dropped_at_the_deadline():
    health = _start(serve.HealthOnlyHTTPServer(("127.0.0.1", 0), FakeEngine(), max_connections=4, request_deadline_s=0.5))
    hport = health.server_address[1]
    try:
        with socket.create_connection(("127.0.0.1", hport), timeout=10) as sock:
            sock.settimeout(0.15)
            start, closed = time.monotonic(), False
            for byte in b"GET /healthz HTTP/1.0\r\nX-Slow: " + b"a" * 200:
                try:
                    sock.send(bytes([byte]))  # one byte per 0.15 s: never idle long enough for the I/O timeout
                    if sock.recv(1) == b"":
                        closed = True
                        break
                except TimeoutError:
                    continue
                except OSError:
                    closed = True
                    break
            assert closed and time.monotonic() - start < 3.0
        assert plain(hport)[0] == 200
    finally:
        health.shutdown()
        health.server_close()


def test_a_stalled_handshake_is_dropped_at_the_deadline(pki):
    ctx = serve.tls_context(str(pki / "server.pem"), str(pki / "server.key"), str(pki / "ca.pem"))
    server = _start(serve.ReaxHTTPServer(("127.0.0.1", 0), serve.EngineService(FakeEngine()), serve.DEFAULT_MAX_BODY_BYTES,
                                         ctx, None, max_connections=4, request_deadline_s=0.5))
    port = server.server_address[1]
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
            sock.sendall(b"\x16\x03\x01")  # the start of a TLS record, then nothing more
            start = time.monotonic()
            assert _closed_by_server(sock, 5.0)
            assert time.monotonic() - start < 3.0
        assert https(port, client_ctx(pki))[0] == 200
    finally:
        server.shutdown()
        server.server_close()


def test_the_deadline_ends_once_the_headers_are_in():
    # A request whose headers arrive in time is not cut by the deadline while its body uploads.
    server = _start(serve.ReaxHTTPServer(("127.0.0.1", 0), serve.EngineService(FakeEngine()), serve.DEFAULT_MAX_BODY_BYTES,
                                         None, None, max_connections=4, request_deadline_s=0.5))
    port = server.server_address[1]
    try:
        body = json.dumps({"state": "s", "questions": QUESTIONS}).encode()
        with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
            sock.sendall(b"POST /v1/systemone HTTP/1.0\r\nContent-Type: application/json\r\n"
                         b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n")
            time.sleep(1.5)  # three deadlines
            sock.sendall(body)
            out = b""
            while chunk := sock.recv(65536):
                out += chunk
        assert out.startswith(b"HTTP/1.0 200 ")
    finally:
        server.shutdown()
        server.server_close()


def test_inference_answers_while_the_health_port_is_saturated(pki, mtls):
    _, port, hport = mtls
    idle = _idle(hport, serve.HEALTH_MAX_CONNECTIONS + 4)
    try:
        body = json.dumps({"state": "s", "questions": QUESTIONS}).encode()
        status, out = https(port, client_ctx(pki), "POST", "/v1/systemone", body, {"Content-Type": "application/json"})
        assert status == 200 and out["answers"]["q"]["choice"] == "a"
    finally:
        for sock in idle:
            sock.close()


def test_probes_answer_while_the_main_port_is_saturated(mtls):
    _, port, hport = mtls
    idle = _idle(port, serve.MAIN_MAX_CONNECTIONS + 4)
    try:
        assert plain(hport) == (200, {"status": "ready", "model": "reax14", "mode": "reax14"})
    finally:
        for sock in idle:
            sock.close()
