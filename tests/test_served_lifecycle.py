"""The engine-managed `vllm serve` lives and dies with the engine, and the engine only trusts the server it started
(gpu-preview-smoke2-1122 finding 4). Real processes (tests/fake_vllm_proc.py: an API-server process plus an EngineCore-like child),
no GPU: the group kill, the SIGKILL escalation, a child that left the process group, a pre-existing server on the port, a foreign
server answering while our own process is alive, the nonce served-model-name, and the REAL serve.py main() under SIGTERM."""
import asyncio
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from engine.backends import vllm_readout as V
from tests.test_vllm_readout import CHOICE, FakeTok

HERE = Path(__file__).resolve().parent
FAKE = str(HERE / "fake_vllm_proc.py")
LAUNCHER = str(HERE / "fake_serve_launcher.py")


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def alive(pid):
    """True for a live process (a zombie is dead)."""
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except OSError:
        return False
    return state not in ("Z", "X")


def port_open(port):
    try:
        socket.create_connection(("127.0.0.1", port), timeout=1).close()
        return True
    except OSError:
        return False


def pid_of(state, name, timeout=15):
    f = Path(state) / name
    deadline = time.time() + timeout
    while time.time() < deadline:
        if f.exists() and f.read_text().strip():
            return int(f.read_text())
        time.sleep(0.05)
    raise AssertionError(f"{name} never written")


def fake_argv(port, state, *extra, name="reax"):
    return [sys.executable, FAKE, "--port", str(port), "--served-model-name", name, "--state", str(state), *extra]


@pytest.fixture()
def fast(monkeypatch):
    monkeypatch.setattr(V.VllmServer, "POLL", 0.05)
    monkeypatch.setattr(V.VllmServer, "TERM_GRACE", 1.5)
    monkeypatch.setattr(V.VllmServer, "KILL_WAIT", 5.0)


@pytest.fixture()
def servers():
    made = []
    yield made
    for srv in made:
        srv.stop()


def start(servers, tmp_path, *extra, port=None, name="reax"):
    port = port or free_port()
    srv = V.VllmServer(fake_argv(port, tmp_path, *extra, name=name), {}, tmp_path / "vllm.log")
    servers.append(srv)
    return srv, port


# ------------------------------------------------------------------------------------------------ stop(): the whole group, verified
def test_stop_kills_the_api_server_and_the_engine_core_child(fast, servers, tmp_path):
    srv, port = start(servers, tmp_path)
    srv.wait_ready(V.VllmClient(f"http://127.0.0.1:{port}", model=srv.served_name), 30)
    leader, child = pid_of(tmp_path, "leader.pid"), pid_of(tmp_path, "child.pid")
    assert alive(leader) and alive(child) and port_open(port)
    assert srv.stop() == []
    assert not alive(leader) and not alive(child) and not port_open(port)
    assert srv.stop() == []                                     # idempotent


def test_stop_escalates_to_sigkill_when_sigterm_is_ignored(fast, servers, tmp_path):
    srv, port = start(servers, tmp_path, "--ignore-term")
    srv.wait_ready(V.VllmClient(f"http://127.0.0.1:{port}", model=srv.served_name), 30)
    leader, child = pid_of(tmp_path, "leader.pid"), pid_of(tmp_path, "child.pid")
    t0 = time.time()
    assert srv.stop() == []
    assert time.time() - t0 >= 1.4                              # it did wait out the SIGTERM grace first
    assert not alive(leader) and not alive(child)


def test_stop_kills_a_child_that_left_the_process_group(fast, servers, tmp_path):
    srv, port = start(servers, tmp_path, "--child-setsid")
    srv.wait_ready(V.VllmClient(f"http://127.0.0.1:{port}", model=srv.served_name), 30)
    leader, child = pid_of(tmp_path, "leader.pid"), pid_of(tmp_path, "child.pid")
    assert os.getpgid(child) != os.getpgid(leader)              # the child really is outside the group
    assert srv.stop() == []
    assert not alive(leader) and not alive(child)


def test_stop_reports_survivors_it_cannot_kill(fast, servers, tmp_path, monkeypatch):
    srv, port = start(servers, tmp_path)
    srv.wait_ready(V.VllmClient(f"http://127.0.0.1:{port}", model=srv.served_name), 30)
    monkeypatch.setattr(V.VllmServer, "_signal", staticmethod(lambda pgid, extra, sig: None))   # nothing can be killed
    monkeypatch.setattr(V.VllmServer, "TERM_GRACE", 0.2)
    monkeypatch.setattr(V.VllmServer, "KILL_WAIT", 0.2)
    left = srv.stop()
    assert pid_of(tmp_path, "leader.pid") in left               # verified, not assumed
    monkeypatch.undo()
    V.VllmServer._signal(srv.proc.pid, srv.__dict__.get("_extra", {}), signal.SIGKILL)   # clean up the test's processes
    for name in ("leader.pid", "child.pid"):
        try:
            os.kill(pid_of(tmp_path, name), signal.SIGKILL)
        except OSError:
            pass


# ------------------------------------------------------------------------------------------------ identity of the server
class Foreign(BaseHTTPRequestHandler):
    """Another model's vLLM: healthy, serving the generic name `reax` (what the smoke's orphaned server did)."""

    def log_message(self, *a):
        pass

    def do_GET(self):
        raw = json.dumps({"data": [{"id": "reax"}]} if self.path == "/v1/models" else {}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


@pytest.fixture()
def foreign():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Foreign)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_port
    srv.shutdown()
    srv.server_close()


def test_a_pre_existing_server_on_the_port_is_refused_and_nothing_is_spawned(foreign, tmp_path, monkeypatch):
    spawned = []
    monkeypatch.setattr(V.subprocess, "Popen", lambda *a, **k: spawned.append(a))
    with pytest.raises(V.VllmServerError, match="already has a listener"):
        V.VllmServer(fake_argv(foreign, tmp_path), {}, tmp_path / "vllm.log")
    assert spawned == []


def test_a_foreign_server_answering_while_our_process_loads_is_refused(fast, foreign, servers, tmp_path):
    """Our vllm has not bound yet (delay) and a healthy foreign server appears on the port: health is 200, but it does not list this
    start's nonce name, so wait_ready refuses it instead of 'loading' in 5 s (the smoke's stale-server reuse)."""
    port = free_port()
    srv = V.VllmServer(fake_argv(port, tmp_path, "--delay", "30"), {}, tmp_path / "vllm.log")
    servers.append(srv)
    client = V.VllmClient(f"http://127.0.0.1:{foreign}", model=srv.served_name)       # the client reaches the foreign server
    with pytest.raises(V.VllmServerError, match="not this start's"):
        srv.wait_ready(client, 30)


def test_a_dead_own_process_is_never_masked_by_a_healthy_server(fast, foreign, servers, tmp_path):
    srv, _ = start(servers, tmp_path, "--exit-code", "3")
    srv.proc.wait(timeout=20)                                   # our process is dead; a healthy foreign server is on the port
    client = V.VllmClient(f"http://127.0.0.1:{foreign}", model=srv.served_name)
    with pytest.raises(V.VllmServerError, match="exited with 3"):
        srv.wait_ready(client, 30)


def test_the_served_model_name_is_a_fresh_nonce_whatever_the_argv_says(fast, servers, tmp_path):
    a, pa = start(servers, tmp_path / "a" if (tmp_path / "a").mkdir() is None else tmp_path, port=free_port())
    b_dir = tmp_path / "b"
    b_dir.mkdir()
    b, pb = start(servers, b_dir)
    assert a.served_name != b.served_name and a.served_name.startswith("reax-") and len(a.served_name) == len("reax-") + 16
    assert a.argv[a.argv.index("--served-model-name") + 1] == a.served_name        # the argv's own "reax" was replaced
    a.wait_ready(V.VllmClient(f"http://127.0.0.1:{pa}", model=a.served_name), 30)
    assert V.VllmClient(f"http://127.0.0.1:{pa}").served_models() == [a.served_name]


def test_the_served_model_name_flag_is_added_when_the_argv_has_none(fast, servers, tmp_path):
    port = free_port()
    argv = [sys.executable, FAKE, "--port", str(port), "--state", str(tmp_path)]
    argv[argv.index("--port"):argv.index("--port")] = []
    srv = V.VllmServer(argv + ["--served-model-name", "x"], {}, tmp_path / "vllm.log")
    servers.append(srv)
    assert srv.argv.count("--served-model-name") == 1 and srv.served_name in srv.argv


def test_the_backend_talks_to_its_own_server_by_the_nonce_and_close_kills_the_group(fast, tmp_path, monkeypatch):
    port = free_port()
    monkeypatch.setattr(V, "vllm_argv", lambda preset, model_dir, port=8000, **kw: fake_argv(port, tmp_path, name="reax"))
    be = V.VllmReadoutBackend("unused", family="quyet", name="m", port=port, tokenizer=FakeTok(), log_path=tmp_path / "vllm.log",
                              startup_timeout=30)
    name = be.server.served_name
    assert be.client.model == name and name != "reax"
    be.run([be.encode("state", CHOICE)])
    assert (tmp_path / "models.log").read_text().split() == [name]                # every request names the nonce
    leader, child = pid_of(tmp_path, "leader.pid"), pid_of(tmp_path, "child.pid")
    be.close()
    be.close()
    assert not alive(leader) and not alive(child) and not port_open(port)


def test_the_backend_refuses_a_pre_existing_server_on_its_port(foreign, tmp_path, monkeypatch):
    monkeypatch.setattr(V, "vllm_argv", lambda preset, model_dir, port=8000, **kw: fake_argv(port, tmp_path))
    with pytest.raises(V.VllmServerError, match="already has a listener"):
        V.VllmReadoutBackend("unused", family="quyet", name="m", port=foreign, tokenizer=FakeTok(), log_path=tmp_path / "vllm.log")


def test_a_failed_start_stops_the_server_it_spawned(fast, tmp_path, monkeypatch):
    port = free_port()
    monkeypatch.setattr(V, "vllm_argv", lambda preset, model_dir, port=8000, **kw: fake_argv(port, tmp_path, "--delay", "60"))
    with pytest.raises(TimeoutError):
        V.VllmReadoutBackend("unused", family="quyet", name="m", port=port, tokenizer=FakeTok(), log_path=tmp_path / "vllm.log",
                             startup_timeout=1)
    assert not alive(pid_of(tmp_path, "leader.pid")) and not alive(pid_of(tmp_path, "child.pid"))


# ------------------------------------------------------------------------------------------------ App: lifespan and close_backend
class CountingBackend:
    kind, name, max_batch_tokens, max_input_tokens = "vllm", "b", 0, 10

    def __init__(self, fail=False):
        self.closed, self.fail = 0, fail

    def close(self):
        self.closed += 1
        if self.fail:
            raise RuntimeError("boom")


def make_app(be):
    from engine import serve
    return serve.App(be, serve.Scheduler(be), "", "b")


def test_lifespan_shutdown_closes_the_backend_once():
    be = CountingBackend()
    app = make_app(be)
    sent, inbox = [], [{"type": "lifespan.startup"}, {"type": "lifespan.shutdown"}]

    async def receive():
        return inbox.pop(0)

    async def send(msg):
        sent.append(msg["type"])

    asyncio.run(app({"type": "lifespan"}, receive, send))
    assert sent == ["lifespan.startup.complete", "lifespan.shutdown.complete"] and be.closed == 1
    app.close_backend()                                         # a later signal / atexit call is a no-op
    assert be.closed == 1


def test_a_failing_close_is_reported_not_raised(capsys):
    be = CountingBackend(fail=True)
    make_app(be).close_backend()
    assert be.closed == 1 and "backend close failed: RuntimeError" in capsys.readouterr().err


# ------------------------------------------------------------------------------------------------ the real serve.py under SIGTERM
def launch(tmp_path, *opts, term_grace="8"):
    pytest.importorskip("uvicorn")
    ep, vp = free_port(), free_port()
    env = dict(os.environ, RUNTIME_ALLOW_NO_AUTH="1", FAKE_TERM_GRACE=term_grace, PYTHONPATH="")
    proc = subprocess.Popen([sys.executable, LAUNCHER, str(ep), str(vp), str(tmp_path), *opts], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return proc, ep, vp


def wait_health(port, proc, timeout=60):
    deadline = time.time() + timeout
    while time.time() < deadline:
        assert proc.poll() is None, proc.stdout.read()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                if r.status == 200:
                    return
        except OSError:
            pass
        time.sleep(0.1)
    raise AssertionError("engine never became healthy")


def reap(proc):
    if proc.poll() is None:
        proc.kill()
    proc.wait()


@pytest.mark.parametrize("opts", [(), ("ignore_term",), ("child_setsid",)])
def test_sigterm_to_the_running_engine_stops_the_whole_vllm_group(tmp_path, opts):
    proc, ep, vp = launch(tmp_path, *opts, term_grace="2")
    try:
        wait_health(ep, proc)
        leader, child = pid_of(tmp_path, "leader.pid"), pid_of(tmp_path, "child.pid")
        assert alive(leader) and alive(child) and port_open(vp)
        t0 = time.time()
        proc.send_signal(signal.SIGTERM)                        # what the runner's `timeout --signal=TERM` does
        proc.wait(timeout=20)
        assert time.time() - t0 < 15                            # inside the runner's 15 s before its SIGKILL
        assert (tmp_path / "closed").exists()
        assert not alive(leader) and not alive(child) and not port_open(vp)
        assert proc.returncode in (143, -signal.SIGTERM, 0), proc.stdout.read()
    finally:
        reap(proc)


def test_sigterm_while_the_vllm_server_is_still_loading_stops_it(tmp_path):
    proc, ep, vp = launch(tmp_path, "delay=60", term_grace="2")
    try:
        leader = pid_of(tmp_path, "leader.pid")
        child = pid_of(tmp_path, "child.pid")
        time.sleep(0.5)
        assert alive(leader) and alive(child) and proc.poll() is None
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=20)
        assert not alive(leader) and not alive(child)
        assert proc.returncode in (143, -signal.SIGTERM), proc.stdout.read()
    finally:
        reap(proc)


def test_a_failed_warm_up_stops_the_vllm_group_before_the_engine_exits(tmp_path):
    proc, ep, vp = launch(tmp_path, "warmup_fails", term_grace="2")
    try:
        proc.wait(timeout=60)
        assert proc.returncode == 1
        assert not alive(pid_of(tmp_path, "leader.pid")) and not alive(pid_of(tmp_path, "child.pid"))
    finally:
        reap(proc)
