"""A fake `vllm serve` for the lifecycle tests (a real process, no GPU): the API server process and one VLLM::EngineCore-like child
in the same process group.

  python fake_vllm_proc.py --port N --served-model-name NAME [--host H] [--state DIR] [--delay S] [--ignore-term]
                           [--child-setsid] [--exit-code C]

GET /health -> 200; GET /v1/models -> {"data": [{"id": NAME}]}; POST /v1/completions -> the FakeVllm answer (logits n, n-1, ... 1)
and the request's "model" is appended to DIR/models.log. DIR/leader.pid and DIR/child.pid hold the two pids.
--delay: seconds before the port is bound (a slow model load); --ignore-term: leader and child ignore SIGTERM (only SIGKILL
works); --child-setsid: the child leaves the process group (as a worker that called setsid would); --exit-code: exit at once.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CHILD = r"""
import os, signal, sys, time
if sys.argv[1] == "setsid":
    os.setsid()
if sys.argv[2] == "ignore":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
open(sys.argv[3], "w").write(str(os.getpid()))
while True:
    time.sleep(0.2)
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--served-model-name", required=True)
    ap.add_argument("--state", default="")
    ap.add_argument("--delay", type=float, default=0.0)
    ap.add_argument("--ignore-term", action="store_true")
    ap.add_argument("--child-setsid", action="store_true")
    ap.add_argument("--exit-code", type=int, default=None)
    a, _ = ap.parse_known_args()
    if a.exit_code is not None:
        sys.exit(a.exit_code)
    state = a.state
    if state:
        with open(os.path.join(state, "leader.pid"), "w") as fh:
            fh.write(str(os.getpid()))
    if a.ignore_term:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    if state:
        subprocess.Popen([sys.executable, "-c", CHILD, "setsid" if a.child_setsid else "keep", "ignore" if a.ignore_term else "term",
                          os.path.join(state, "child.pid")])
    time.sleep(a.delay)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *x):
            pass

        def _send(self, obj, code=200):
            raw = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/health":
                return self._send({})
            if self.path == "/v1/models":
                return self._send({"object": "list", "data": [{"id": a.served_model_name, "root": "/model"}]})
            self._send({}, 404)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if state:
                with open(os.path.join(state, "models.log"), "a") as fh:
                    fh.write(body.get("model", "") + "\n")
            ids = body["allowed_token_ids"]
            top = {f"token_id:{t}": float(len(ids) - i) for i, t in enumerate(ids)}
            self._send({"choices": [{"logprobs": {"top_logprobs": [top]}}]})

    ThreadingHTTPServer((a.host, a.port), H).serve_forever()


if __name__ == "__main__":
    main()
