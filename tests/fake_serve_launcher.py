"""Runs the REAL engine/serve.py main() (uvicorn, scheduler, signal handling) over a backend that owns a VllmServer started on
tests/fake_vllm_proc.py. Used by tests/test_served_lifecycle.py to prove what a SIGTERM does to the engine-managed vLLM.

  python fake_serve_launcher.py ENGINE_PORT VLLM_PORT STATE_DIR [delay=S] [ignore_term] [child_setsid] [warmup_fails]
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "engine")]

from backends import vllm_readout as V  # noqa: E402  (the top-level `backends` package, the way serve.py imports it)
import serve  # noqa: E402

engine_port, vllm_port, state = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
opts = sys.argv[4:]
delay = next((float(o.split("=")[1]) for o in opts if o.startswith("delay=")), 0.0)
V.VllmServer.POLL = 0.1
V.VllmServer.TERM_GRACE = float(os.environ.get("FAKE_TERM_GRACE", "8"))


class Backend:
    kind, name, family, max_batch_tokens, max_input_tokens = "vllm", "fake", "fake", 0, 100

    def __init__(self):
        argv = [sys.executable, str(HERE / "fake_vllm_proc.py"), "--port", str(vllm_port), "--served-model-name", "reax",
                "--state", state, "--delay", str(delay)]
        argv += [f"--{o.replace('_', '-')}" for o in opts if o in ("ignore_term", "child_setsid")]
        self.server = V.VllmServer(argv, {}, os.path.join(state, "vllm.log"))
        self.client = V.VllmClient(f"http://127.0.0.1:{vllm_port}", model=self.server.served_name)
        try:
            self.server.wait_ready(self.client, 120)
        except BaseException:
            self.server.stop()
            raise
        print("backend ready", flush=True)

    def warmup(self):
        if "warmup_fails" in opts:
            raise RuntimeError("warm-up failed")

    def close(self):
        self.server.stop()
        Path(state, "closed").write_text("1")


serve.load_backend = lambda name, a: Backend()
serve.main(["--model", "fake", "--no-verify", "--host", "127.0.0.1", "--port", str(engine_port)])
