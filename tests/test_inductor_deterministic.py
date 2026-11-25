"""vLLM-served turion and KnowLine/Copernicus start vLLM with TORCHINDUCTOR_DETERMINISTIC=1 (numerics-bisect-1122); every other preset is unchanged."""
import inspect
import os

import pytest

from engine.backends import turion_sigma as TS
from engine.backends import vllm_readout as V

KEY = "TORCHINDUCTOR_DETERMINISTIC"


@pytest.mark.parametrize("family", V.KNOWLINE_FAMILIES)
def test_knowline_and_copernicus_presets_pin_the_inductor(family):
    assert V.preset_for(family).env == {KEY: "1"}
    assert V.INDUCTOR_DETERMINISTIC_ENV == {KEY: "1"}


@pytest.mark.parametrize("name", ["bf16", "di-fp8"])
def test_turion_pins_sigma_does_not(name):
    assert TS.native_preset("turion", name).env == {KEY: "1"}
    assert TS.native_preset("sigma", name).env == {}        # sigma reproduced its parity run bit for bit without it


def test_every_other_preset_is_unchanged():
    for family, table in V.PRESETS.items():
        if family in V.KNOWLINE_FAMILIES:
            continue
        for name, preset in table.items():
            assert KEY not in preset.env, (family, name)


def test_the_shared_default_is_not_mutated_between_presets():
    a, b = V.preset_for("knowline31-gen2"), V.preset_for("copernicus31")
    assert a.env == b.env == {KEY: "1"}
    t = TS.native_preset("turion")
    t.env["X"] = "1"
    assert V.INDUCTOR_DETERMINISTIC_ENV == {KEY: "1"} and "X" not in TS.native_preset("turion").env


def test_server_environment_carries_the_flag_and_the_callers_own(monkeypatch, tmp_path):
    seen = {}

    class FakePopen:
        def __init__(self, argv, **kw):
            seen["argv"], seen["env"] = argv, kw["env"]

    monkeypatch.setattr(V.subprocess, "Popen", FakePopen)
    monkeypatch.setenv("MY_OWN_VAR", "kept")
    import socket
    with socket.socket() as sock:     # a free port: VllmServer refuses a port that already has a listener (48d6090), and 8000 may be taken on the test host
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    V.VllmServer(["vllm", "serve", "x", "--host", "127.0.0.1", "--port", str(port)], TS.native_preset("turion").env, str(tmp_path / "log"))
    assert seen["env"][KEY] == "1" and seen["env"]["MY_OWN_VAR"] == "kept" and seen["env"]["VLLM_NO_USAGE_STATS"] == "1"


def test_native_backend_hands_the_preset_env_to_the_server():
    src = inspect.getsource(TS.NativeGemmaBackend.__init__)
    assert "self.preset.env" in src and "VllmServer(" in src


def test_readout_backend_hands_the_preset_env_to_the_server():
    assert "self.preset.env" in inspect.getsource(V.VllmReadoutBackend.__init__)
