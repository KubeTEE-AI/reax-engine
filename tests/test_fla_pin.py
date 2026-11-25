"""fla l2norm autotune pin (engine/pplx_engine.py pin_fla_autotune, engine/backends/qwen35.py _pin_fla): CPU, fake triton/fla modules."""
import inspect
import sys
import types

import pytest

pytest.importorskip("torch")
from engine import pplx_engine as P  # noqa: E402
from engine.backends import qwen35  # noqa: E402


class Config:
    def __init__(self, kwargs, num_warps=4):
        self.kwargs, self.num_warps = dict(kwargs), num_warps


class Tuner:  # what fla's CachedAutotuner exposes: .configs and .cache
    def __init__(self):
        self.configs = [Config({"BT": bt}, num_warps=w) for w in (1, 2, 4, 8, 16, 32) for bt in (8, 16, 32, 64, 128)]
        self.cache = {("128", 1): "stale choice"}


@pytest.fixture()
def fake_fla(monkeypatch):
    triton = types.ModuleType("triton")
    triton.Config = Config
    l2 = types.ModuleType("fla.modules.l2norm")
    l2.l2norm_fwd_kernel = Tuner()
    mods = types.ModuleType("fla.modules")
    mods.l2norm = l2
    fla = types.ModuleType("fla")
    fla.modules = mods
    for name, mod in (("triton", triton), ("fla", fla), ("fla.modules", mods), ("fla.modules.l2norm", l2)):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delenv("PPLX_FLA_L2NORM", raising=False)
    return l2.l2norm_fwd_kernel


def test_default_pins_one_config_and_clears_the_cache(fake_fla):
    assert len(fake_fla.configs) == 30 and fake_fla.cache
    assert P.pin_fla_autotune() == (16, 4)
    assert len(fake_fla.configs) == 1 and fake_fla.configs[0].kwargs == {"BT": 16} and fake_fla.configs[0].num_warps == 4
    assert fake_fla.cache == {}                       # a choice made before the pin must not survive it


def test_pin_is_idempotent(fake_fla):
    assert P.pin_fla_autotune() == P.pin_fla_autotune() == (16, 4)
    assert len(fake_fla.configs) == 1


def test_env_override_and_explicit_spec(fake_fla, monkeypatch):
    monkeypatch.setenv("PPLX_FLA_L2NORM", "8,8")
    assert P.pin_fla_autotune() == (8, 8) and fake_fla.configs[0].kwargs == {"BT": 8} and fake_fla.configs[0].num_warps == 8
    assert P.pin_fla_autotune("32, 2") == (32, 2) and fake_fla.configs[0].num_warps == 2


@pytest.mark.parametrize("spec", ["off", "0", "none", "False"])
def test_off_leaves_fla_untouched(fake_fla, spec):
    assert P.pin_fla_autotune(spec) is None
    assert len(fake_fla.configs) == 30 and fake_fla.cache


def test_no_fla_or_foreign_fla_is_a_noop(monkeypatch):
    monkeypatch.setitem(sys.modules, "fla", None)      # `import fla...` raises ImportError
    assert P.pin_fla_autotune() is None
    triton = types.ModuleType("triton")
    triton.Config = Config
    l2 = types.ModuleType("fla.modules.l2norm")
    l2.l2norm_fwd_kernel = object()                    # a kernel without .configs / .cache (other fla layout)
    mods = types.ModuleType("fla.modules")
    mods.l2norm = l2
    fla = types.ModuleType("fla")
    fla.modules = mods
    for name, mod in (("triton", triton), ("fla", fla), ("fla.modules", mods), ("fla.modules.l2norm", l2)):
        monkeypatch.setitem(sys.modules, name, mod)
    assert P.pin_fla_autotune() is None


@pytest.mark.parametrize("family,pinned", [("jeffan27", True), ("cerno", True), ("d3u", False), ("d3", False), ("qwen38", False),
                                           ("pplx", False), ("reax1", False), ("mammoth", False)])
def test_backend_pins_only_the_not_restart_deterministic_families(family, pinned):
    calls = []
    be = object.__new__(qwen35.Qwen35Backend)
    be.family = family
    be._pp = types.SimpleNamespace(pin_fla_autotune=lambda: calls.append(1) or (16, 4))
    be._pin_fla()
    assert (be.fla_pin == (16, 4)) is pinned and len(calls) == int(pinned)
    assert qwen35.Qwen35Backend.fla_pin is None       # class default keeps stubbed instances valid


def test_pin_runs_before_the_engine_is_built():
    src = inspect.getsource(qwen35.Qwen35Backend.__init__)
    assert src.index("self._pin_fla()") < src.index("self._pp.PplxEngine(")
    assert qwen35.FLA_PIN_FAMILIES == ("jeffan27", "cerno")
