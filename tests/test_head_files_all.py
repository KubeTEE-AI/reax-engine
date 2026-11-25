"""Head files of every native setup (RULES v2.5-v2.7 4.2; engine/head_files.py).

For each setup that reads per-model files besides the weights: the scored model's own file is used; without one, the start's
sha256-pinned file (JSON: shipped in engine/head_sources/, binary: head_dir / $REAX_HEAD_DIR); a file of the wrong shape /
schema, or no source, is an incompatible setup. With the files present the numerics are unchanged (the existing golden tests
plus the equality checks here). Stdlib + the fake tokenizers; the Qwen35Backend constructor tests need torch and the real
tokenizers (NATIVES_TOKENIZER_DIR) like tests/test_qwen_natives.py.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
from pathlib import Path

import pytest

from engine import head_files as HF
from engine import registry, setups
from engine.backends import knowline as KL
from engine.backends import qwen35
from engine.backends import turion_sigma as TS
from engine.backends import vllm_readout as V
from tests.fake_label_tok import FakeLabelTok
from tests.test_turion_sigma import CHOICE, NOUL, SCORE, CodeTok

ROOT = Path(__file__).resolve().parent.parent
FIX = Path(__file__).resolve().parent / "fixtures"


def write_safetensors(path, tensors):
    """{name: (dtype, shape)} -> a valid safetensors file of zeros (stdlib)."""
    size = {"F32": 4, "BF16": 2, "F16": 2, "I8": 1}
    header, off = {}, 0
    for name, (dt, shape) in tensors.items():
        n = size[dt]
        for d in shape:
            n *= d
        header[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + n]}
        off += n
    raw = json.dumps(header).encode()
    Path(path).write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * off)


@pytest.fixture
def no_bundle(tmp_path, monkeypatch):
    """The engine's bundled source files are gone (a 'missing source')."""
    empty = tmp_path / "no-bundle"
    empty.mkdir()
    monkeypatch.setattr(HF, "BUNDLED_ROOT", empty)
    monkeypatch.delenv(HF.ENV_HEAD_DIR, raising=False)
    return empty


@pytest.fixture(autouse=True)
def _no_env_head_dir(monkeypatch):
    monkeypatch.delenv(HF.ENV_HEAD_DIR, raising=False)


# ============================================================================================== pins and coverage
def test_bundled_files_are_the_pinned_source_files():
    for key, src in HF.SOURCES.items():
        assert set(src.bundled) <= set(src.sha256), key
        for name in src.bundled:
            path = HF.BUNDLED_ROOT / key / name
            assert HF.sha256_file(path) == src.sha256[name], (key, name)
        extra = {p.name for p in (HF.BUNDLED_ROOT / key).iterdir()} - set(src.bundled)
        assert not extra, (key, extra)
    # binary head files are never bundled
    assert all(not n.endswith((".safetensors", ".pt")) for s in HF.SOURCES.values() for n in s.bundled)


def test_sources_are_the_registry_starts():
    for key, src in HF.SOURCES.items():
        spec = registry.get(key)
        assert src.spec == f"{spec.hf_repo}@{spec.revision}", key


def test_pins_equal_independent_copies():
    """The pins equal the earlier workers' byte copies (tests/fixtures) and the per-setup source manifests."""
    fx = {("jeffan-27b-1211", "dm_config.json"): FIX / "natives/jeffan27_dm_config.json",
          ("cerno-27b-v1.1", "decider_config.json"): FIX / "natives/cerno_decider_config.json",
          ("d3-ultra", "decision_config.json"): FIX / "natives/d3u_decision_config.json",
          ("wemm-jev-27b", "decision_config.json"): FIX / "natives/wemm_decision_config.json"}
    for (key, name), path in fx.items():
        assert HF.sha256_file(path) == HF.SOURCES[key].sha256[name], (key, name)
    tur = json.loads((ROOT / "manifests/turion-native-source.json").read_text())
    sig = json.loads((ROOT / "manifests/sigma-native-source.json").read_text())
    for n in ("calibration.json", "prompt_config.json"):
        assert tur[n] == HF.SOURCES["turion-jev-31b"].sha256[n]
    assert sig["merge.json"] == HF.SOURCES["logits-sigma-1"].sha256["merge.json"]
    # the engine's built-in constants are the pinned files' values
    cal = json.loads((HF.BUNDLED_ROOT / "turion-jev-31b/calibration.json").read_text())
    assert cal["temperatures"] == TS.TURION_TEMPERATURES
    for fam, fe in KL.FRONTENDS.items():
        if fe.head_source:
            assert json.loads((HF.BUNDLED_ROOT / fe.head_source / "temperatures.json").read_text()) == fe.temperatures, fam
            assert HF.SOURCES[fe.head_source].spec == fe.source


def test_every_native_setup_is_covered():
    """Each reax-served setup either declares its head files (SOURCES / karpo / sieve / onejev constants) or is listed as
    reading none; the start of every registry id of a setup is the source."""
    own_constants = {"karpo-decision-31b", "sieve-31b-v3", "onejev1.6g-31b"}   # engine/backends/karpo_gemma.py, contracts/native_gemma.py
    for s in setups.SETUPS.values():
        if s.serve != "reax":
            continue
        ids = {s.registry_id} | {rid for _, rid in s.start_registry}
        for rid in ids:
            assert rid in HF.SOURCES or rid in own_constants or rid in HF.NO_HEAD_FILES, (s.id, rid)


# ============================================================================================== resolve() semantics
def test_resolve_order_and_refusals(tmp_path, no_bundle, monkeypatch):
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "x.json").write_text('{"a": 1}')
    pin = HF.sha256_file(src_dir / "x.json")
    bundle = no_bundle / "k"
    bundle.mkdir()
    shutil.copy(src_dir / "x.json", bundle / "x.json")
    src = HF.Source("k", "o/r@" + "0" * 40, {"x.json": pin}, ("x.json",))
    scored = tmp_path / "m"
    scored.mkdir()
    assert src.resolve(scored, "x.json").origin == "source" and src.resolve(scored, "x.json").path == bundle / "x.json"
    (scored / "x.json").write_text('{"a": 2}')                            # the scored model's own file wins, never a fallback
    assert src.resolve(scored, "x.json").origin == "model"
    (scored / "x.json").unlink()
    assert src.resolve(scored, "x.json", head_dir=src_dir).path == src_dir / "x.json"   # an explicit source dir first
    monkeypatch.setenv(HF.ENV_HEAD_DIR, str(src_dir))
    assert src.resolve(scored, "x.json").path == src_dir / "x.json"
    monkeypatch.delenv(HF.ENV_HEAD_DIR)
    (bundle / "x.json").write_text('{"a": 3}')                            # a tampered bundle is not the source's file
    with pytest.raises(HF.IncompatibleSetup, match=r"is not o/r@0+'s x.json"):
        src.resolve(scored, "x.json")
    (bundle / "x.json").unlink()                                          # no source at all
    with pytest.raises(HF.IncompatibleSetup, match=r"^incompatible setup: .*no x.json and no source head directory"):
        src.resolve(scored, "x.json")
    with pytest.raises(KeyError):
        src.resolve(scored, "y.json")


def test_safetensors_and_json_checks(tmp_path):
    p = tmp_path / "readout.safetensors"
    hf = HF.HeadFile(p.name, p, "model", "")
    for dt in HF.SAFETENSORS_DTYPES:
        write_safetensors(p, {"weight": (dt, (3, 4))})
        assert HF.check_readout(hf, 3, 4) == dt
    for bad, why in (({"weight": ("F32", (3, 5))}, "readout is"), ({"weight": ("F32", (2, 4))}, "readout is"),
                     ({"weight": ("I8", (3, 4))}, "readout is"), ({"weight": ("F32", (3, 4)), "bias": ("F32", (3,))}, "not one")):
        write_safetensors(p, bad)
        with pytest.raises(HF.IncompatibleSetup, match=why):
            HF.check_readout(hf, 3, 4)
    p.write_bytes(b"\x10\0\0\0\0\0\0\0{not json at all")
    with pytest.raises(HF.IncompatibleSetup, match="not a safetensors file"):
        HF.check_readout(hf, 3, 4)
    write_safetensors(p, {"weight": ("F32", (3, 4))})
    p.write_bytes(p.read_bytes()[:-5])
    with pytest.raises(HF.IncompatibleSetup, match="truncated"):
        HF.check_readout(hf, 3, 4)
    j = tmp_path / "t.json"
    hj = HF.HeadFile(j.name, j, "model", "")
    for raw in (b"[1]", b"not json", b"\xff\xfe"):
        j.write_bytes(raw)
        with pytest.raises(HF.IncompatibleSetup):
            HF.load_json_object(hj)


# ============================================================================================== KnowLine Gen1 / Gen1.5 / Gen2, Copernicus
KL_SRC = {"knowline31-gen1": 0.6944, "knowline31-gen1.5": 0.6944, "knowline31-gen2": 0.7874}
SC = {"type": "score", "instructions": "Rate it.", "criteria": ["low", "mid", "high"]}
NO = {"type": "noul", "instructions": "Refund?"}


def _kl_backend(d, family, **kw):
    return V.VllmReadoutBackend(d, family=family, name=family, base_url="http://127.0.0.1:9", tokenizer=FakeLabelTok(), **kw)


def _kl_rows(be):
    return {k: (e.payload.ids, e.payload.letter_ids, e.payload.temperature)
            for k, e in be.encoder.encode_request("Customer: broken.", {"s": SC, "n": NO}).items()}


@pytest.mark.parametrize("family", list(KL_SRC))
def test_knowline_temperatures_scored_dir_and_fallback(family, tmp_path):
    ref = V.ReadoutEncoder(FakeLabelTok(), V.load_family_config(family))            # the built-in front end (golden path)
    want = {k: (e.payload.ids, e.payload.letter_ids, e.payload.temperature)
            for k, e in ref.encode_request("Customer: broken.", {"s": SC, "n": NO}).items()}
    fb = _kl_backend(tmp_path, family)                                              # no temperatures.json: the release's file
    assert fb.head_files["temperatures.json"]["origin"] == "source"
    assert fb.head_files["temperatures.json"]["sha256"] == HF.SOURCES[KL.FRONTENDS[family].head_source].sha256["temperatures.json"]
    assert _kl_rows(fb) == want and want["s"][2] == KL_SRC[family] and want["n"][2] == 1.0
    own = tmp_path / "own"
    own.mkdir()
    (own / "temperatures.json").write_text(json.dumps({"score": 0.5, "noul": 1.25}))
    be = _kl_backend(own, family)
    assert be.head_files["temperatures.json"]["origin"] == "model"
    rows = _kl_rows(be)
    assert rows["s"][2] == 0.5 and rows["n"][2] == 1.25 and rows["s"][0] == want["s"][0]   # same prompt, its own temperatures


@pytest.mark.parametrize("family", list(KL_SRC))
@pytest.mark.parametrize("raw", ['{"score": -1}', '{"score": "0.7"}', '{"score": true}', '{"box": 1.0}', '[0.7]', '{"score": NaN}',
                                 'score=0.7'])
def test_knowline_temperatures_wrong_schema_refused(family, raw, tmp_path):
    (tmp_path / "temperatures.json").write_text(raw)
    with pytest.raises(HF.IncompatibleSetup, match=r"^incompatible setup: .*temperatures.json \(model\)"):
        _kl_backend(tmp_path, family)


@pytest.mark.parametrize("family", list(KL_SRC))
def test_knowline_missing_source_refused(family, tmp_path, no_bundle):
    with pytest.raises(HF.IncompatibleSetup, match=r"no temperatures.json and no source head directory.*" + KL.FRONTENDS[family].source[:20]):
        _kl_backend(tmp_path, family)


def test_copernicus_reads_no_head_file(tmp_path, no_bundle):
    (tmp_path / "temperatures.json").write_text('{"score": 0.5}')                  # not a head file of this setup: not read
    be = _kl_backend(tmp_path, "copernicus31")
    assert be.head_files == {} and be.cfg.temperatures == {}
    assert {r[2] for r in _kl_rows(be).values()} == {1.0}
    assert "copernicus-31b" in HF.NO_HEAD_FILES and not KL.COPERNICUS31.head_source


# ============================================================================================== Turion v2 / Logits Sigma v5
def _ts_rows(enc):
    out = {}
    for k, e in enc.encode_request("A state", {"c": CHOICE, "n": NOUL, "s": SCORE}).items():
        p = e.payload
        out[k] = (p.ids, p.code_ids, p.temperature, p.reverse_ids, p.deterministic)
    return out


@pytest.mark.parametrize("family", ["turion", "sigma"])
def test_turion_sigma_fallback_equals_the_source(family, tmp_path):
    enc = TS.NativeEncoder(CodeTok(), family, tmp_path)
    names = {"turion": {"calibration.json", "prompt_config.json"}, "sigma": {"merge.json"}}[family]
    assert {n: h["origin"] for n, h in enc.head_files.items()} == {n: "source" for n in names}
    assert _ts_rows(enc) == _ts_rows(TS.NativeEncoder(CodeTok(), family))     # = the template path the goldens pin
    for n in names:                                                              # the source's own bytes: origin model, same rows
        shutil.copy(HF.BUNDLED_ROOT / TS.HEAD_SOURCES[family] / n, tmp_path / n)
    own = TS.NativeEncoder(CodeTok(), family, tmp_path)
    assert {h["origin"] for h in own.head_files.values()} == {"model"} and _ts_rows(own) == _ts_rows(enc)


def test_turion_own_calibration_replaces_the_temperatures(tmp_path):
    (tmp_path / "calibration.json").write_text(json.dumps({"temperatures": {"choice": 1.5}, "model_name": "ft"}))
    enc = TS.NativeEncoder(CodeTok(), "turion", tmp_path)
    assert enc.head_files["calibration.json"]["origin"] == "model" and enc.head_files["prompt_config.json"]["origin"] == "source"
    assert enc.temperatures == {"choice": 1.5}                                   # predictor.from_dir: replaced, not merged
    rows = _ts_rows(enc)
    assert rows["c"][2] == 1.5 and rows["n"][2] == 1.0 and rows["s"][2] == 1.0


@pytest.mark.parametrize("name,raw,why", [
    ("calibration.json", '{"model_name": "x"}', "temperatures must map"),
    ("calibration.json", '{"temperatures": {"choice": 0}}', "temperatures must map"),
    ("calibration.json", '{"temperatures": {"choice:2": 1.1}}', "temperatures must map"),
    ("calibration.json", '[1]', "JSON object"),
    ("prompt_config.json", '{"layout": "v1", "max_slots": 255, "repeat_max_chars": 12000}', "layout v2"),
    ("prompt_config.json", '{"layout": "v2", "repeat_max_chars": 12000}', "layout v2"),        # max_slots defaults to 16
    ("prompt_config.json", '{"layout": "v2", "max_slots": 255, "repeat_max_chars": 12000, "x": 1}', "unknown prompt_config"),
    ("prompt_config.json", '{"layout": "v2", "max_slots": 255, "repeat_max_chars": 0}', "layout v2"),
])
def test_turion_wrong_schema_refused(name, raw, why, tmp_path):
    (tmp_path / name).write_text(raw)
    with pytest.raises(HF.IncompatibleSetup, match=f"^incompatible setup: .*{name} \\(model\\): .*{why}"):
        TS.NativeEncoder(CodeTok(), "turion", tmp_path)


def test_turion_prompt_config_defaults_like_the_author(tmp_path):
    (tmp_path / "prompt_config.json").write_text('{"layout": "v2", "max_slots": 255, "repeat_max_chars": 12000}')
    assert TS.NativeEncoder(CodeTok(), "turion", tmp_path).head_files["prompt_config.json"]["origin"] == "model"


@pytest.mark.parametrize("raw,why", [('{"decision_config": {"layout": "v1"}}', "layout v5"), ('{"decision_config": {}}', "layout v5"),
                                     ('{"decision_config": {"layout": "v5", "bidirectional": true}}', "layout v5"),
                                     ('{"base": "x"}', "no decision_config"), ('"v5"', "JSON object")])
def test_sigma_wrong_schema_refused(raw, why, tmp_path):
    (tmp_path / "merge.json").write_text(raw)
    with pytest.raises(HF.IncompatibleSetup, match=f"^incompatible setup: .*merge.json \\(model\\): .*{why}"):
        TS.NativeEncoder(CodeTok(), "sigma", tmp_path)


def test_sigma_own_merge_json(tmp_path):
    (tmp_path / "merge.json").write_text('{"decision_config": {"layout": "v5", "bidirectional": false}, "scale": 1.0}')
    enc = TS.NativeEncoder(CodeTok(), "sigma", tmp_path)
    assert enc.head_files["merge.json"]["origin"] == "model" and _ts_rows(enc) == _ts_rows(TS.NativeEncoder(CodeTok(), "sigma"))


@pytest.mark.parametrize("family,name", [("turion", "calibration.json"), ("sigma", "merge.json")])
def test_turion_sigma_missing_source_refused(family, name, tmp_path, no_bundle):
    with pytest.raises(HF.IncompatibleSetup, match=f"no {name} and no source head directory"):
        TS.NativeEncoder(CodeTok(), family, tmp_path)


# ============================================================================================== Qwen line: jeffan27, cerno, d3u, WeMM-JEV
def _stub(name):
    be = object.__new__(qwen35.Qwen35Backend)
    be.head_files, be.name = {}, name
    return be


J_DM = json.loads((FIX / "natives/jeffan27_dm_config.json").read_text())
C_DEC = json.loads((FIX / "natives/cerno_decider_config.json").read_text())
U_DC = json.loads((FIX / "natives/d3u_decision_config.json").read_text())
W_DC = json.loads((FIX / "natives/wemm_decision_config.json").read_text())


def test_qwen_head_source_keys():
    assert qwen35.HEAD_SOURCES == {"jeffan27": "jeffan-27b-1211", "cerno": "cerno-27b-v1.1", "d3u": "d3-ultra"}
    assert qwen35.D3_HEAD_SOURCES == {"wemm-jev-27b": "wemm-jev-27b"}
    assert registry.get("wemm-jev-27b").factory.__name__ == "_wemm"


@pytest.mark.parametrize("family,name,check,good,bad", [
    ("jeffan27", "dm_config.json", "jeffan27_check_dm", J_DM,
     [{**J_DM, "attention": "causal"}, {**J_DM, "reads": 2}, {k: v for k, v in J_DM.items() if k != "layout"},
      {**J_DM, "loop": "24-35"}]),
    ("cerno", "decider_config.json", "cerno_check_decider", C_DEC,
     [{**C_DEC, "attention": "noncausal"}, {**C_DEC, "temperature": 0}, {**C_DEC, "temperature": "1.059"},
      {**C_DEC, "read_twice_tokens": -1}, {**C_DEC, "read_twice_tokens": 3000.5}, {**C_DEC, "neutralize_none": "yes"}]),
])
def test_qwen_json_head_files(family, name, check, good, bad, tmp_path, no_bundle):
    from engine import qwen_natives as N
    real = HF.SOURCES[qwen35.HEAD_SOURCES[family]]
    shutil.copytree(ROOT / "engine/head_sources" / real.key, no_bundle / real.key)    # the real bundle, in a tmp root
    fn = getattr(N, check)
    be = _stub(family)
    assert be._json_head_file(tmp_path, real, name, None, fn) == good                  # fallback: the source's pinned file
    assert be.head_files[name]["origin"] == "source" and be.head_files[name]["sha256"] == real.sha256[name]
    (tmp_path / name).write_text(json.dumps(good))
    assert _stub(family)._json_head_file(tmp_path, real, name, None, fn) == good
    for b in bad:
        (tmp_path / name).write_text(json.dumps(b))
        with pytest.raises(HF.IncompatibleSetup, match=f"^incompatible setup: .*{name} \\(model\\)"):
            _stub(family)._json_head_file(tmp_path, real, name, None, fn)
    (tmp_path / name).unlink()
    shutil.rmtree(no_bundle / real.key)
    with pytest.raises(HF.IncompatibleSetup, match=f"no {name} and no source head directory.*{real.spec[:16]}"):
        _stub(family)._json_head_file(tmp_path, real, name, None, fn)


def _d3_dir(d, dc=None, readout=("F32", (255, 64)), hidden=64):
    d.mkdir(exist_ok=True)
    (d / "config.json").write_text(json.dumps({"text_config": {"hidden_size": hidden}}))
    if dc is not None:
        (d / "decision_config.json").write_text(json.dumps(dc))
    if readout is not None:
        write_safetensors(d / "readout.safetensors", {"weight": readout})
    return d


@pytest.mark.parametrize("key,dc", [("d3-ultra", U_DC), ("wemm-jev-27b", W_DC)])
def test_d3_head_files(key, dc, tmp_path, monkeypatch):
    src_dir = _d3_dir(tmp_path / "src", None)                                     # a stand-in for the start's readout (tiny)
    pins = {**HF.SOURCES[key].sha256, "readout.safetensors": HF.sha256_file(src_dir / "readout.safetensors")}
    src = HF.Source(key, HF.SOURCES[key].spec, pins, HF.SOURCES[key].bundled)
    # the scored model's own files
    own = _d3_dir(tmp_path / "own", dc)
    be = _stub(key)
    cfg, kw = be._d3_head_files(own, src, None)
    assert cfg == dc and kw == {"decision_cfg": dc, "readout_path": own / "readout.safetensors"}
    assert {n: h["origin"] for n, h in be.head_files.items()} == {"decision_config.json": "model", "readout.safetensors": "model"}
    # nothing shipped: decision_config.json from the engine's pinned copy, readout from the source dir
    ft = _d3_dir(tmp_path / "ft", None, readout=None)
    be = _stub(key)
    cfg, kw = be._d3_head_files(ft, src, src_dir)
    assert cfg == dc and kw["readout_path"] == src_dir / "readout.safetensors"
    assert be.head_files["decision_config.json"]["path"] == str(HF.BUNDLED_ROOT / key / "decision_config.json")
    assert {h["origin"] for h in be.head_files.values()} == {"source"}
    monkeypatch.setenv(HF.ENV_HEAD_DIR, str(src_dir))
    assert _stub(key)._d3_head_files(ft, src, None)[1]["readout_path"] == src_dir / "readout.safetensors"
    monkeypatch.delenv(HF.ENV_HEAD_DIR)
    # no source readout given: refused (binary head files are not bundled)
    with pytest.raises(HF.IncompatibleSetup, match=f"no readout.safetensors and no source head directory.*{src.spec[:12]}"):
        _stub(key)._d3_head_files(ft, src, None)
    # a source dir whose decision_config.json is not the pinned file is refused (never used because it is there)
    (src_dir / "decision_config.json").write_text(json.dumps(dc))
    with pytest.raises(HF.IncompatibleSetup, match="is not .*'s decision_config.json"):
        _stub(key)._d3_head_files(ft, src, src_dir)
    (src_dir / "decision_config.json").unlink()
    # the real pin: a stand-in readout is not the start's file
    with pytest.raises(HF.IncompatibleSetup, match="is not .*'s readout.safetensors"):
        _stub(key)._d3_head_files(ft, HF.SOURCES[key], src_dir)
    # an allowed dtype other than fp32 is accepted (computed in fp32 like the start)
    _d3_dir(tmp_path / "bf", dc, readout=("BF16", (255, 64)))
    _stub(key)._d3_head_files(tmp_path / "bf", src, None)
    # wrong shape / extra tensor / wrong schema
    for name, kwargs in (("rows", {"readout": ("F32", (254, 64))}), ("hidden", {"readout": ("F32", (255, 63))}),
                         ("int8", {"readout": ("I8", (255, 64))})):
        d = _d3_dir(tmp_path / name, dc, **kwargs)
        with pytest.raises(HF.IncompatibleSetup, match=r"readout.safetensors \(model\)"):
            _stub(key)._d3_head_files(d, src, None)
    d = _d3_dir(tmp_path / "extra", dc, readout=None)
    write_safetensors(d / "readout.safetensors", {"weight": ("F32", (255, 64)), "bias": ("F32", (255,))})
    with pytest.raises(HF.IncompatibleSetup, match="not one 'weight'"):
        _stub(key)._d3_head_files(d, src, None)
    other = "noncausal_full_attention" if key == "d3-ultra" else "prefix_bidir"
    for bad in ({**dc, "attention_mode": other}, {**dc, "codes": dc["codes"][:-1]}, {**dc, "format_id": "x"},
                {**dc, "readout_dtype": "bfloat16"}, {**dc, "temperature": -1.0}, {**dc, "token_ids": dc["token_ids"][:3]}):
        d = _d3_dir(tmp_path / "bad", bad)
        with pytest.raises(HF.IncompatibleSetup, match=r"decision_config.json \(model\)"):
            _stub(key)._d3_head_files(d, src, None)


def _natives_tok():
    root = os.environ.get("NATIVES_TOKENIZER_DIR")
    if not root:
        pytest.skip("NATIVES_TOKENIZER_DIR not set")
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    return Path(root)


def test_backend_constructors_fall_back_with_equal_numerics(tmp_path, monkeypatch):
    """Qwen35Backend(jeffan27 / cerno / d3u / d3 wemm-jev-27b) on CPU, tiny random weights, real tokenizers: a model dir without
    its head files is served with the start's files and reads the same prompt rows, readout and temperature as with them."""
    root = _natives_tok()
    import torch
    from safetensors.torch import save_file
    from engine import qwen_natives as N
    from tests.test_qwen38_template import _write_tiny_checkpoint
    from tests.test_qwen_natives import CH, NO as QNO, J_CFG, C_CFG, _write_cerno_like

    def tokfiles(d, sub):
        for f in Path(root, sub).iterdir():
            (d / f.name).write_bytes(f.read_bytes())

    monkeypatch.setattr(N, "check_text_stack", lambda cfg: None)
    kw = dict(device="cpu", linear="bf16", compile="0", gva="0")

    # jeffan27: dm_config.json
    j = tmp_path / "j"
    j.mkdir()
    _write_tiny_checkpoint(j, torch, vocab=248320)
    tokfiles(j, "qwen38-jeffan")
    cfg = json.loads((j / "config.json").read_text())
    (j / "config.json").write_text(json.dumps({**cfg, "architectures": ["Qwen3_5ForCausalLM"], "jeffan_loop": J_CFG["jeffan_loop"]}))
    be = qwen35.Qwen35Backend(j, family="jeffan27", **kw)
    assert be.head_files["dm_config.json"]["origin"] == "source"
    shutil.copy(HF.BUNDLED_ROOT / "jeffan-27b-1211/dm_config.json", j / "dm_config.json")
    be2 = qwen35.Qwen35Backend(j, family="jeffan27", **kw)
    assert be2.head_files["dm_config.json"]["origin"] == "model"
    assert be.encode("Ticket #1042", CH).payload == be2.encode("Ticket #1042", CH).payload
    assert torch.equal(be.engine.readout, be2.engine.readout)

    # cerno: decider_config.json (temperature 1.059, read twice <= 3000)
    c = tmp_path / "c"
    c.mkdir()
    _write_cerno_like(c, torch)
    tokfiles(c, "qwen38-jeffan")
    (c / "config.json").write_text(json.dumps({**json.loads((c / "config.json").read_text()), "architectures": ["Qwen3_5ForCausalLM"],
                                               "quantization_config": C_CFG["quantization_config"]}))
    from safetensors.torch import load_file
    ts = load_file(str(c / "model.safetensors"))
    ts["lm_head.weight"] = torch.randn(248320, 64).to(torch.bfloat16)
    ts["model.language_model.embed_tokens.weight"] = torch.randn(248320, 64).to(torch.bfloat16)
    save_file(ts, str(c / "model.safetensors"))
    bc = qwen35.Qwen35Backend(c, family="cerno", **kw)
    assert bc.head_files["decider_config.json"]["origin"] == "source" and bc._tmpl.temperature == 1.059
    (c / "decider_config.json").write_text(json.dumps(C_DEC))
    bc2 = qwen35.Qwen35Backend(c, family="cerno", **kw)
    assert bc2.head_files["decider_config.json"]["origin"] == "model"
    assert bc.encode_rows("hey", {"k": CH})["k"].payload == bc2.encode_rows("hey", {"k": CH})["k"].payload
    assert bc.engine.temperature == bc2.engine.temperature == 1.059
    (c / "decider_config.json").write_text(json.dumps({**C_DEC, "attention": "noncausal"}))
    with pytest.raises(HF.IncompatibleSetup, match=r"decider_config.json \(model\)"):
        qwen35.Qwen35Backend(c, family="cerno", **kw)

    # d3u and WeMM (family d3): decision_config.json + readout.safetensors
    for family, name, dc, sub in (("d3u", "d3-ultra", U_DC, "d3-ultra"), ("d3", "wemm-jev-27b", W_DC, "d3-ultra")):
        u = tmp_path / name
        u.mkdir()
        _write_tiny_checkpoint(u, torch, stock=False, vocab=248320, prefix="language_model.")
        tokfiles(u, sub)
        save_file({"weight": torch.randn(255, 64)}, str(u / "readout.safetensors"))
        (u / "decision_config.json").write_text(json.dumps(dc))
        own = qwen35.Qwen35Backend(u, family=family, name=name, **kw)
        assert {h["origin"] for h in own.head_files.values()} == {"model"}
        src = tmp_path / (name + "-src")
        src.mkdir()
        (u / "readout.safetensors").rename(src / "readout.safetensors")
        (u / "decision_config.json").unlink()
        real = HF.SOURCES[name]
        monkeypatch.setitem(HF.SOURCES, name, HF.Source(name, real.spec, {**real.sha256, "readout.safetensors":
                                                                        HF.sha256_file(src / "readout.safetensors")}, real.bundled))
        with pytest.raises(HF.IncompatibleSetup, match="no readout.safetensors and no source head directory"):
            qwen35.Qwen35Backend(u, family=family, name=name, **kw)
        fb = qwen35.Qwen35Backend(u, family=family, name=name, head_dir=src, **kw)
        assert {h["origin"] for h in fb.head_files.values()} == {"source"}
        assert torch.equal(fb.engine.readout, own.engine.readout) and fb.engine.temperature == own.engine.temperature
        assert fb._codes == own._codes == dc["codes"]
        a = fb.encode_rows("The light is red.", {"a": CH, "b": QNO}) if family == "d3u" else {"a": fb.encode("The light is red.", CH)}
        b = own.encode_rows("The light is red.", {"a": CH, "b": QNO}) if family == "d3u" else {"a": own.encode("The light is red.", CH)}
        assert {k: (e.payload, e.aux, e.temperature) for k, e in a.items()} == {k: (e.payload, e.aux, e.temperature) for k, e in b.items()}
