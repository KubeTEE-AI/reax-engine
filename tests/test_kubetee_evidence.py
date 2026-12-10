# SPDX-License-Identifier: MIT
"""CPU tests of reax14/kubetee_evidence.py (the KubeTEE evidence route).

The normative constructions are pinned by the same known-answer vectors as the SGLang route this module was ported from:
JCS (RFC 8785 subset), the epoch statement hashed into REPORTDATA, the Layer-2 signature input, RFC 8032 Ed25519, the
X.509 walk (cross-checked against the openssl CLI), the fresh per-nonce REPORTDATA and NVAT digest, and the InitData
document. On top: the NVML ctypes struct layouts, the GPU collector's fail-closed checks against a fake NVML, and the
route's statuses with the attestation agent mocked as a loopback HTTP server. No GPU, no network beyond 127.0.0.1.
"""
from __future__ import annotations

import base64
import ctypes
import gzip
import hashlib
import importlib.util
import json
import subprocess
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

R14 = Path(__file__).resolve().parents[1] / "reax14"


def _load():
    spec = importlib.util.spec_from_file_location("kubetee_evidence_under_test", R14 / "kubetee_evidence.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def ke():
    return _load()  # fresh module state (epoch, counter, keypair) per test


def openssl(*args):
    return subprocess.run(("openssl", *map(str, args)), check=True, capture_output=True).stdout


def self_signed(tmp_path: Path, keytype: str = "rsa", name: str = "cert") -> bytes:
    openssl("req", "-x509", "-newkey", keytype, "-keyout", tmp_path / f"{name}.key", "-out", tmp_path / f"{name}.pem",
            "-days", "2", "-nodes", "-subj", "/CN=reax-engine-backend")
    return (tmp_path / f"{name}.pem").read_bytes()


# ------------------------------------------------------------------------------------------------ known answers
def test_jcs_kats(ke):
    assert ke.jcs({"a": "b"}) == '{"a":"b"}'
    assert ke.jcs(()) == "[]"
    assert ke.jcs(("c", "b", "a")) == '["c","b","a"]'
    assert ke.jcs({"b": "2", "a": "1"}) == '{"a":"1","b":"2"}'
    assert ke.jcs({"a": "x\ny"}) == '{"a":"x\\ny"}'
    # Keys sort by UTF-16 code units, not code points (RFC 8785 section 3.2.3).
    assert ke.jcs({" ": "a", "\U0001D400": "b"}) == '{" ":"a","\U0001D400":"b"}'
    assert ke.jcs({"a": " ", " ": "\U0001D400"}) == '{"a":" "," ":"\U0001D400"}'
    for bad in (5, 5.5, True, None):
        with pytest.raises(TypeError):
            ke.jcs(bad)


def test_statement_and_report_data_kats(ke):
    keyset_digest = "sha256:" + "ab" * 32
    statement = ke.jcs({
        "epoch_id": "1700000000000000000-1",
        "issued_at": "2026-11-24T12:00:00Z",
        "valid_until": "2026-11-24T12:05:00Z",
        "keyset_digest": keyset_digest,
        "purpose": ke.PURPOSE,
    })
    assert statement == (
        '{"epoch_id":"1700000000000000000-1",'
        '"issued_at":"2026-11-24T12:00:00Z",'
        f'"keyset_digest":"{keyset_digest}",'
        f'"purpose":"{ke.PURPOSE}",'
        '"valid_until":"2026-11-24T12:05:00Z"}'
    )
    rd = ke.report_data(statement)
    assert rd.hex() == "7e779a9b03bee463a2ef333f4387d8bf364470b5b8964101f4e77da107a88e0d" + "00" * 32


def test_signature_input_kat(ke):
    sig_in = ke.signature_input(base64.b64encode(b"hello-quote").decode(), "ab" * 32, "1700000000000000000-1", 7)
    assert sig_in == (hashlib.sha256(b"hello-quote").digest() + hashlib.sha256(bytes.fromhex("ab" * 32)).digest()
                      + b"1700000000000000000-1" + (7).to_bytes(8, "big"))
    assert sig_in.hex().startswith("ea00fd958854a303e798402c0c005cf8b136fc17dfab261f6142d02e71adc622")
    assert len(sig_in) == 93
    with pytest.raises(ValueError):
        ke.signature_input("x", "zz", "e", 0)


@pytest.mark.parametrize("seed_hex,msg_hex,pub_hex,sig_hex", [
    ("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60", "",
     "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
     "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"),
    ("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb", "72",
     "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
     "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"),
])
def test_ed25519_rfc8032_vectors(ke, seed_hex, msg_hex, pub_hex, sig_hex):
    seed, msg = bytes.fromhex(seed_hex), bytes.fromhex(msg_hex)
    assert ke.ed25519_public_key(seed) == bytes.fromhex(pub_hex)
    sig = ke.ed25519_sign(seed, msg)
    assert sig == bytes.fromhex(sig_hex)
    assert ke.ed25519_verify(bytes.fromhex(pub_hex), msg, sig)
    assert not ke.ed25519_verify(bytes.fromhex(pub_hex), b"x", sig)


def test_serving_signer_is_openssl_and_matches_rfc8032(ke):
    # The serving path signs through libcrypto (constant time); deterministic Ed25519 gives the same bytes.
    seed = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
    signer = ke._ed25519()
    assert signer.public_key(seed).hex() == "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"
    assert signer.sign(seed, b"").hex() == (
        "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b")
    for msg in (b"x", b"\x00" * 93, bytes(range(256))):
        assert signer.sign(seed, msg) == ke.ed25519_sign(seed, msg)
    keypair = ke._TeeKeypair(seed)
    assert keypair.sign(b"m") == ke.ed25519_sign(seed, b"m")
    assert keypair.x == base64.urlsafe_b64encode(ke.ed25519_public_key(seed)).decode().rstrip("=")


@pytest.mark.parametrize("keytype", ["rsa", "ed25519"])
def test_x509_walk_matches_openssl(ke, tmp_path, keytype):
    cert_pem = self_signed(tmp_path, keytype)
    spki_tlv, not_after = ke.cert_spki_and_not_after(cert_pem)
    pub_pem = openssl("x509", "-in", tmp_path / "cert.pem", "-pubkey", "-noout")
    (tmp_path / "pub.pem").write_bytes(pub_pem)
    assert spki_tlv == openssl("pkey", "-pubin", "-outform", "DER", "-in", tmp_path / "pub.pem")
    enddate = openssl("x509", "-in", tmp_path / "cert.pem", "-enddate", "-noout").decode().strip().split("=", 1)[1]
    assert not_after == time.strftime("%Y-%m-%dT%H:%M:%SZ", time.strptime(enddate, "%b %d %H:%M:%S %Y %Z"))


def test_fresh_report_data_and_nvat(ke):
    nonce = bytes.fromhex("cd" * 32)
    rd = ke.report_data_fresh('{"a":"b"}', nonce)
    assert rd[:32] == hashlib.sha256(b'{"a":"b"}').digest() and rd[32:] == nonce
    with pytest.raises(ValueError):
        ke.report_data_fresh("{}", b"\x00" * 31)
    dev = ke._GpuDevice("BLACKWELL", "GPU-1", b"\x11\x00" + b"body",
                        "-----BEGIN CERTIFICATE-----\nAB\n-----END CERTIFICATE-----\n")
    js = ke._gpus_nvat_json([dev], nonce)
    assert js == ('[{"arch":"BLACKWELL","certificate":"-----BEGIN CERTIFICATE-----\\nAB'
                  '\\n-----END CERTIFICATE-----\\n","evidence":"EQBib2R5","nonce":"' + "cd" * 32 + '"}]')
    assert ke._evidence_digest(js, nonce) == "sha256:" + hashlib.sha256(js.encode() + b"\x00" + nonce).hexdigest()
    assert ke._evidence_digest(js, b"\x00" * 32) != ke._evidence_digest(js, nonce)


def test_initdata_document(ke, monkeypatch, tmp_path):
    toml = ('algorithm = "sha384"\nversion = "0.1.0"\n\n[data]\n'
            'role = "image-gen"\n"policy.rego" = \'\'\'\npackage kubetee\n\'\'\'\n')
    blob = base64.urlsafe_b64encode(gzip.compress(toml.encode())).decode().rstrip("=")
    monkeypatch.delenv("KUBETEE_INITDATA_B64", raising=False)
    monkeypatch.setattr(ke, "_INITDATA_TOML_PATH", str(tmp_path / "absent.toml"))
    assert ke.load_initdata_text() is None and ke.vm_config() is None
    monkeypatch.setenv("KUBETEE_INITDATA_B64", blob)
    cfg = ke.vm_config()
    sha = hashlib.sha384(toml.encode()).hexdigest()
    assert cfg["initdata_toml"] == toml and cfg["initdata_sha384"] == sha == cfg["mrconfigid"]
    assert cfg["role"] == "image-gen" and cfg["files"] == {"policy.rego": "package kubetee\n"}
    monkeypatch.delenv("KUBETEE_INITDATA_B64")
    (tmp_path / "initdata.toml").write_text(toml)
    monkeypatch.setattr(ke, "_INITDATA_TOML_PATH", str(tmp_path / "initdata.toml"))
    assert ke.load_initdata_text() == toml


# ------------------------------------------------------------------------------------------------ NVML (ctypes)
def test_nvml_struct_layouts_match_nvml_h(ke):
    # nvml.h / NVIDIA pynvml: three uints, 32-byte nonce, 0x2000 report, 0x1000 CEC report.
    r = ke.NvmlConfComputeGpuAttestationReport
    assert (r.nonce.offset, r.attestationReport.offset, r.cecAttestationReport.offset) == (12, 44, 44 + 0x2000)
    assert ctypes.sizeof(r) == 12 + 0x20 + 0x2000 + 0x1000
    c = ke.NvmlConfComputeGpuCertificate
    assert (c.certChain.offset, c.attestationCertChain.offset) == (8, 8 + 0x1000)
    assert ctypes.sizeof(c) == 8 + 0x1000 + 0x1400


class FakeNvmlLib:
    """Stands in for libnvidia-ml.so.1 behind _CtypesNvml (same entry points, same out-parameters)."""

    def __init__(self, count=1, echo=True, cert=b"-----BEGIN CERTIFICATE-----\nAB\n-----END CERTIFICATE-----\n"):
        self.count, self.echo, self.cert, self.calls = count, echo, cert, []

    def nvmlInitWithFlags(self, flags):
        self.calls.append("init")
        return 0

    def nvmlShutdown(self):
        self.calls.append("shutdown")
        return 0

    def nvmlDeviceGetCount_v2(self, out):
        out._obj.value = self.count
        return 0

    def nvmlDeviceGetHandleByIndex_v2(self, index, out):
        out._obj.value = 0x1000 + index.value
        return 0

    def nvmlDeviceGetUUID(self, handle, buf, size):
        buf.value = f"GPU-{handle.value:x}".encode()
        return 0

    def nvmlDeviceGetConfComputeGpuAttestationReport(self, handle, ref):
        rep = ref._obj
        nonce = bytes(rep.nonce) if self.echo else b"\x00" * 32
        body = b"\x11\xe0\x00\x00" + nonce + b"signed-measurements"
        ctypes.memmove(rep.attestationReport, body, len(body))
        rep.attestationReportSize = len(body)
        return 0

    def nvmlDeviceGetConfComputeGpuCertificate(self, handle, ref):
        cert = ref._obj
        ctypes.memmove(cert.attestationCertChain, self.cert, len(self.cert))
        cert.attestationCertChainSize = len(self.cert)
        return 0

    def nvmlErrorString(self, ret):
        return b"fake error"


def test_gpu_collector_binds_the_nonce(ke, monkeypatch):
    lib = FakeNvmlLib(count=1)
    monkeypatch.setattr(ke, "_load_nvml", lambda: ke._CtypesNvml(lib))
    nonce = bytes.fromhex("ab" * 32)
    [dev] = ke._collect_gpu_evidence(nonce)
    assert dev.evidence[4:36] == nonce and dev.uuid == "GPU-1000" and dev.arch == "BLACKWELL"
    assert dev.certificate.startswith("-----BEGIN CERTIFICATE-----")
    assert lib.calls == ["init", "shutdown"]


def test_gpu_collector_fails_closed(ke, monkeypatch):
    nonce = bytes.fromhex("ab" * 32)
    lib = FakeNvmlLib(echo=False)
    monkeypatch.setattr(ke, "_load_nvml", lambda: ke._CtypesNvml(lib))
    with pytest.raises(RuntimeError, match="binds nonce"):
        ke._collect_gpu_evidence(nonce)
    assert lib.calls == ["init", "shutdown"]  # NVML shut down on the failure path too
    monkeypatch.setattr(ke, "_load_nvml", lambda: ke._CtypesNvml(FakeNvmlLib(count=8)))
    with pytest.raises(RuntimeError, match="expected 1 GPUs, NVML reports 8"):
        ke._collect_gpu_evidence(nonce)

    def no_nvml():
        raise OSError("libnvidia-ml.so.1: cannot open shared object file")
    monkeypatch.setattr(ke, "_load_nvml", no_nvml)
    with pytest.raises(RuntimeError, match="NVML unavailable"):
        ke._collect_gpu_evidence(nonce)


# ------------------------------------------------------------------------------------------------ route (AA mocked)
class FakeAgent:
    """Loopback stand-in for the attestation agent's GET /aa/evidence."""

    def __init__(self, status=200):
        self.requests = []
        agent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                url = urlsplit(self.path)
                agent.requests.append((url.path, parse_qs(url.query)))
                if status != 200:
                    self.send_response(status)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                rd = parse_qs(url.query)["runtime_data"][0]
                # The fake quote carries the requested REPORTDATA, so tests can check the binding.
                body = json.dumps({"quote": base64.b64encode(b"QUOTE:" + rd.encode()).decode(),
                                   "cc_eventlog": "AAAA"}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def wired(ke, monkeypatch, tmp_path):
    """Module with a serving certificate, a fixed tee-pubkey seed and a loopback agent."""
    cert = self_signed(tmp_path)
    ke.configure(str(tmp_path / "cert.pem"))
    ke._keypair = ke._TeeKeypair(bytes.fromhex("11" * 32))
    agent = FakeAgent()
    monkeypatch.setattr(ke, "_AA_BASE", agent.base)
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")  # must be ignored: the agent is reached directly
    yield ke, agent, cert
    agent.close()


def test_route_epoch_envelope(wired):
    ke, agent, _ = wired
    status, env = ke.handle_request("role=nim-terminator")
    assert status == HTTPStatus.OK
    assert env["role"] == ke.DEFAULT_ROLE and env["subject"] == ke.SUBJECT and env["tee"] == "tdx"
    assert env["signature"] == "" and env["counter"] == 0
    assert env["bindings"]["keyset_digest"] == "sha256:" + hashlib.sha256(ke.jcs(env["keyset"]).encode()).hexdigest()
    assert env["keyset"]["tls_public_keys"][0]["domain"] == "reax-engine-backend"
    assert any(k["name"] == "tee-pubkey" for k in env["keyset"]["signing_keys"])
    rd = base64.b64decode(env["report_data"])
    assert rd == ke.report_data(env["report_data_statement"])
    # The agent was asked for exactly this REPORTDATA.
    [(path, q)] = agent.requests
    assert path == "/aa/evidence" and q["encoding"] == ["base64"]
    assert ke._b64u_decode(q["runtime_data"][0]) == rd
    assert set(env["evidence"]) == {"quote", "quote_report_data", "event_log", "vm_config"}
    # The epoch is cached: a second call does not mint again.
    ke.handle_request("")
    assert len(agent.requests) == 1


def test_route_signed_counter(wired):
    ke, _, _ = wired
    nonce = "AB" * 32  # case-insensitive, normalized to lower
    _, first = ke.handle_request(f"nonce={nonce}")
    _, second = ke.handle_request(f"nonce={nonce}&role=nim-terminator")
    assert (first["counter"], second["counter"]) == (1, 2)
    pub = ke.ed25519_public_key(bytes.fromhex("11" * 32))
    for env in (first, second):
        sig_in = ke.signature_input(env["quote"], nonce.lower(), env["epoch_id"], env["counter"])
        assert ke.ed25519_verify(pub, sig_in, base64.b64decode(env["signature"]))


def test_route_counter_is_atomic_across_threads(wired):
    ke, _, _ = wired
    ke.handle_request("")  # mint once
    counters, nonce = [], "cd" * 32
    threads = [threading.Thread(target=lambda: counters.append(ke.handle_request(f"nonce={nonce}")[1]["counter"]))
               for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(counters) == list(range(1, 17))


def test_route_refusals(wired):
    ke, agent, _ = wired
    assert ke.handle_request("role=other") == (HTTPStatus.NOT_FOUND, {"error": "unknown role"})
    for bad in ("nonce=", "nonce=zz", "nonce=" + "a" * 63, "nonce=" + "a" * 65):
        status, body = ke.handle_request(bad)
        assert status == HTTPStatus.BAD_REQUEST and body == {"error": "nonce must be exactly 64 hex characters"}
    assert agent.requests == []  # refused before any evidence is requested


def test_route_fails_closed(ke, monkeypatch, tmp_path):
    # No serving certificate: 503, the agent is never asked.
    agent = FakeAgent()
    monkeypatch.setattr(ke, "_AA_BASE", agent.base)
    status, body = ke.handle_request("")
    assert status == HTTPStatus.SERVICE_UNAVAILABLE and "serving certificate unavailable" in body["error"]
    assert agent.requests == []
    agent.close()
    # Agent answers 500: 503 and no envelope.
    self_signed(tmp_path)
    ke.configure(str(tmp_path / "cert.pem"))
    failing = FakeAgent(status=500)
    monkeypatch.setattr(ke, "_AA_BASE", failing.base)
    status, body = ke.handle_request("")
    assert status == HTTPStatus.SERVICE_UNAVAILABLE and set(body) == {"error"}
    failing.close()
    # Agent unreachable: 503.
    monkeypatch.setattr(ke, "_AA_BASE", "http://127.0.0.1:9")
    status, body = ke.handle_request("")
    assert status == HTTPStatus.SERVICE_UNAVAILABLE and set(body) == {"error"}


def test_route_fails_closed_without_libcrypto(ke, monkeypatch, tmp_path):
    self_signed(tmp_path)
    ke.configure(str(tmp_path / "cert.pem"))
    agent = FakeAgent()
    monkeypatch.setattr(ke, "_AA_BASE", agent.base)

    def no_libcrypto():
        raise RuntimeError("OpenSSL libcrypto with Ed25519 is unavailable")
    monkeypatch.setattr(ke, "_ed25519", no_libcrypto)
    status, body = ke.handle_request("nonce=" + "ab" * 32)
    assert status == HTTPStatus.SERVICE_UNAVAILABLE and set(body) == {"error"}
    agent.close()


def test_route_fresh_path(wired, monkeypatch):
    ke, agent, _ = wired
    monkeypatch.setattr(ke, "_MINT_FRESH", True)
    monkeypatch.setattr(ke, "_load_nvml", lambda: ke._CtypesNvml(FakeNvmlLib(count=1)))
    nonce = "ab" * 32
    status, env = ke.handle_request(f"nonce={nonce}&role=nim-terminator")
    assert status == HTTPStatus.OK and env["fresh"] is True and env["nonce"] == nonce
    rd = base64.b64decode(env["report_data"])
    assert rd == ke.report_data_fresh(env["report_data_statement"], bytes.fromhex(nonce))
    assert json.loads(env["report_data_statement"])["nonce"] == nonce
    assert env["gpu_count"] == 1 and env["evidence_digest"] == ke._evidence_digest(env["gpus_json"], bytes.fromhex(nonce))
    assert {"cpu_mint_ms", "gpu_collect_ms", "total_ms"} <= set(env["timing"])
    # Without a nonce the fresh switch does not apply: the cached epoch is served.
    status, env = ke.handle_request("")
    assert status == HTTPStatus.OK and "fresh" not in env
    # A GPU failure on the fresh path is a 503, never a CPU-only document.
    monkeypatch.setattr(ke, "_load_nvml", lambda: ke._CtypesNvml(FakeNvmlLib(echo=False)))
    status, body = ke.handle_request(f"nonce={nonce}")
    assert status == HTTPStatus.SERVICE_UNAVAILABLE and set(body) == {"error"}


# ------------------------------------------------------------------------------------------------ seed file
def test_seed_file_raw_32_bytes_is_used_as_is_even_with_whitespace_ends(ke, tmp_path, monkeypatch):
    seed = b" \n" + bytes(range(1, 29)) + b"\t\r"  # starts and ends with whitespace bytes
    assert len(seed) == 32
    (tmp_path / "seed").write_bytes(seed)
    monkeypatch.setenv("KUBETEE_EVIDENCE_TEE_KEY", str(tmp_path / "seed"))
    assert ke._load_seed() == seed


@pytest.mark.parametrize("text", ["{hex}", "{hex}\n", "  {hex}\r\n", "{HEX}\n"])
def test_seed_file_hex_text(ke, tmp_path, monkeypatch, text):
    seed = bytes(range(32))
    (tmp_path / "seed").write_text(text.format(hex=seed.hex(), HEX=seed.hex().upper()))
    monkeypatch.setenv("KUBETEE_EVIDENCE_TEE_KEY", str(tmp_path / "seed"))
    assert ke._load_seed() == seed


@pytest.mark.parametrize("blob", [b"", bytes(31), bytes(33), b"00" * 31, b"00" * 33, b"zz" * 32, bytes(32) + b"\n"])
def test_seed_file_other_content_fails_closed(ke, tmp_path, monkeypatch, blob):
    (tmp_path / "seed").write_bytes(blob)
    monkeypatch.setenv("KUBETEE_EVIDENCE_TEE_KEY", str(tmp_path / "seed"))
    with pytest.raises(ValueError):
        ke._load_seed()


def test_seed_file_missing_fails_closed_and_unset_is_per_boot(ke, tmp_path, monkeypatch):
    monkeypatch.setenv("KUBETEE_EVIDENCE_TEE_KEY", str(tmp_path / "absent"))
    with pytest.raises(OSError):
        ke._load_seed()
    monkeypatch.delenv("KUBETEE_EVIDENCE_TEE_KEY")
    assert ke._load_seed() is None
