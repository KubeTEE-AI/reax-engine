"""CPU golden of everything that defines `jeffan-31b-1710` in the engine: registry record, family config, presets, vLLM argv,
rendered prompts (first read and read-twice), option codes, temperatures, answer shapes and the request bodies sent to vLLM.

The fixtures under tests/fixtures/ were written by THIS module running on the code of main @ 3ef684ed (before the generic
Gemma-4 template was added); tests/test_gemma4_template.py recomputes them and requires byte equality, so a change that
alters Jeffan's behaviour fails on CPU. It only uses interfaces that exist on both sides of that change.

    python -m tests.jeffan_golden --write tests/fixtures/jeffan_31b_1710_golden_faketok.json
    python -m tests.jeffan_golden --tokenizer DIR --write tests/fixtures/jeffan_31b_1710_golden_realtok.json

Probabilities are written with 12 significant digits: the last digit of a softmax differs between Python/libm builds
(3.10 vs 3.12 gave ...871 vs ...872), and the golden must not depend on the interpreter.

DIR holds the tokenizer files of Jeffan-31b-1710 (tokenizer.json, tokenizer_config.json, chat_template.jinja); the
google/gemma-4-31B-it files at the pinned revision are byte-identical for tokenizer.json and chat_template.jinja.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import threading
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from engine import registry
from engine.backends import vllm_readout as V

ENGINE_BASE_COMMIT = "3ef684ed488d13c22d683feafec17f7afb5ae385"

STATES = {
    "dict": {"a": 1, "nested": {"k": [1, 2, {"z": None}]}, "t": "text"},
    "list": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}],
    "str": "plain string state",
    "none": None,
    "empty": "",
    "unicode": {"name": "Zoë – 日本語 😀", "n": 3.5},
    "long": {"rows": [{"id": i, "v": "x" * 20} for i in range(120)]},
}

QUESTIONS = {
    "choice_desc": {"type": "choice", "instructions": "Pick one.",
                    "criteria": {"x": "first", "y": None, "z": {"k": 1}, "w": "", "u": "ünï – 😀"}},
    "choice_list": {"type": "choice", "instructions": "Pick from a list.", "criteria": ["p", "q", "r"]},
    "choice_multiline": {"type": "choice", "instructions": "Line 1\nLine 2\n\nLine 4", "criteria": {"a": "A\nB", "b": "C"}},
    "choice_noinstr": {"type": "choice", "instructions": None, "criteria": {"a": "x", "b": "y"}},
    "choice_empty_instr": {"type": "choice", "instructions": "", "criteria": {"a": "x", "b": "y"}},
    "choice_dict_instr": {"type": "choice", "instructions": {"k": "v"}, "criteria": {"a": "x", "b": "y"}},
    "score": {"type": "score", "instructions": "How much?", "criteria": ["none", "some", {"d": "lots"}, ""]},
    "score_noinstr": {"type": "score", "criteria": ["lo", "hi"]},
    "noul_true_only": {"type": "noul", "instructions": "Is it?", "criteria": {"true": "yes it is"}},
    "noul_both": {"type": "noul", "instructions": "Is it?", "criteria": {"true": "T text", "false": "F text"}},
    "noul_none": {"type": "noul", "instructions": "Is it?", "criteria": None},
    "noul_dict_text": {"type": "noul", "instructions": "Is it?", "criteria": {"true": {"why": "x"}, "false": ""}},
    "many_choice_26": {"type": "choice", "instructions": "Many.", "criteria": {f"k{i}": f"option {i}" for i in range(26)}},
}

BAD_QUESTIONS = {
    "bad_type": {"type": "x"},
    "bad_not_dict": "no",
    "bad_choice_empty": {"type": "choice", "criteria": {}},
    "bad_score_dict": {"type": "score", "criteria": {}},
    "bad_noul_list": {"type": "noul", "criteria": [1]},
    "bad_choice_int": {"type": "choice", "criteria": 3},
    "too_many_27": {"type": "choice", "criteria": {f"k{i}": None for i in range(27)}},
    "too_many_256": {"type": "choice", "criteria": {f"k{i}": None for i in range(256)}},
}

PROBS = [0.2, 0.5, 0.3]


def _sha(ids) -> str:
    return hashlib.sha256(json.dumps(list(ids)).encode()).hexdigest()


def _call(fn, summarise=False):
    try:
        r = fn()
        if summarise:                  # an Encoded: record what matters, not the object
            r = {"n_tokens": r.n_tokens, "n_options": r.n_options, "ids_sha256": _sha(r.payload.ids), "letter_ids": list(r.payload.letter_ids)}
        return {"ok": r}
    except Exception as exc:  # noqa: BLE001 - the golden records which error a bad input raises
        return {"error": f"{type(exc).__name__}: {exc}"}


class _Rec(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    seen: list = []

    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Rec.seen.append(body)
        ids = body["allowed_token_ids"]
        top = {f"token_id:{t}": float(len(ids) - i) for i, t in enumerate(ids)}      # logits n, n-1, ... 1
        top["token_id:999"] = -50.0
        raw = json.dumps({"choices": [{"logprobs": {"top_logprobs": [top]}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def _roundtrip(tok, reread_below):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Rec)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    out = []
    try:
        kw = {} if reread_below is None else {"reread_below": reread_below}
        be = V.VllmReadoutBackend("unused", family="jeffan", name="jeffan-31b-1710", base_url=f"http://127.0.0.1:{srv.server_port}",
                                  tokenizer=tok, **kw)
        for name in ("choice_desc", "score", "noul_true_only", "many_choice_26"):
            _Rec.seen.clear()
            it = be.encode(STATES["dict"], QUESTIONS[name])
            probs = be.run([it])[0]
            out.append({"case": name, "probs": [f"{float(p):.12g}" for p in probs],   # 12 significant digits: libm last-digit noise (py3.10 vs 3.12) stays out
                        "requests": [{"prompt_sha256": _sha(b["prompt"]), "prompt_len": len(b["prompt"]),
                                      **{k: v for k, v in b.items() if k != "prompt"}} for b in _Rec.seen],
                        "rereads": be.rereads, "reread_tokens": be.reread_tokens})
        be.close()
    finally:
        srv.shutdown()
        srv.server_close()
    return out


def build(tok, tok_label: str) -> dict:
    """The golden document for one tokenizer (a character stand-in or the real one)."""
    spec = registry.get("jeffan-31b-1710")
    cfg = V.load_family_config("jeffan")
    prod = V.load_family_config("jeffan", None, **{"max_options": spec.production_opts["max_options"],
                                                   "max_prompt_tokens": spec.production_opts["max_input_tokens"]})
    presets = {n: {"name": p.name, "summary": p.summary, "args": list(p.args), "env": dict(p.env),
                   "needs_checkpoint": p.needs_checkpoint, "measured": p.measured, "gates": p.gates}
               for n, p in V.JEFFAN_PRESETS.items()}
    argv = {n: V.vllm_argv(V.preset_for("jeffan", n), "/model", port=8123) for n in V.JEFFAN_PRESETS}
    cli = {}
    for n in V.JEFFAN_PRESETS:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            V.main(["jeffan", n, "/model", "--port", "9"])
        cli[n] = buf.getvalue()
    enc = V.ReadoutEncoder(tok, cfg)
    renders = []
    for sname, state in STATES.items():
        for qname, q in QUESTIONS.items():
            if qname == "many_choice_26" and sname != "dict":
                continue
            e = _call(lambda: enc.encode(state, q))
            if "error" in e:
                renders.append({"state": sname, "case": qname, **e})
                continue
            it = e["ok"]
            p = it.payload
            rec = {"state": sname, "case": qname, "n_tokens": it.n_tokens, "n_options": it.n_options, "ids_sha256": _sha(p.ids),
                   "letter_ids": list(p.letter_ids), "temperature": p.temperature, "reread_below": p.reread_below,
                   "reread_len": None if p.reread_ids is None else len(p.reread_ids),
                   "reread_sha256": None if p.reread_ids is None else _sha(p.reread_ids),
                   "options": enc.options(q), "answer": enc.answer(q, PROBS[:it.n_options] if it.n_options == 3 else
                                                                  [1.0 / it.n_options] * it.n_options)}
            if tok_label == "faketok" and sname != "long":      # the long state is covered by the id hashes
                rec["text"] = tok.decode(p.ids)
                rec["reread_text"] = None if p.reread_ids is None else tok.decode(p.reread_ids)
            renders.append(rec)
    errors = {n: _call(lambda q=q: enc.encode("s", q), summarise=True) for n, q in BAD_QUESTIONS.items()}
    limits = {}
    base = enc.encode("w" * 100, QUESTIONS["choice_desc"]).payload
    n1, n2 = len(base.ids), len(base.reread_ids)
    for label, kw in {"first_cap_exact": dict(max_prompt_tokens=n1, max_reread_tokens=n2),
                      "reread_cap_below": dict(max_prompt_tokens=n1, max_reread_tokens=n2 - 1),
                      "reread_off": dict(reread_below=0)}.items():
        e2 = V.ReadoutEncoder(tok, V.load_family_config("jeffan", None, **kw))
        r = e2.encode("w" * 100, QUESTIONS["choice_desc"]).payload
        limits[label] = {"reread_none": r.reread_ids is None, "reread_sha256": None if r.reread_ids is None else _sha(r.reread_ids)}
    over = V.ReadoutEncoder(tok, V.load_family_config("jeffan", None, max_prompt_tokens=n1, max_reread_tokens=n2 - 1))
    limits["first_read_over_cap"] = _call(lambda: over.encode("w" * 101, QUESTIONS["choice_desc"]), summarise=True)
    return {
        "meta": {"engine_base_commit": ENGINE_BASE_COMMIT, "generator": "tests/jeffan_golden.py", "tokenizer": tok_label},
        "registry": spec.record(),
        "aliases": [k for k, v in registry._ALIASES.items() if v == "jeffan-31b-1710"],
        "constants": {"system": V.JEFFAN_SYSTEM, "closing": V.JEFFAN_CLOSING, "score_hint": V.JEFFAN_SCORE_HINT,
                      "noul": [list(x) for x in V.JEFFAN_NOUL], "reread_below": V.JEFFAN_REREAD_BELOW, "vllm_image": V.VLLM_IMAGE},
        "family_config": {"defaults": asdict(cfg), "production": asdict(prod)},
        "presets": presets, "default_preset": V.DEFAULT_PRESET["jeffan"], "argv": argv, "cli": cli,
        "codes": {"n": len(enc.codes), "first": enc.codes[:3], "last": enc.codes[-3:], "ids_sha256": _sha(enc.letter_ids)},
        "renders": renders, "errors": errors, "limits": limits,
        "roundtrip": {"reread_default": _roundtrip(tok, None), "reread_off": _roundtrip(tok, 0.0)},
        "math_check": math.exp(0.0),
    }


def load_tokenizer(path: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(path)


def file_sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tokenizer", help="directory with the real tokenizer files (default: the character stand-in)")
    ap.add_argument("--write", help="write the golden to this path (default: print)")
    a = ap.parse_args(argv)
    if a.tokenizer:
        tok, label = load_tokenizer(a.tokenizer), "realtok"
    else:
        from tests.fake_tok import FakeTok
        tok, label = FakeTok(), "faketok"
    doc = build(tok, label)
    if a.tokenizer:
        doc["meta"]["tokenizer_json_sha256"] = file_sha256(Path(a.tokenizer) / "tokenizer.json")
        doc["meta"]["chat_template_sha256"] = file_sha256(Path(a.tokenizer) / "chat_template.jinja")
    text = json.dumps(doc, indent=1, sort_keys=True, ensure_ascii=False) + "\n"
    if a.write:
        Path(a.write).write_text(text)
        print(f"wrote {a.write} ({len(text)} bytes, sha256 {hashlib.sha256(text.encode()).hexdigest()})")
    else:
        print(text)


if __name__ == "__main__":
    main()
