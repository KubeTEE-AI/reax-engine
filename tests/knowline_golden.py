"""Golden of the KnowLine-31B front ends, written by the REFERENCE (bench/knowline_reference.py, a verbatim transcription of the
release knowline_server.py / knowline_layout.py) and checked against the engine (engine/backends/knowline.py).

    python -m tests.knowline_golden --tokenizer DIR --out tests/fixtures/knowline31_golden_realtok.json   # KnowLine tokenizer files
    python -m tests.knowline_golden --fake --out tests/fixtures/knowline31_golden_faketok.json

The requests are synthetic and cover: string / object / chat states, roles the chat template rejects, every question type,
missing instructions, object instructions and criteria values, multi-question requests, requests just under and over the
3,000-token read-twice cut, and (Gen1.5) requests that get the question header or are too long for it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

NOUL = {"type": "noul", "instructions": "Should the agent offer a refund?"}
NOUL_CRIT = {"type": "noul", "instructions": "Is the claim supported?", "criteria": {"true": "supported by the text", "false": {"why": "not stated"}}}
CHOICE = {"type": "choice", "instructions": "Customer tone?", "criteria": {"angry": "Angry", "neutral": None, "happy": {"k": [1, 2]}}}
SCORE = {"type": "score", "instructions": {"rubric": "Rate helpfulness", "scale": [0, 2]}, "criteria": ["bad", "ok\nfine", "great"]}
NOQ = {"type": "choice", "criteria": {"x": "first", "y": "second"}}
MANY = {"type": "choice", "instructions": "Pick the code.", "criteria": {f"opt{i}": f"option {i}" for i in range(40)}}


def _filler(n_words):
    return " ".join(f"word{i % 97}" for i in range(n_words))


def requests(scale=1):
    """scale: how many filler words make a 'long' state (the real tokenizer needs fewer than the character-level fake)."""
    chat = [{"role": "system", "content": "You are a support bot."}, {"role": "user", "content": "My order arrived broken."},
            {"role": "assistant", "content": "Sorry to hear that. Do you want a refund?"}, {"role": "user", "content": "Yes please."}]
    odd_roles = [{"role": "customer", "content": "where is my parcel"}, {"role": "agent", "content": "on its way"}]
    parts = [{"role": "user", "content": [{"type": "text", "text": "Part one."}, {"type": "text", "text": "Part two."}]}]
    return [
        ("str_noul", "Customer: my order arrived broken, I want my money back.", {"refund": NOUL}),
        ("obj_multi", {"ticket": {"id": 7, "tags": ["late", "broken"], "body": "line one\nline two"}, "priority": None},
         {"refund": NOUL, "tone": CHOICE, "help": SCORE, "claim": NOUL_CRIT}),
        ("chat_system", chat, {"tone": CHOICE, "refund": NOUL}),
        ("chat_wrapped", {"messages": chat[1:]}, {"help": SCORE}),
        ("odd_roles", odd_roles, {"refund": NOUL}),
        ("text_parts", parts, {"q": NOQ}),
        ("many_options", "Choose.", {"m": MANY}),
        ("empty_state", "", {"refund": NOUL}),
        ("near_cut", _filler(int(930 * scale)), {"refund": NOUL}),
        ("over_cut", _filler(int(1150 * scale)), {"refund": NOUL, "tone": CHOICE}),
        ("over_cut_many_q", _filler(int(975 * scale * (0.88 if scale < 1 else 1))), {f"q{i}": NOUL for i in range(3)} | {"s": SCORE}),
        ("too_long_for_header", _filler(int(12500 * scale)), {"refund": NOUL, "tone": CHOICE}),
    ]


def build(tok, kind, scale=1):
    from bench import knowline_reference as R
    labels, label_ids = R.probe_labels(tok)
    doc = {"meta": {"kind": kind, "writer": "bench/knowline_reference.py (verbatim release functions)"},
           "labels": labels, "label_ids": label_ids, "frontends": {}}
    for fe in R.FRONTENDS:
        layout, hwl, temps = R.frontend_layout(fe)
        rows = {}
        for name, state, qs in requests(scale):
            try:
                _, prompts, _, flags = R.render_prompts(tok, state, qs, labels, layout, hwl)
            except Exception as exc:  # noqa: BLE001
                rows[name] = {"error": f"{type(exc).__name__}: {exc}"}
                continue
            q_out = {}
            for qid, (text, keys) in prompts.items():
                ids = tok.encode(text, add_special_tokens=False)
                q_out[qid] = {"keys": keys, "n_tokens": len(ids), "ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                              "temperature": float(temps.get(qs[qid]["type"], 1.0)),
                              "text": text if len(text) < 6000 else None,
                              "text_sha256": hashlib.sha256(text.encode()).hexdigest()}
            rows[name] = {"flags": flags, "questions": q_out}
        doc["frontends"][fe] = rows
    return doc


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.fake:
        from tests.fake_label_tok import FakeLabelTok
        doc = build(FakeLabelTok(), "faketok", scale=0.42)
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer)
        doc = build(tok, "realtok", scale=1)
        doc["meta"]["tokenizer_json_sha256"] = hashlib.sha256((Path(a.tokenizer) / "tokenizer.json").read_bytes()).hexdigest()
        doc["meta"]["chat_template_sha256"] = hashlib.sha256((Path(a.tokenizer) / "chat_template.jinja").read_bytes()).hexdigest()
    Path(a.out).write_text(json.dumps(doc, indent=1, sort_keys=True, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
