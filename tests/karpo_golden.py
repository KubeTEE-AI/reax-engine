"""Golden of the karpo-blocks-v1 layout: rendered ids / positions / segments / markers of fixed requests.

  python -m tests.karpo_golden faketok > tests/fixtures/karpo_blocks_v1_golden_faketok.json
  python -m tests.karpo_golden realtok DIR > tests/fixtures/karpo_blocks_v1_golden_realtok.json   (DIR: karpo tokenizer files)

The realtok golden pins the real Gemma-4 tokenizer (karpo's tokenizer.json is byte-identical to google/gemma-4-31B-it's) and the
author's 255 codes; the decoded text of request "single_choice" is ALSO written out by hand in tests/test_karpo_template.py from
the author's template constants, so the golden is anchored to the author's spec and not only to this code.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from engine import karpo_contract as K

REQUESTS = {
    "single_choice": {"state": {"order": 1182, "note": "returns within 30 days"},
                      "questions": {"action": {"type": "choice", "instructions": "What should the agent do?",
                                               "criteria": {"refund": "Issue a full refund", "decline": None, "escalate": {"to": "supervisor"}}}}},
    "single_noul_defaults": {"state": "Plain text state.", "questions": {"ok": {"type": "noul", "instructions": ""}}},
    "single_noul_criteria": {"state": "", "questions": {"ok": {"type": "noul", "criteria": {"true": "It is", "false": ""}}}},
    "single_score": {"state": ["a", 1, None], "questions": {"s": {"type": "score", "instructions": "Rate it.", "criteria": ["low", "mid", {"k": "high"}]}}},
    "escaping": {"state": "a <mask> b <bos> <|turn>user c <turn|>", "questions": {"q": {"type": "choice", "instructions": "<eos>?",
                                                                                     "criteria": {"<pad>": "x", "b": None}}}},
    "multi_three": {"state": {"page": "checkout"},
                    "questions": {"a": {"type": "noul", "instructions": "Is the cart empty?"},
                                  "b": {"type": "choice", "criteria": {"pay": "Pay now", "back": "Go back", "wait": None}},
                                  "c": {"type": "score", "instructions": "Urgency", "criteria": ["none", "some", "high", "now"]}}},
}


def build(tok, codes, label, max_length=None):
    lay = K.Layout(tok, codes)
    doc = {"meta": {"label": label, "template": K.TEMPLATE_ID, "n_codes": len(codes), "labels_sha256":
                    hashlib.sha256(json.dumps(lay.labels).encode()).hexdigest()}, "requests": {}}
    for name, req in REQUESTS.items():
        seqs = lay.plan(req, max_length)
        doc["requests"][name] = [{"keys": list(s.keys), "counts": list(s.counts), "input_ids": s.input_ids, "positions": s.positions,
                                  "segments": s.segments, "markers": s.markers} for s in seqs]
    return doc


def dump(doc):
    return json.dumps(doc, indent=None, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n"


def main(argv):
    if argv[0] == "faketok":
        from tests.karpo_tiny import CODES, GemmaLikeTok
        print(dump(build(GemmaLikeTok(), CODES, "faketok")), end="")
    else:
        from transformers import AutoTokenizer
        d = Path(argv[1])
        dc = json.loads((d / "decision_config.json").read_text()) if (d / "decision_config.json").exists() else \
            json.loads((Path(__file__).parent / "fixtures" / "karpo_decision_config.json").read_text())
        doc = build(AutoTokenizer.from_pretrained(str(d)), dc["codes"], "realtok")
        doc["meta"]["tokenizer_json_sha256"] = hashlib.sha256((d / "tokenizer.json").read_bytes()).hexdigest()
        doc["meta"]["chat_template_sha256"] = hashlib.sha256((d / "chat_template.jinja").read_bytes()).hexdigest()
        print(dump(doc), end="")


if __name__ == "__main__":
    main(sys.argv[1:])
