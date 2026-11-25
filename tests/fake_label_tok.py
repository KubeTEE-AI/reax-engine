"""A character-level stand-in for a HF tokenizer in which " " + one or two capital letters (followed by a non-capital or the end)
is ONE token, so the KnowLine label probe finds 255 single-token labels " A".." Z", " AA".. after "Answer:".
The chat template is a tagged one: <role>content</> per turn, <model> as the generation prompt; with strict=True it rejects
two turns of one role in a row, and it always rejects roles other than system / user / assistant (to exercise the front end's
fallbacks)."""
import itertools
import string

_CODES = list(string.ascii_uppercase) + ["".join(p) for p in itertools.product(string.ascii_uppercase, repeat=2)]
_BASE = 0x110000
_ID = {c: _BASE + i for i, c in enumerate(_CODES)}
_CODE = {v: k for k, v in _ID.items()}


class FakeLabelTok:
    def __init__(self, strict=False):
        self.strict = strict

    def encode(self, text, add_special_tokens=False):
        out, i, n = [], 0, len(text)
        while i < n:
            if text[i] == " " and i + 1 < n and text[i + 1] in string.ascii_uppercase:
                j = i + 1
                while j < n and text[j] in string.ascii_uppercase:
                    j += 1
                run = text[i + 1:j]
                if len(run) <= 2:
                    out.append(_ID[run])
                    i = j
                    continue
            out.append(ord(text[i]))
            i += 1
        return out

    def decode(self, ids):
        return "".join(" " + _CODE[i] if i in _CODE else chr(i) for i in ids)

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": self.encode(text)}

    @staticmethod
    def _content(c):
        if isinstance(c, list):
            return "".join(p["text"] if p.get("type") == "text" else "<img>" for p in c)
        return "" if c is None else str(c)

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=None):
        prev = None
        for m in msgs:
            if m["role"] not in ("system", "user", "assistant"):
                raise ValueError(f"role {m['role']!r} not supported")
            if self.strict and m["role"] == prev:
                raise ValueError("roles must alternate")
            prev = m["role"]
        out = "<bos>" + "".join(f"<{m['role']}>{self._content(m['content'])}</>" for m in msgs)
        return out + ("<model>" if add_generation_prompt else "")
