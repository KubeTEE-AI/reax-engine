"""The unified request-level hook of engine/serve.py (backends/base.py RequestPlan / RequestLevel) and max_batch_items.

One semantics for every setup that builds its prompt per request: a multi-question block read in one prefill, two option
orders averaged, several reads combined. Backends without the hook keep the per-question path (test_serve_backends.py)."""
import asyncio

import pytest

from engine import serve
from engine.backends.base import Encoded, RequestPlan
from tests.test_serve_backends import CHOICE, NOUL, SCORE, Stub, call, make_app


class BlockStub(Stub):
    """karpo-like: ONE item answers every question of the request; run() returns a dict per item."""
    name, kind = "block-stub", "native-gpu"

    def __init__(self):
        super().__init__()
        self.items = []

    def encode_request(self, state, questions):
        if state == "toolong":
            raise ValueError("maximum context length exceeded")
        enc = Encoded(("block", state, tuple(questions)), 7 * len(questions), 0, aux={q: self.options(questions[q]) for q in questions})
        return RequestPlan([enc], lambda results: results[0])

    def run(self, batch):
        self.batches.append(len(batch))
        self.items.extend(e.payload for e in batch)
        out = []
        for e in batch:
            res = {}
            for qid, keys in e.aux.items():
                p = [float(i + 1) for i in range(len(keys))]
                res[qid] = [x / sum(p) for x in p]
            out.append(res)
        return out


class OrderAvgStub(Stub):
    """sieve-like: two option orders per question, averaged after un-permuting."""
    name, kind = "order-stub", "native-gpu"

    def encode_request(self, state, questions):
        items, index = [], []
        for qid, q in questions.items():
            keys = self.options(q)
            for order in (keys, keys[::-1]):
                items.append(Encoded((qid, tuple(order)), 3, len(keys)))
                index.append((qid, keys, order))

        def combine(results):
            acc = {}
            for (qid, keys, order), probs in zip(index, results):
                by_key = dict(zip(order, probs))
                acc.setdefault(qid, []).append([by_key[k] for k in keys])
            return {qid: [sum(col) / len(col) for col in zip(*rows)] for qid, rows in acc.items()}
        return RequestPlan(items, combine)

    def run(self, batch):
        self.batches.append(len(batch))
        out = []
        for e in batch:      # a model that always prefers the FIRST shown option (position bias): averaging cancels it
            n = e.n_options
            p = [2.0 if i == 0 else 1.0 for i in range(n)]
            out.append([x / sum(p) for x in p])
        return out


class OneAtATime(Stub):
    name, kind = "qwen-like", "native-gpu"
    max_batch_items = 1
    max_batch_tokens = 1000


def test_block_backend_one_item_for_all_questions():
    async def go():
        be = BlockStub()
        app = make_app(be)
        code, out = await call(app, "/v1/systemone", {"state": "s", "questions": {"c": CHOICE, "n": NOUL, "s": SCORE}})
        assert code == 200, out
        assert be.items == [("block", "s", ("c", "n", "s"))]                       # one prefill for the whole request
        assert out["answers"]["c"]["probabilities"] == pytest.approx({"a": 1 / 3, "b": 2 / 3})
        assert out["answers"]["c"]["choice"] == "b" and out["answers"]["n"]["noul"] == pytest.approx(2 / 3)
        assert out["answers"]["s"]["score"] == pytest.approx((0 * 1 + 1 * 2 + 2 * 3) / 6)
        assert out["usage"] == {"input_tokens": 21, "output_tokens": 0}
        code, out = await call(app, "/internal/v1/decide", {"state": "s", "questions": {"q": CHOICE}})
        assert code == 200 and out["answers"]["q"]["choice"] == "b"
        assert (await call(app, "/internal/v1/decide", {"state": "s", "questions": {"a": CHOICE, "b": CHOICE}}))[0] == 400
        assert (await call(app, "/v1/systemone", {"state": "toolong", "questions": {"q": CHOICE}}))[0] == 422
    asyncio.run(go())


def test_option_order_averaging_cancels_position_bias():
    async def go():
        be = OrderAvgStub()
        code, out = await call(make_app(be), "/v1/systemone", {"state": "s", "questions": {"c": CHOICE, "n": NOUL}})
        assert code == 200
        assert out["answers"]["c"]["probabilities"] == pytest.approx({"a": 0.5, "b": 0.5})
        assert out["answers"]["n"]["noul"] == pytest.approx(0.5)
        assert out["usage"]["input_tokens"] == 4 * 3 and sum(be.batches) == 4         # 2 questions x 2 orders
    asyncio.run(go())


def test_combine_must_cover_exactly_the_questions():
    class Bad(BlockStub):
        def encode_request(self, state, questions):
            plan = super().encode_request(state, questions)
            return RequestPlan(plan.items, lambda r: {"other": [1.0]})

    class Empty(BlockStub):
        def encode_request(self, state, questions):
            return RequestPlan([], lambda r: {})

    async def go():
        for cls in (Bad, Empty):
            code, out = await call(make_app(cls()), "/v1/systemone", {"state": "s", "questions": {"q": CHOICE}})
            assert code == 500 and out["error"]["message"] == "RuntimeError"
    asyncio.run(go())


def test_backend_without_hook_keeps_per_question_path():
    async def go():
        be = Stub()
        be.name, be.kind = "plain", "native-gpu"
        app = make_app(be)
        assert app._request_level is False
        code, out = await call(app, "/v1/systemone", {"state": "s", "questions": {"c": CHOICE, "n": NOUL}})
        assert code == 200 and out["usage"]["input_tokens"] == 8
    asyncio.run(go())


def test_images_use_per_question_path_even_with_hook():
    class Img(BlockStub):
        supports_images = True

        def encode_images(self, state, q, images):
            return Encoded("img", 5, len(self.options(q)))

        def run(self, batch):
            if all(e.payload == "img" for e in batch):
                self.batches.append(len(batch))
                return [[1.0 / e.n_options] * e.n_options for e in batch]
            return super().run(batch)

    pytest.importorskip("PIL")
    import base64
    import io

    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (2, 2)).save(buf, format="PNG")
    img = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    async def go():
        be = Img()
        code, out = await call(make_app(be), "/v1/systemone", {"state": "s", "questions": {"q": CHOICE}, "images": [img]})
        assert code == 200, out
        assert be.items == [] and be.batches == [1]             # the per-question image path, not the block path
        assert out["answers"]["q"]["probabilities"] == {"a": 0.5, "b": 0.5}
    asyncio.run(go())


def test_max_batch_items_one_runs_one_item_at_a_time():
    async def go():
        be = OneAtATime()
        app = make_app(be)
        assert app.sched.max_items == 1
        rs = await asyncio.gather(*(call(app, "/internal/v1/decide", {"state": "s", "questions": {"q": CHOICE}}) for _ in range(20)))
        assert all(c == 200 for c, _ in rs) and be.batches == [1] * 20
    asyncio.run(go())


@pytest.mark.parametrize("value,want", [(None, 256), (0, 256), (True, 256), (8, 8), (1000, 256), ("2", 256)])
def test_max_batch_items_values(value, want):
    be = Stub()
    if value is not None:
        be.max_batch_items = value
    assert serve.Scheduler(be).max_items == want
