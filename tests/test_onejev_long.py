"""OneJev prompts over 32,768 tokens (gpu-preview-smoke2-1122 finding 5: the 76-81k-token P300 items answered HTTP 500 OutOfMemoryError
on 96 GB). CPU only. What is proven here: the memory-lean attention computes the same rows as the old chunked path and as a dense
masked reference (float64), it allocates none of the copies that made the old path large (allocation accounting through a dispatch
mode), the gate refuses BEFORE the forward when the analytic estimate does not fit the free memory, a CUDA out-of-memory becomes the
same refusal (HTTP 422, never 500), and the peak is recorded for calibration. What is NOT proven here: the actual GPU peak."""
import asyncio
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from engine.backends import native_gemma as NG  # noqa: E402
from tests.test_native_gemma import model_dirs, tiny  # noqa: E402,F401  (fixture re-used)


def qkv(B, Hq, Hkv, L, D, seed=0, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    mk = lambda h: torch.randn(B, h, L, D, generator=g, dtype=dtype)   # noqa: E731
    return mk(Hq).transpose(1, 2).contiguous().transpose(1, 2), mk(Hkv), mk(Hkv)   # q is a transposed view, as HF passes it


def dense_reference(q, k, v, spec, scaling):
    """Full [L, L] mask, repeated K/V: the stock computation the lean path must reproduce."""
    B, Hq, L, D = q.shape
    G = Hq // k.shape[1]
    allow = spec.dense(0, L, "cpu")
    return torch.nn.functional.scaled_dot_product_attention(
        q, k.repeat_interleave(G, 1), v.repeat_interleave(G, 1), attn_mask=allow, scale=scaling).transpose(1, 2)


SPECS = [NG.BlockMask(300, 0, None, causal=True), NG.BlockMask(300, 0, 70), NG.BlockMask(300, 0, 1000)]


@pytest.mark.parametrize("spec", SPECS, ids=["causal", "window70", "window>L"])
@pytest.mark.parametrize("Hq,Hkv", [(8, 2), (4, 4), (6, 1)])
@pytest.mark.parametrize("chunk", [64, 50, 1024])        # several chunks, a chunk that does not divide L, one chunk
def test_lean_attention_equals_the_old_path_and_the_dense_reference(monkeypatch, spec, Hq, Hkv, chunk):
    monkeypatch.setattr(NG, "long_chunk", lambda *a: chunk)
    q, k, v = qkv(1, Hq, Hkv, 300, 16)
    lean, none = NG.sdpa_blocks_lean(None, q, k, v, spec, scaling=0.37)
    old, _ = NG.sdpa_blocks(types.SimpleNamespace(num_key_value_groups=Hq // Hkv), q, k, v, spec, scaling=0.37)
    ref = dense_reference(q, k, v, spec, 0.37)
    assert none is None and lean.shape == old.shape == ref.shape == (1, 300, Hq, 16)
    assert torch.allclose(lean, old, atol=1e-12, rtol=0), (lean - old).abs().max()
    assert torch.allclose(lean, ref, atol=1e-12, rtol=0), (lean - ref).abs().max()


def test_lean_attention_value_dim_may_differ_and_batches():
    q, k, v = qkv(2, 4, 2, 130, 8)
    v = torch.randn(2, 2, 130, 12, dtype=torch.float64)
    spec = NG.BlockMask(130, 0, 33)
    lean, _ = NG.sdpa_blocks_lean(None, q, k, v, spec, scaling=1.0)
    old, _ = NG.sdpa_blocks(types.SimpleNamespace(num_key_value_groups=2), q, k, v, spec, scaling=1.0)
    assert lean.shape == (2, 130, 4, 12) and torch.allclose(lean, old, atol=1e-12, rtol=0)


@pytest.mark.parametrize("spec", [NG.BlockMask(10, 0), NG.BlockMask(10, 4)], ids=["bidirectional", "prefix"])
def test_lean_attention_only_takes_causal_or_sliding_masks(spec):
    q, k, v = qkv(1, 2, 2, 10, 4)
    with pytest.raises(TypeError, match="causal or sliding"):
        NG.sdpa_blocks_lean(None, q, k, v, spec)
    with pytest.raises(TypeError):
        NG.sdpa_blocks_lean(None, q, k, v, torch.ones(10, 10))


def test_chunk_keeps_the_score_buffer_within_budget():
    # global layer at 80,000 tokens, 32 heads, bf16: 1 GiB / (32 * 80000 * 2) = 209 rows -> 192; the sliding window layer keeps 1024
    assert NG.long_chunk(32, 80000, 2) == 192
    assert NG.long_chunk(32, 1024 + 1024, 2) == 1024
    assert NG.long_chunk(32, 10**7, 2) == 64                      # never below 64
    for keys in (4096, 33000, 80000, 131072):
        c = NG.long_chunk(32, keys, 2)
        assert 64 <= c <= 1024 and c % 64 == 0 and (c == 64 or 32 * c * keys * 2 <= NG.LONG_SCORE_BYTES)


class Allocs(torch.utils._python_dispatch.TorchDispatchMode):
    """Every tensor an op creates with a NEW storage (views share their input's), with its size in bytes."""

    def __init__(self):
        super().__init__()
        self.sizes, self._seen = [], set()

    def __torch_dispatch__(self, func, types_, args=(), kwargs=None):
        ins = {t.untyped_storage().data_ptr() for t in torch.utils._pytree.tree_leaves((args, kwargs)) if isinstance(t, torch.Tensor)}
        out = func(*args, **(kwargs or {}))
        for t in torch.utils._pytree.tree_leaves(out):
            if isinstance(t, torch.Tensor) and t.untyped_storage().data_ptr() not in ins:
                self.sizes.append(t.untyped_storage().nbytes())
        return out


def test_lean_attention_allocates_none_of_the_copies_of_the_old_path(monkeypatch):
    """The accounting behind the fix, at 1/25 scale of one global layer (L = 3500, 32 query heads, 4 KV heads, D = 64): the old path
    (1024-query chunks) allocates K and V repeated to 32 heads, a K/V copy for the keys of every chunk (a different size each
    time: 1024, 2048, 3072, 3500 keys), the cat of the chunks and a .contiguous() copy of it. 'Head-shaped' = [Hq, n, D] fp32 for
    those n. The lean path (chunks of 250) allocates the one preallocated result of that shape and nothing else; its own
    chunk-sized tensors and SDPA's score buffers have other sizes."""
    L, Hq, Hkv, D = 3500, 32, 4, 64
    spec = NG.BlockMask(L, 0, None, causal=True)
    q, k, v = qkv(1, Hq, Hkv, L, D, dtype=torch.float32)
    monkeypatch.setattr(NG, "long_chunk", lambda *a: 250)
    with Allocs() as lean_a:
        lean, _ = NG.sdpa_blocks_lean(None, q, k, v, spec, scaling=1.0)
    with Allocs() as old_a:
        old, _ = NG.sdpa_blocks(types.SimpleNamespace(num_key_value_groups=Hq // Hkv), q, k, v, spec, scaling=1.0)
    shaped = {Hq * D * 4 * n for n in (1024, 2048, 3072, 3500)}
    n_lean, n_old = sum(s in shaped for s in lean_a.sizes), sum(s in shaped for s in old_a.sizes)
    assert n_lean == 1 and Hq * D * 4 * L in lean_a.sizes          # the preallocated result [1, L, Hq, D], nothing else
    assert n_old >= 10, old_a.sizes                                # repeated K, V; K/V of 4 chunks; cat; contiguous; chunk tensors
    assert torch.allclose(lean, old, atol=1e-5)


# ------------------------------------------------------------------------------------------------ the backend: gate, OOM, answers
def tiny_backend(model_dirs, tmp_path, free=None, dtype=torch.float64):
    p, q, tok = model_dirs
    save = tmp_path / "tiny-save"
    tiny().save_pretrained(save)
    model = type(tiny()).from_pretrained(save, attn_implementation="sdpa").to(dtype)
    be = NG.NativeGemmaBackend(q, family="onejev", tokenizer=tok, full_model=model, device="cpu")
    be.dense_max_tokens = 4                                       # every prompt takes the long path
    be.free_bytes = (lambda device: free) if free is not None else None
    qs = {"q": {"type": "choice", "instructions": "Pick.", "criteria": {"a": None, "b": None, "c": None}}}
    return be, be.encode_rows("data " * 6, qs)["q"]


def test_long_forward_uses_the_lean_attention_equals_stock_and_records_the_estimate(model_dirs, tmp_path, monkeypatch):
    be, enc = tiny_backend(model_dirs, tmp_path, free=10**15)
    monkeypatch.setattr(NG, "long_chunk", lambda *a: 8)           # several chunks on the 40-token prompt
    used = []
    real = NG.sdpa_blocks_lean
    monkeypatch.setattr(NG, "sdpa_blocks_lean", lambda *a, **k: used.append(a[3].shape) or real(*a, **k))
    from transformers import AttentionInterface
    AttentionInterface.register(NG.LONG_ATTN_NAME, NG.sdpa_blocks_lean)
    arm = enc.payload.arms[0]
    with torch.inference_mode():
        long = be.logits(arm, enc.n_options)
        be.dense_max_tokens = NG.ONEJEV_DENSE_MAX_TOKENS
        stock = be.logits(arm, enc.n_options)
    assert used and torch.allclose(long, stock, atol=1e-9, rtol=0)
    assert be.last_long["tokens"] == len(arm.ids) and be.last_long["estimate_bytes"] > 0 and "peak_bytes" not in be.last_long
    assert be.lm.config._attn_implementation == "sdpa"


def test_gate_refuses_before_the_forward_when_the_estimate_does_not_fit(model_dirs, tmp_path):
    be, enc = tiny_backend(model_dirs, tmp_path, free=1000)
    calls = []
    be.lm.register_forward_pre_hook(lambda *a, **k: calls.append(1))
    with pytest.raises(NG.PromptTooLong, match=r"maximum context length exceeded: a \d+-token prompt needs about .* GiB"):
        be.run([enc])
    assert calls == [] and be.lm.config._attn_implementation == "sdpa"          # nothing was run, nothing was changed


def test_a_device_out_of_memory_becomes_the_same_refusal(model_dirs, tmp_path):
    be, enc = tiny_backend(model_dirs, tmp_path, free=10**15)

    def boom(*a, **k):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 4.88 GiB")
    be.lm.register_forward_pre_hook(boom)
    with pytest.raises(NG.PromptTooLong, match="ran out of device memory"):
        be.run([enc])
    assert be.lm.config._attn_implementation == "sdpa"                          # restored on the failure path too


def test_the_refusal_is_http_422_through_the_real_engine_app_not_500(model_dirs, tmp_path):
    from tests.test_serve_backends import call, make_app
    be, _ = tiny_backend(model_dirs, tmp_path, free=1000)

    async def go():
        app = make_app(be, token="")
        body = {"state": "data " * 6, "questions": {"q": {"type": "choice", "instructions": "Pick.", "criteria": {"a": None, "b": None}}}}
        return await call(app, "/v1/systemone", body, token="")
    code, out = asyncio.run(go())
    assert code == 422 and "maximum context length exceeded" in out["error"]["message"]


def real_config():
    """The OneJev1.6g-31B text config (sources/onejev/config.json): 60 layers, 32 heads, hidden 5376, sliding 16 x 256, global 4 x 512."""
    layers = {i: types.SimpleNamespace(head_dim=512 if i % 6 == 5 else 256, num_key_value_heads=4 if i % 6 == 5 else 16) for i in range(60)}
    return types.SimpleNamespace(head_dim=256, num_key_value_heads=16, num_hidden_layers=60, num_attention_heads=32, hidden_size=5376,
                                 per_layer_config=layers)


def test_estimate_for_the_real_model_and_the_documented_limits():
    cfg, GiB = real_config(), 2**30
    need = {n: NG.long_prompt_need_bytes(cfg, n) / GiB for n in (32769, 65536, 81400, 100000, 131072)}
    assert list(need.values()) == sorted(need.values())
    assert 26 < need[81400] < 33                                  # the three P300 items (76-81k tokens): about 29 GiB
    free_96gb = 95.6 - 58.3 - 0.6                                 # card minus bf16 weights (62,578,720,429 B) minus the CUDA context
    assert need[81400] < free_96gb < need[131072]                 # fits the P300 items; the author's full 131,072 cap does not fit


def test_cuda_free_bytes_is_none_off_cuda():
    assert NG.cuda_free_bytes("cpu") is None


@pytest.mark.parametrize("length,itemsize", [(33000, 2), (81000, 2), (100000, 4)])
def test_estimate_uses_heterogeneous_gemma4_layer_dimensions(length, itemsize):
    from transformers import Gemma4TextConfig
    from transformers.integrations.heterogeneity.configuration_utils import AmbiguousGlobalPerLayerAttributeError

    # Like OneJev: sliding layers have more KV heads, global layers wider heads.
    # No model or weights are needed to exercise the real config's ambiguity rules.
    cfg = Gemma4TextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        global_head_dim=16, num_global_key_value_heads=1, attention_k_eq_v=True,
        layer_types=["sliding_attention", "full_attention"],
        hidden_size_per_layer_input=0,
    )
    for attr in ("head_dim", "num_key_value_heads"):
        with pytest.raises(AmbiguousGlobalPerLayerAttributeError):
            getattr(cfg, attr)
    layers = [cfg.per_layer_config[i] for i in range(cfg.num_hidden_layers)]
    assert [(x.head_dim, x.num_key_value_heads) for x in layers] == [(8, 2), (16, 1)]
    query_width = max(x.head_dim * cfg.num_attention_heads for x in layers)
    kv_width = max(x.head_dim * x.num_key_value_heads for x in layers)
    expected = int((
        5 * length * cfg.hidden_size * itemsize
        + 5 * length * query_width * itemsize
        + 6 * length * kv_width * itemsize
        + 3 * NG.LONG_SCORE_BYTES
    ) * NG.LONG_SAFETY)
    assert NG.long_prompt_need_bytes(cfg, length, itemsize) == expected
