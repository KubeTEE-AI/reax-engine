"""Reviewed text-only native Sieve / OneJev readouts over stock HF Gemma 4.

CPU-testable, bf16 by default; no remote code, no generation, no truncation.
This correctness backend intentionally runs c1; state-prefix reuse is a future
optimization subject to the same parity gates. Sieve's per-request block rule,
option rotations and fp32 softcapped readout are preserved.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import math

from engine.contracts.native_gemma import NativeEncoder, flatten
from engine.backends.base import RequestPlan


@dataclass(frozen=True)
class BlockMask:
    length: int
    prefix: int
    window: int | None = None
    causal: bool = False     # OneJev long prompts: causal full attention (k <= q); Sieve never sets it

    def dense(self, start, end, device):
        import torch
        q = torch.arange(start, end, device=device)[:, None]
        k = torch.arange(self.length, device=device)[None, :]
        if self.window is not None:
            allow = (k <= q) & (q - k < self.window)
        elif self.causal:
            allow = k <= q
        elif not self.prefix:
            allow = torch.ones((end - start, self.length), dtype=torch.bool, device=device)
        else:
            allow = (k < self.prefix) | (q >= self.prefix)
        return allow[None, None]


def sdpa_blocks(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    """Private attention name: never replaces HF's shared sdpa registration."""
    import torch
    from transformers.integrations.sdpa_attention import repeat_kv
    groups = getattr(module, 'num_key_value_groups', query.shape[1] // key.shape[1])
    key, value = repeat_kv(key, groups).contiguous(), repeat_kv(value, groups).contiguous()
    parts = []
    spec = attention_mask
    if not isinstance(spec, BlockMask):
        raise TypeError('native block attention requires BlockMask')
    for a in range(0, query.shape[2], 1024):
        b = min(a + 1024, query.shape[2])
        mask = spec.dense(a, b, query.device)
        keep = mask.any(dim=(0, 1, 2)).nonzero().flatten()
        if len(keep) == key.shape[2]:
            k, v = key, value
        else:
            k, v = key.index_select(2, keep), value.index_select(2, keep)
            mask = mask.index_select(3, keep)
        if bool(mask.all()):
            mask = None
        parts.append(torch.nn.functional.scaled_dot_product_attention(
            query[:, :, a:b].contiguous(), k, v, attn_mask=mask, dropout_p=dropout,
            scale=scaling, is_causal=False))
    return torch.cat(parts, dim=2).transpose(1, 2).contiguous(), None


# ------------------------------------------------------------------------------------------------ OneJev long prompts
# gpu-preview-smoke2-1122 finding 5: the three 76-81k-token P300 items of OneJev ran out of memory (HTTP 500, failed 1.9-5.1 GB
# allocations on 96 GB) in the chunked path above. What that path allocates per global layer at L = 80k tokens (32 query heads,
# 4 KV heads of 512, bf16): repeat_kv + .contiguous() copies of K and V for all 32 heads (2 x 2.6 GB), a new index_select copy of
# K and V for the keys of every 1024-query chunk (2 x up to 2.6 GB, a different size each chunk: allocator fragmentation), a
# [32, 1024, L] score buffer (5.2 GB with the math kernel), and a torch.cat of the chunks plus a .contiguous() copy of the result
# (2 x 2.6 GB), on top of the q/k/v/rope temporaries of the layer itself. `sdpa_blocks_lean` computes the same rows without any
# of those copies. Sieve keeps `sdpa_blocks` unchanged (its parity-verified path).
LONG_SCORE_BYTES = 1 << 30      # per-chunk budget of the [Hq, chunk, keys] attention score buffer (bf16)
LONG_ATTN_NAME = 'reax_onejev_lean'
LONG_SAFETY = 1.25              # headroom on the analytic activation estimate (long_prompt_need_bytes)


class PromptTooLong(ValueError):
    """The prompt is within the author's token cap but this device cannot hold its activations: refused (HTTP 422, the
    runner's `rejected_too_long`), never an out-of-memory 500. The message starts with the engine's usual 'maximum context length
    exceeded' so serve.py maps it to 422."""


def _key_range(spec, a, b):
    """The contiguous key range [lo, hi) the queries a..b-1 can attend to under a causal / sliding BlockMask."""
    if spec.window is not None:
        return max(0, a - spec.window + 1), b
    return 0, b


def _range_mask(spec, a, b, lo, hi, device):
    import torch
    q = torch.arange(a, b, device=device)[:, None]
    k = torch.arange(lo, hi, device=device)[None, :]
    allow = k <= q
    if spec.window is not None:
        allow &= (q - k) < spec.window
    return allow


def long_chunk(n_heads, n_keys, itemsize):
    """Queries per chunk so that the [n_heads, chunk, n_keys] score buffer stays within LONG_SCORE_BYTES (multiple of 64, 64..1024)."""
    rows = LONG_SCORE_BYTES // max(1, n_heads * n_keys * itemsize)
    return int(max(64, min(1024, rows // 64 * 64)))


def sdpa_blocks_lean(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    """OneJev prompts over dense_max_tokens: causal full / causal sliding-window attention (BlockMask with causal or window),
    row for row the same computation as `sdpa_blocks`, in much less memory:
      * K and V are never repeated for the query heads: the query heads of one KV head (groups of Hq / Hkv, adjacent head
        indices as repeat_kv numbers them) are folded into the query-row axis, so one SDPA call per KV-head batch attends G * chunk
        query rows to the unrepeated keys;
      * the keys of a chunk are a slice VIEW of K / V (a causal chunk sees [0, b), a sliding one [a - window + 1, b)), not a copy;
      * the chunk length keeps the [Hq, chunk, keys] score buffer within LONG_SCORE_BYTES;
      * the result is written into one preallocated [B, L, Hq, D] tensor (no torch.cat, no .contiguous() copy)."""
    import torch
    spec = attention_mask
    if not isinstance(spec, BlockMask) or not (spec.causal or spec.window is not None):
        raise TypeError('lean block attention requires a causal or sliding BlockMask')
    B, Hq, L, D = query.shape
    Hkv = key.shape[1]
    if Hq % Hkv or key.shape[2] != L or value.shape[2] != L:
        raise ValueError(f'lean block attention: {Hq} query heads / {Hkv} KV heads / {key.shape[2]} keys for {L} queries')
    G = Hq // Hkv
    out = query.new_empty(B, L, Hq, value.shape[-1])
    chunk = long_chunk(Hq, L if spec.window is None else min(L, spec.window + 1024), query.element_size())
    for a in range(0, L, chunk):
        b = min(a + chunk, L)
        lo, hi = _key_range(spec, a, b)
        c = b - a
        mask = _range_mask(spec, a, b, lo, hi, query.device).repeat(G, 1)            # [G * c, keys], group-major like the fold
        q = query[:, :, a:b].reshape(B, Hkv, G * c, D)                               # head h = kv * G + g -> rows [g * c, (g + 1) * c)
        res = torch.nn.functional.scaled_dot_product_attention(
            q, key[:, :, lo:hi], value[:, :, lo:hi], attn_mask=mask, dropout_p=dropout, scale=scaling, is_causal=False)
        out[:, a:b] = res.reshape(B, Hq, c, -1).transpose(1, 2)
    return out, None


def long_prompt_need_bytes(cfg, length, itemsize=2):
    """Analytic upper estimate of the activation memory a forward of `length` tokens needs through sdpa_blocks_lean (weights are
    already resident): five [L, hidden] tensors (residual, normed input, attention output, fp32 norm upcast), five copies of the
    largest query tensor (q_proj output, fp32 q_norm upcast, normed, two rope temporaries), six of the largest K/V tensor, three
    score budgets, times LONG_SAFETY. Gemma 4 31B at 80,000 tokens: about 29 GiB (see docs/ONEJEV-LONG-PROMPTS.md)."""
    dims = []
    for i in range(int(cfg.num_hidden_layers)):          # per-layer head dims and KV heads (the global layers: 512 x 4)
        layer = cfg.per_layer_config[i]
        dims.append((int(layer.head_dim), int(layer.num_key_value_heads)))
    q_width = max(d for d, _ in dims) * int(cfg.num_attention_heads)
    kv_width = max(d * h for d, h in dims)
    hidden = length * int(cfg.hidden_size) * itemsize
    need = 5 * hidden + 5 * length * q_width * itemsize + 6 * length * kv_width * itemsize + 3 * LONG_SCORE_BYTES
    return int(need * LONG_SAFETY)


def cuda_free_bytes(device):
    """Free device memory plus what the caching allocator holds but is not using (reusable); None off CUDA."""
    import torch
    if torch.device(device).type != 'cuda' or not torch.cuda.is_available():
        return None
    free, _ = torch.cuda.mem_get_info(device)
    return int(free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))


# OneJev: prompts up to this length run the stock HF SDPA path (the GPU-parity-verified path; every P300 item is far shorter).
# Longer prompts (up to the author's 131,072-token cap) run the same causal / sliding-window rule through the chunked block
# callback above (1024 queries at a time), so no L x L mask is materialised: at ~80k tokens the stock path asked for a
# 12.3 GiB bf16 [L, L] mask on top of 83.6 GiB and ran out of memory on one 96 GB card (gpu-sieve-onejev-parity-1121).
ONEJEV_DENSE_MAX_TOKENS = 32768


def text_backbone(full):
    lm = full.model
    for attr in ('language_model', 'text_model'):
        if hasattr(lm, attr):
            return getattr(lm, attr)
    return lm


def checkpoint_rows(model_dir, ids):
    """Read only the tied output embedding rows, also when HF offloads that layer."""
    import torch
    from safetensors import safe_open
    idx = json.loads((Path(model_dir) / 'model.safetensors.index.json').read_text())['weight_map']
    candidates = [k for k in idx if k.endswith('embed_tokens.weight')]
    if len(candidates) != 1:
        raise ValueError('expected one tied text embedding tensor')
    key = candidates[0]
    with safe_open(str(Path(model_dir) / idx[key]), framework='pt', device='cpu') as fh:
        view = fh.get_slice(key)
        return torch.cat([view[i:i + 1] for i in ids]).float()


class NativeGemmaBackend:
    kind = 'native-gpu'
    supports_images = False
    max_batch_tokens = 0  # scheduler c1; every readout arm runs sequentially

    def __init__(self, model_dir, *, family, name=None, tokenizer=None, full_model=None,
                 device='cuda', dtype='bfloat16', max_input_tokens=None, reference_offload=False,
                 cpu_memory_gib=160, head_dir=None, **unsupported):
        if unsupported:
            raise ValueError(f'unsupported native options: {sorted(unsupported)}')
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, AttentionInterface
        if dtype not in ('bfloat16', 'float32', 'float64'):
            raise ValueError('native correctness backend supports bf16/fp32/fp64 only')
        self.name = name or {'sieve': 'sieve-31b-v3', 'onejev': 'onejev1.6g-31b'}[family]
        self.family = family
        tokenizer = tokenizer or AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False, local_files_only=True)
        self.encoder = NativeEncoder(model_dir, family, tokenizer, max_input_tokens=max_input_tokens, head_dir=head_dir)
        self.head_files = self.encoder.head_files                    # provenance (origin "model" | "source", sha256)
        self.max_input_tokens = self.encoder.cap
        if family in ('sieve', 'onejev'):
            AttentionInterface.register('reax_sieve_blocks', sdpa_blocks)
        if family == 'onejev':
            AttentionInterface.register(LONG_ATTN_NAME, sdpa_blocks_lean)
        self.dense_max_tokens = ONEJEV_DENSE_MAX_TOKENS if family == 'onejev' else None
        self.free_bytes = cuda_free_bytes          # replaceable (tests); None = unknown, no pre-check
        self.last_long = None                      # {'tokens', 'estimate_bytes', 'peak_bytes' (CUDA only)} of the last long forward
        if full_model is None:
            opts = {'device_map': {'': device}}
            if reference_offload:
                if dtype != 'float32':
                    raise ValueError('reference_offload is for the full-fp32 reference only')
                opts = {'device_map': 'auto', 'max_memory': {0: '80GiB', 'cpu': f'{cpu_memory_gib}GiB'}}
            full_model = AutoModelForCausalLM.from_pretrained(
                model_dir, dtype=getattr(torch, dtype), attn_implementation='sdpa',
                trust_remote_code=False, local_files_only=True, use_safetensors=True, **opts)
            rows = checkpoint_rows(model_dir, self.encoder.label_ids)
        else:
            weight = full_model.get_output_embeddings().weight
            rows = weight.detach()[self.encoder.label_ids].to(torch.float64 if weight.dtype == torch.float64 else torch.float32)
        self.full = full_model.eval()
        self.lm = text_backbone(self.full)
        cfg = self.lm.config
        if getattr(cfg, 'model_type', None) != 'gemma4_text':
            raise ValueError('this native adapter requires the stock Gemma4 text architecture')
        self.window = cfg.sliding_window
        self.softcap = float(getattr(cfg, 'final_logit_softcapping', 0) or 0)
        self.device = torch.device(device)
        self.rows = rows.to(self.device)
        if family == 'sieve':
            # Every attention module holds this text config. Dict masks bypass HF's mask builder.
            cfg._attn_implementation = 'reax_sieve_blocks'
        # Bound long-sequence MLP intermediates, as the author serving does.
        for layer in self.lm.layers:
            forward = layer.mlp.forward
            def chunked(x, *args, _forward=forward, **kw):
                if x.shape[1] <= 8192:
                    return _forward(x, *args, **kw)
                return torch.cat([_forward(x[:, a:a + 8192], *args, **kw) for a in range(0, x.shape[1], 8192)], 1)
            layer.mlp.forward = chunked

    def options(self, q):
        return self.encoder.keys(q)

    def encode(self, state, question):
        return self.encode_rows(state, {'q': question})['q']

    def encode_rows(self, state, questions):
        """{qid: Encoded}: every question rendered with the shared request header (the native formats' joint layout)."""
        return self.encoder.encode_request(state, questions)

    def encode_request(self, state, questions):
        """The unified request-level hook (backends/base.py RequestLevel): one item per question (encode_rows, request
        order; each item's option-order arms are averaged inside run), combine maps the results back by order."""
        rows = self.encode_rows(state, questions)
        keys = list(rows)
        return RequestPlan([rows[k] for k in keys], lambda results: dict(zip(keys, results)))

    def logits(self, arm, n):
        import torch
        ids = torch.tensor([arm.ids], device=self.device)
        kwargs = {}
        if self.family == 'sieve':
            kwargs['attention_mask'] = {'full_attention': BlockMask(len(arm.ids), arm.prefix_tokens),
                                       'sliding_attention': BlockMask(len(arm.ids), arm.prefix_tokens, self.window)}
        elif self.dense_max_tokens is not None and len(arm.ids) > self.dense_max_tokens:
            return self._logits_blocks(ids, n)
        h = self.lm(input_ids=ids, use_cache=False, **kwargs).last_hidden_state[0, -1]
        z = h.to(device=self.rows.device, dtype=self.rows.dtype) @ self.rows[:n].T
        return self.softcap * torch.tanh(z / self.softcap) if self.softcap else z

    def _logits_blocks(self, ids, n):
        """OneJev prompts over dense_max_tokens: causal full + causal sliding-window attention (the stock rule) through the
        memory-lean block callback; the attention implementation is switched for this forward only (run() is single-threaded).
        Refused BEFORE any allocation (PromptTooLong, HTTP 422) when the analytic activation estimate does not fit the free device
        memory; an out-of-memory error anyway is turned into the same refusal and the allocator cache is released."""
        import torch
        length = ids.shape[1]
        cfg = self.lm.config
        need = long_prompt_need_bytes(cfg, length, next(self.lm.parameters()).element_size())
        free = self.free_bytes(self.device) if self.free_bytes else None
        if free is not None and need > free:
            raise PromptTooLong(f'maximum context length exceeded: a {length}-token prompt needs about {need / 2**30:.1f} GiB of '
                                f'activation memory and {free / 2**30:.1f} GiB are free on this device')
        masks = {'full_attention': BlockMask(length, 0, None, causal=True),
                 'sliding_attention': BlockMask(length, 0, self.window)}
        cuda = self.device.type == 'cuda'
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(self.device)
            base = torch.cuda.memory_allocated(self.device)
        before = cfg._attn_implementation
        cfg._attn_implementation = LONG_ATTN_NAME
        try:
            h = self.lm(input_ids=ids, use_cache=False, attention_mask=masks).last_hidden_state[0, -1]
        except torch.cuda.OutOfMemoryError:
            h = None
        finally:
            cfg._attn_implementation = before
        if h is None:
            torch.cuda.empty_cache()
            raise PromptTooLong(f'maximum context length exceeded: a {length}-token prompt ran out of device memory '
                                f'(estimated need {need / 2**30:.1f} GiB)') from None
        self.last_long = {'tokens': length, 'estimate_bytes': need}
        if cuda:
            self.last_long['peak_bytes'] = torch.cuda.max_memory_allocated(self.device) - base
            print(f"onejev long prompt: {length} tokens, peak {self.last_long['peak_bytes'] / 2**30:.2f} GiB, "
                  f"estimate {need / 2**30:.2f} GiB", flush=True)
        z = h.to(device=self.rows.device, dtype=self.rows.dtype) @ self.rows[:n].T
        return self.softcap * torch.tanh(z / self.softcap) if self.softcap else z

    def run(self, batch):
        import torch
        result = []
        with torch.inference_mode():
            for encoded in batch:
                it = encoded.payload
                z = self.logits(it.arms[0], encoded.n_options)
                if len(it.arms) == 2:
                    arm = it.arms[1]
                    alt = self.logits(arm, encoded.n_options)
                    back = torch.roll(alt, arm.rotate)
                    z = (torch.log_softmax(z, -1) + torch.log_softmax(back, -1)) / 2
                if self.family == 'onejev':
                    # Flide finishes TokenRows (fp32) with Python's double-precision exp.
                    values = [float(v) / it.temperature for v in z.cpu().tolist()]
                    peak = max(values)
                    mass = [math.exp(v - peak) for v in values]
                    result.append([v / sum(mass) for v in mass])
                else:
                    result.append(torch.softmax(z.float() / it.temperature, -1).cpu().tolist())
        return result

    def answer(self, question, probs):
        keys = self.options(question)
        p = dict(zip(keys, probs))
        kind = question['type']
        if kind == 'noul':
            return {'type': kind, 'noul': round(float(p['true']), 6) if self.family == 'onejev' else float(p['true'])}
        if len(probs) == 1:
            confidence = 1.0
        elif kind == 'choice':
            confidence = (max(probs) - 1 / len(probs)) / (1 - 1 / len(probs))
        else:
            mode = max(range(len(probs)), key=probs.__getitem__)
            mean_dist = sum(abs(i - (len(probs) - 1) / 2) for i in range(len(probs))) / len(probs)
            confidence = max(0., 1 - sum(x * abs(i - mode) for i, x in enumerate(probs)) / mean_dist)
        out = {'type': kind, 'confidence': confidence, 'probabilities': p}
        if kind == 'choice':
            out['choice'] = max(p, key=p.get)
        else:
            out['score'] = sum(i * x for i, x in enumerate(probs))
            out['legend'] = {k: flatten(v) if self.family == 'sieve' else v for k, v in zip(keys, question['criteria'])}
        if self.family == 'onejev':
            out['confidence'] = round(out['confidence'], 6)
            out['probabilities'] = {k: round(v, 6) for k, v in p.items()}
            if kind == 'score':
                out['score'] = round(out['score'], 6)
        return out

    def close(self):
        pass
