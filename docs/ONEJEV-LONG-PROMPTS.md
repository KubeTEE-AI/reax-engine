# OneJev prompts over 32,768 tokens (served-fix-1122, 22 Nov 2026)

**Problem (gpu-preview-smoke2-1122 finding 5).** The three 76-81k-token P300 items of OneJev1.6g-31B answered HTTP 500
`OutOfMemoryError` on one 96 GB card (2-17 s each, server stayed up, 96.3 GB used, failed 1.9-5.1 GB allocations). The chunked
path that cf4a7a9 added for prompts over `ONEJEV_DENSE_MAX_TOKENS` (32,768) only removed the [L, L] mask.

**Cause (from the code and the model config, not measured on a GPU).** Per global layer at L = 80,000 (32 query heads, 4 KV heads
of 512, bf16), `sdpa_blocks` allocated: K and V repeated to 32 heads and `.contiguous()` (2 x 2.6 GB), a fresh `index_select` copy of
K and V for the keys of every 1,024-query chunk (2 x up to 2.6 GB, a new size each chunk, so the caching allocator cannot reuse
them), a [32, 1024, L] score buffer (5.2 GB with the math kernel, which head dim 512 needs), then a `torch.cat` of the chunks and a
`.contiguous()` copy of it (2 x 2.6 GB). That sits on top of the q/k/v/rope temporaries of the layer itself (about 13 GB of query
tensors at this length) and the 58.3 GiB of bf16 weights; the card has about 36.7 GiB free after weights and the CUDA context.

**Fix.**
1. `sdpa_blocks_lean` (registered as `reax_onejev_lean`, used only by the OneJev long path; Sieve keeps `sdpa_blocks`, its
   parity-verified path): no repeated K/V (the query heads of one KV head are folded into the query-row axis), no per-chunk K/V copy
   (a slice view: causal `[0, b)`, sliding `[a - window + 1, b)`), a chunk length chosen so the score buffer stays within 1 GiB
   (`LONG_SCORE_BYTES`; 192 queries at 80k keys, 1,024 for the sliding layers), the result written into one preallocated tensor.
   Row for row the same computation: CPU tests in float64 agree with the old path and with a dense masked reference to 1e-12.
2. A pre-allocation gate `long_prompt_need_bytes` (analytic estimate x 1.25: five [L, hidden] tensors, five copies of the largest
   query tensor, six of the largest K/V tensor, three score budgets). When it exceeds the free device memory (free + allocator
   cache) the request is refused before the forward with `PromptTooLong` (a `ValueError` starting "maximum context length exceeded",
   so `serve.py` answers HTTP 422 and the runner records `rejected_too_long`).
   Estimate for this model: 32,769 tokens 13.9 GiB; 65,536 24.1; 76,000 27.4; 81,400 29.0; 100,000 34.8; 120,000 41.0; 131,072 44.5.
   On a 96 GB card (36.7 GiB free) it refuses prompts of more than about 104,000 tokens; the P300 items (76-81k) pass.
3. A CUDA out-of-memory inside the long forward is turned into the same refusal and `torch.cuda.empty_cache()` is called.
4. Every long forward on CUDA prints `onejev long prompt: N tokens, peak X GiB, estimate Y GiB` and keeps it in
   `backend.last_long`, so the first GPU run calibrates the estimate.

**What is proven (CPU) and what is not.** Proven: equal numerics (tests/test_onejev_long.py), the removed allocations (dispatch-mode
accounting), the gate before the forward, the OOM refusal, HTTP 422 through the real `serve.App`. **Not proven: that an 80k-token
prompt fits in 96 GB, and the estimate itself.** If the first GPU run shows a peak above the estimate, raise `LONG_SAFETY`; if the
long items are still refused or still run out of memory, the clean refusal (HTTP 422) is what the runner gets, never a 500.
Below 32,768 tokens nothing changed (stock SDPA path, parity-verified).
