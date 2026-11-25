# Parity run: gemma-4-31b-it (family `gemma4`, template `gemma4-code-v1`)

Model: [google/gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it) @ `842da3794eaa0b77d5f08bae87a17459d91ff475`, Apache-2.0.
Code: this branch @ `de93623d440ce3dbc02388d8b725595685c06bda` (template), pre-change code = main @ `3ef684ed488d13c22d683feafec17f7afb5ae385`.
Driver: `bench/gemma4_parity.sh` (all phases), plus a determinism re-check (described under G3/G4) with the same tools.
Review follow-up (13 Nov 2026, second box): the confident-flip investigation and the pinned-image determinism re-check below.
Both checkpoints were downloaded at their pinned revisions and verified file by file against `manifests/*.sha256` (`sha256sum --check --strict`, no unlisted file).

## Measured (13 Nov 2026, one RTX PRO 6000 Blackwell Workstation Edition 96 GB, driver 595.84, vLLM 0.30.0 from PyPI, torch 2.13.0+cu130, transformers 5.23.0)
Items: P300 (300 open JevBench v1.6 items, 297 renderable; 3 exceed the 8,192-token prompt cap and are refused with HTTP 422 by both
sides) and the 231 public text items. Golden set: the 300 P300 rows + the first 200 public text items (497 answered, 3 refused).
DI-1000 was NOT run.

| gate | what | result | verdict |
|---|---|---|---|
| G1 | reference renderer == engine renderer == `jeffan` first read; item digests equal the CPU run | 0 id mismatches, 0 first-read differences, digests `0ecb5121...` (P300) / `d7ef6f3a...` (public231) equal | **PASS** |
| G2 bf16 | HF transformers bf16 batch 1 vs engine `bf16` at concurrency 1 | P300 agreement 98.65 %, mean abs dp 0.0065, max abs dp 0.919; public231 99.57 %, max 0.085; P300 accuracy proxy +1.01 pp [+0.00, +2.36] | **FAIL** on the proposed bar (>= 99.0 %, max abs dp <= 0.05); see "reference noise" |
| G2 FP8 | same, engine `fp8-kv` (online FP8 + FP8 KV) | P300 agreement 97.31 %, mean abs dp 0.0140, max abs dp 0.9999; public231 99.13 %, max 0.943; accuracy proxy -0.67 pp [-2.69, +1.01] | agreement and accuracy **pass**, max abs dp **FAIL** (bar 0.15) |
| G3 as planned | `fp8-kv-colo-bi` (VLLM_BATCH_INVARIANT=1, prefix cache on), 16 concurrent clients, run1 vs run2 / vs run3 after a restart | 488 / 497 identical (max diff 0.42); after restart 298 / 497 (max 0.70, top agreement 98.4 %) | **FAIL** |
| G3 deterministic setting | `fp8-kv-colo-bi` + `--no-enable-prefix-caching`, ONE client at a time; run1, run2, restart, run3 | 497 / 497 identical in all three; the three dump files are byte-identical, sha256 `aca23072198b8ba45d203e3b69c8f5c477fa4f179ecce7286224cce8a088d8c1` | **PASS** |
| G4 as planned | `jeffan-31b-1710`, ONE vLLM process, REAX server from main then from this branch, 16 clients | base1 vs base2 (same code!) 479 / 497 identical, max 0.062; base vs branch 481 / 497, max 0.062 | **not conclusive** (the pre-change code differs from itself) |
| G4 deterministic setting | same, `--no-enable-prefix-caching`, ONE client at a time | base1 == base2 == branch1: 497 / 497 identical, max diff 0.0; byte-identical files, sha256 `ff5e64f657adf62633f1663c93228f035820ee093ebd180d1db111d3ef352b8f` | **PASS** (`jeffan-31b-1710` unchanged) |

### Reference noise (why G2's max-dp bar cannot be met as written)
- The HF reference disagrees with itself: the same transformers checkpoint in bf16 with `attn_implementation="eager"` instead of
  `sdpa` agrees with the sdpa run on 99.33 % of P300 items, max abs dp 0.450, mean 0.0028.
- Engine bf16 vs the eager reference: 99.33 % agreement (the same as reference vs reference), max abs dp 0.924.
- The engine also moves on the same items with batching: bf16 at 8 clients vs 1 client 99.66 %, max abs dp 0.463 (FP8: 100 %, 0.0).
- The large differences are not tied to prompt length (P300 max abs dp by length: < 512 tokens 0.92, 512-1,023 0.42,
  1,024-2,047 0.04). They sit on a few items where the stock model is close to a tie. Example (noul): HF sdpa true 0.995, engine c1
  false 0.924, engine c8 false 0.9999.
- Conclusion: the template renders the same token ids as the reference (G1). The stock model's own sensitivity makes HF and
  engine disagree on 1-3 % of P300 items. A max-dp bar of 0.05 is below the reference's own noise. Agreement and accuracy
  delta are the meaningful gates; on them bf16 is at the reference's noise level and FP8 passes the FP8 bar.

### Determinism on this stack (applies to Jeffan as well)
- `VLLM_BATCH_INVARIANT=1` did NOT make results batch-invariant here. Jeffan's pre-change code differs from itself at 16 clients
  (16-18 of 497 items), with and without the prefix cache. The 25 Oct note measured 0 / 500 on another stack (pinned vLLM image,
  Server Edition card).
- ONE client at a time plus no prefix cache is deterministic within a process for both models.
- Across vLLM restarts (same deterministic setting): gemma4 1 of 1 restart byte-identical. `jeffan-31b-1710` with the unchanged
  pre-change code: 1 of 2 restarts identical to run1 (497 / 497); the other gave 218 / 497 identical, max diff 0.95, top agreement
  99.6 %. Restart behaviour on this stack is occasionally not reproducible, independent of this change; settle it (pinned image)
  before a golden gate relies on restarts.

## Gates as reviewed (s1m-supervisor 13 Nov 2026, including the confident-flip and non-inferiority gates added in that review)
For any template parity review, use the full float32 reference when it covers the evaluation set. When float32 is available
only for adjudication, count a confident BF16-reference flip only if float32 agrees with the BF16 reference against the engine.
A BF16-reference flip starts with HF `sdpa` and `eager` picking the same top-1 at probability >= 0.9 and the engine picking
another. Record any unadjudicated flips and the reference coverage.

Bars (P300, n = 297): agreement >= reference self-noise minus 1 percentage point, confident flips <= the reference's own count,
and the paired-bootstrap 95 % lower bound on the accuracy-proxy delta >= -2 percentage points. Max |dp| is informational.
Same-process goldens use one client and `--no-enable-prefix-caching`. Cross-restart comparisons and 16-client goldens are informational.

The table below shows the earlier BF16-reference measurements (reference self-noise 99.33 %, agreement bar 98.33 %). The reviewed
verdict uses the full float32 table below.

| arm (vs HF bf16 sdpa batch 1) | agreement | confident flips | accuracy delta pp [95 % CI] | max abs dp | verdict |
|---|---|---|---|---|---|
| reference self-noise: HF eager vs HF sdpa | 99.33 % (-> bar 98.33 %) | 0 (-> bar 0) | +0.34 [+0.00, +1.01] | 0.450 | bar |
| **engine `bf16`, c1 (default)** | **98.65 %** | **1** (v16-ec7693f511a5f0) | **+1.01 [+0.00, +2.36]** | 0.919 | one raw BF16-reference flip; float32 resolves it below |
| engine `bf16`, c8 | 98.99 % | 1 (the same item) | +0.67 [+0.00, +1.68] | 0.995 | as c1 |
| engine `fp8-kv`, c1 | 97.31 % | 3 | -0.67 [-2.69, +1.01] | 1.000 | **FAIL** (all three gates): opt-in, not parity-verified |
| engine `fp8-kv`, c8 | 97.31 % | 3 | -0.67 [-2.69, +1.01] | 1.000 | FAIL |

Re-runs of the `bf16` arm on a second box (RTX PRO 6000 **Server** Edition, 13 Nov 2026): 12 more engine arms
(PyPI wheel and the pinned image, with and without prefix caching / CUDA graphs, c1 and c8): agreement 98.32-99.66 %, accuracy lower
bound >= -0.67 pp, confident flips 0 or 1, and every flip in every arm is the same item, v16-ec7693f511a5f0.

### The confident flip v16-ec7693f511a5f0 (investigated 13 Nov 2026): numeric, not a template bug
The item is the second half of a negation pair: its twin v16-a4da7b4d52c3ab has the same case and policy except L3 says "at least 5
working days" instead of "more than 5". The request is for 5 days, so the twin's answer is true and this item's gold answer is
**false**.
- Render: 350 prompt tokens from the reference renderer, from the engine renderer and as counted by vLLM (`usage.prompt_tokens`);
  token ids identical. G1 repeated on the second box: 0 mismatches, same item digests.
- The engine's unrestricted next-token distribution puts 0.9996-0.99998 of its mass on the two option codes: a real answer, not a tail.
- HF transformers in **float32** (weights upcast, whole model; `sdpa` and `eager` give identical numbers): **false 0.9895**
  (code logits 24.20 vs 19.65). HF in bf16: true 0.9948 (`sdpa`) / 0.9998 (`eager`). The bf16 reference is the outlier, and the engine's
  bf16 answer (false) matches the fp32 result and the gold label.
- The item is numerically bistable in bf16: the engine's own answer swings between confident false and confident true with the vLLM
  configuration and the cache/batch state (P(false) below; c1/c8 = full P300 through the REAX server, the other columns are direct vLLM
  requests: cold first request, repeat, after the twin, then three times inside a batch of 8):

| vLLM bf16 configuration (Server Edition box) | cold | repeat | after twin | in a batch of 8 | P300 c1 | P300 c8 | P300 c1 agreement |
|---|---|---|---|---|---|---|---|
| bf16-default | 0.9579 | 0.9466 | 0.9466 | 0.9466 / 0.9466 | 0.9998 | 0.9968 | 98.99 % |
| bf16-noprefix | 0.9999 | 0.9999 | 0.9999 | 0.9999 / 0.9999 / 0.9999 | 0.9999 | 0.9941 | 98.99 % |
| bf16-enforce-eager | 0.0000 | 0.0000 | 0.0000 | 0.0000 / 0.0000 / 0.0000 | 0.9985 | 0.0260 | 98.65 % |
| bf16-flexattn | 0.9981 | 0.9964 | 0.9964 | 0.9964 / 0.9964 / 0.9964 | 0.9740 | 0.9999 | 98.99 % |
| bf16-noprefix-eager | 0.0000 | 0.0000 | 0.0000 | 0.0000 / 0.0000 / 0.0000 | 0.0000 | 0.0019 | 98.99 % |
| bf16-default-pinned | 0.9999 | 0.9999 | 0.9999 | 0.9999 / 0.9999 / 0.9999 | 0.9999 | 0.9990 | 98.99 % |

`bf16-flexattn` asked for FLEX_ATTENTION, but vLLM forces TRITON_ATTN for Gemma-4 (heterogeneous head sizes), so it is a second run of
the default configuration after a restart. The compiled/CUDA-graph runs (the presets, both stacks) answer false like fp32; `--enforce-eager` answers true like HF bf16,
except once (prefix caching on, inside the P300 sequence at c1: false 0.9985).
- FP8's three confident flips are genuine: HF fp32 agrees with the bf16 reference on all three (v16-24ba111bb05157 true 0.9996,
  v16-bcc54b558fab0a sari_wulandari 0.9931, v16-b92a91237d3d35 design 0.9326); FP8 picks another option.
- Whole P300 against an HF **float32** reference (transformers 5.23.0, `sdpa`, weights upcast, CPU offload; 297 answered, 1,237 s on the
  Server Edition box). The same three gates with fp32 as the reference (self-noise = HF bf16 `sdpa` vs fp32: 98.99 %, 1 confident flip):

| arm vs HF fp32 | agreement | confident flips | accuracy delta pp [95 % CI] | max abs dp |
|---|---|---|---|---|
| HF bf16 `sdpa` (the phase-B reference) | 98.99 % | 1 (v16-ec7693f511a5f0) | -0.67 [-1.68, +0.00] | 0.984 |
| HF bf16 `eager` | 99.66 % | 0 | -0.34 [-1.01, +0.00] | 0.989 |
| engine `bf16` c1, Workstation (phase B) | 99.66 % | 0 | +0.34 [+0.00, +1.01] | 0.531 |
| engine `bf16` c8, Workstation (phase B) | 100.00 % | 0 | +0.00 [+0.00, +0.00] | 0.301 |
| engine `bf16` c1, Server Edition, PyPI wheel | 100.00 % | 0 | +0.00 [+0.00, +0.00] | 0.122 |
| engine `bf16` c1 / c8, Server Edition, pinned image | 100.00 % / 99.66 % | 0 / 0 | +0.00 / -0.34 [-1.01, +0.00] | 0.290 / 0.127 |
| engine `bf16` c1 `--no-enable-prefix-caching --enforce-eager` | 99.33 % | 0 | +0.00 [-1.01, +1.01] | 0.989 |
| engine `fp8-kv` c1 (phase B) | 97.31 % | 3 | -1.35 [-3.37, +0.34] | 1.000 |

The reviewed BF16 default passes all three gates under the float32 reference. The item `v16-ec7693f511a5f0` is bistable in BF16
under the engine configuration changes listed above. The FP8 preset fails all three gates and remains opt-in.

Evidence SHA-256 pins:

- Full P300 float32 reference: `e1056d2951cd62a72d46443a80db985b11022c64915c38639d323706a564d09e`
- Renderer comparison receipt: `be31d8b118534d4ba97c39e76b48584e1bb15b3d847481ea08b6776ef5059b48`
- Matched P300 token-ID digest: `0ecb5121f13c79a6fd931e9619ad18bd5515ac612e0a414fa2ce6db63abafe01`
- Matched public231 token-ID digest: `d7ef6f3a12da7191b97d42efede427df835ccf517f21602314d9524af29638da`

### Determinism re-check on the pinned image + Server Edition (supervisor ruling item 3, 13 Nov 2026)
Box: RTX PRO 6000 Blackwell **Server** Edition, driver 595.91.07. Pinned image `vllm/vllm-openai@sha256:8a69ffad...` (vLLM 0.30.0, torch
2.13.0+cu130) run with docker on the box; the REAX server and clients outside it. `fp8-kv-colo-bi` + `--no-enable-prefix-caching`, one
client, golden 497 items:

| stack | run1 vs run2 (same process) | run1 vs run3 (after a restart) | sha256 of the dump files |
|---|---|---|---|
| pinned image, Server Edition | 497 / 497 identical | 497 / 497 identical | run1 = run2 = run3 `28190d223595bc08540df26409e7cbabb5d05fea65049eabbc490bd57ef5d54c` |
| PyPI wheel (as phase B), Server Edition | 497 / 497 identical | 393 / 497 identical, max diff 0.713, top agreement 98.79 % | run1 = run2 `2f7dca10...0884`; run3 = `28190d22...` (byte-identical to the pinned image) |
| PyPI wheel, Workstation Edition (phase B) | 497 / 497 | 497 / 497 | `aca23072...8d8c1` |

- Within one process the deterministic setting is byte-identical on every stack measured.
- Across restarts it is NOT guaranteed on either stack: the PyPI restart landed on exactly the pinned image's output, so the two
  stacks compute the same numbers and a cold start picks one of at least two numeric variants. Hypothesis (not proven): compile-time
  kernel choice (`inductor_compile_config` has `benchmark_combo_kernel: True`; the PyPI restart loaded the compiled graph from the
  torch.compile cache, the pinned containers compiled fresh each time). A golden gate that compares across restarts needs a fixed
  compile/autotune cache (or the autotune seed fix); a same-process gate (run1 == run2) is safe.

## Throughput and memory (P300, closed loop, 60 s per level, REAX server -> vLLM)
| preset | clients | decisions/s | p50 ms | p95 ms | whole-GPU peak |
|---|---|---|---|---|---|
| `bf16` | 1 / 8 / 32 | 8.23 / 9.61 / 10.11 | 109 / 827 / 3,173 | 221 / 1,070 / 3,647 | 86.2 GiB (util 0.9) |
| `fp8-kv` | 1 / 8 / 32 | 13.96 / 20.10 / 19.42 | 58 / 443 / 1,669 | 128 / 621 / 1,972 | 86.1 GiB (util 0.9) |
| `fp8-kv-colo-bi` | golden passes | not timed | | | 42.3 GiB |

vLLM 0.30.0 loads the stock `config.json` (all three presets started; no checkpoint change).

## Not covered
- DI-1000; the official JevBench score (the accuracy figures are a P300 proxy).
- The parity arms on the pinned image were run for `bf16` only (Server Edition box, P300 c1 98.99 %, same flip item); `fp8-kv` on the
  pinned image was not re-run. Restart determinism on the pinned image: 1 of 1 restart identical (see above), which is not proof.
