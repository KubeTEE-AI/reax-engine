# reax14 fast path (hfdi-speed-20261125)

Speed-optimised serving for the REAX 1.4 Flash / Pro Hugging Face Decision Index submissions. Same request contract, prompt
layout, weights and readout as reax14 (REAX 1.4 v1, tree ca02e864); only the karpo-family forward pass and the part scheduling change.

## What changed

| change | file | effect |
| --- | --- | --- |
| packed varlen karpo forward: sequences end to end, no padding, no dense (B,1,L,L) masks; karpo-blocks-v1 rule A through karpo-decision's packed layers (Apache-2.0, pinned c52d3507); last layer at the markers only; fused norms | `engine/backends/karpo_packed.py`, registry opt `kernel: "packed"` | karpo part mean 514 -> 220 ms (same FP8 block-128 weights) |
| global layers in one Triton kernel (sm_120) | opt `triton_attention: true` | part of the above |
| CUDA graphs for single-question sequences <= 8,192 tokens (32-token buckets, captured after the precision swap by `finalize()`) | opt `graphs: true`, `reax14_parts.build_parts` calls `backend.finalize()` | short rows 30-75 ms; ~5.6 min extra load (excluded from timing, like the kit's warm-up) |
| precision `fp8_rowwise`: karpo-decision's own serving FP8 (e4m3 weights per output row, per-row activations fused into norm/gelu, cuBLASLt `_scaled_mm`) | `reax14_precision.after_load`, `KarpoPackedBackend.quantize_rowwise` | karpo part median 74 -> 58 ms, mean 220 -> 169 ms |
| `stream_precision` load: a second 31B part streams from host RAM into FP8 layer by layer | opt `stream_precision: "fp8" \| "fp8_rowwise"` | 2x Gemma-31B FP8 duo fits one 96 GB card (peak 85.5 GiB) |
| Pro: both parts on two CUDA streams (`parallel_parts: true`) | config | duo latency ~ max(part) instead of the sum |

## Configs

| config | use |
| --- | --- |
| `reax14f-flash.json` | **Flash default**: one karpo-lineage part, `fp8_rowwise`, packed + Triton + graphs |
| `reax14f-flash-fp8.json` | Flash with the REAX 1.4 v1 FP8 block-128 recipe on the packed path |
| `reax14f-pro.json` / `reax14f-pro-rw.json` | Pro: karpo (block-128 / row-wise FP8, packed) + d3-ultra FP8 state-once, 0.5/0.5, two streams |
| `reax14f-duo-2karpo.json` | 2x Gemma-31B FP8 duo (second part streamed into FP8) |
| `reax14f-flash-ref-*.json` | reference arms (the v1 karpo path), for agreement checks |

A Flash / Pro checkpoint other than karpo-decision-31B@b8e6fd74 needs its own registry entry (factory `_karpo`, its HF repo and
revision) or `weights_revision` + `weights_revision_note` in the part.

## Measured (25 Nov 2026, one RTX PRO 6000 Blackwell Server Edition, driver 595.91, torch 2.14.0+cu130, transformers 5.17.0)

1,000 uniformly drawn public Decision Index 0.3 requests (seed 20261125, sha256 b2e6b062), one request at a time,
CUDA-synchronised wall time per request, load / graph capture / warm-up excluded. HF rule: median, mean and p80 <= 1,000 ms.

| path | median | mean | p80 | rule |
| --- | --- | --- | --- | --- |
| karpo-decision author engine, default (the board's path; board says 94 ms) | 93.9 | 276.8 | 257.6 | PASS |
| karpo-decision author engine, fp8 + triton_attention + graphs | 57.4 | 168.1 | 158.9 | PASS |
| REAX 1.4 v1 karpo part (registry SDPA, FP8 block-128) | 97.6 | 513.6 | 283.9 | PASS |
| **reax14f Flash** (`reax14f-flash.json`) | **57.7** | **169.0** | **160.5** | PASS |
| REAX 1.4 v1 duo (karpo FP8 + d3-ultra FP8) | 177.6 | 1,002.4 | 472.2 | **FAIL (mean)** |
| **reax14f Pro** (`reax14f-pro-rw.json`) | **103.5** | **500.8** | **329.3** | PASS |
| reax14f Pro, v1 karpo precision (`reax14f-pro.json`) | 117.0 | 546.7 | 381.5 | PASS |
| reax14f 2x Gemma-31B FP8 duo | 136.4 | 417.8 | 394.6 | PASS |

Trio (2x Gemma-31B FP8 + d3-ultra FP8): does not fit one 96 GB card (out of memory while loading d3-ultra, 89 GiB allocated
after the two 31B parts).

## Decisions

* Repeat runs of every fast config: bit-identical answers (max |dp| 0.0), also across processes and with a concurrent second part.
* `reax14f-flash.json` vs karpo-decision's own fp8+triton+graphs engine: 0 flips / 2,360 fields, max |dp| 2e-9.
* The d3-ultra part in Pro is bit-identical to v1 (0 flips, |dp| 0).
* Any change of kernel order moves ~0.5-1.5 % of near-tie fields on this model, in BF16 as well: v1 path vs the author's own
  BF16 engine 16 flips / 2,360; packed BF16 vs v1 BF16 13; packed FP8 block-128 vs v1 FP8 24. Field accuracy on the public
  expected answers stays the same within noise (all paired differences' 95 % CIs include 0; e.g. Flash default +0.34 pts
  [-0.35, +1.01], Pro +0.11 [-0.40, +0.62]).
* So the submission's public run must be produced with the same engine and config it ships with; then the maintainers'
  re-measurement agrees 100 %.

Bench: `bench/hfdi_speed.py` (run / compare / sample), `bench/karpo_author_run.py`, `bench/field_accuracy.py`, `bench/pod_setup_hfdi.sh`.

## 26 Nov 2026: NVFP4 karpo part and the weighted REAX 1.4 trio (`reax14f-trio-nv4w.json`)
- **NVFP4 karpo** (`precision: nvfp4`, opts `stream_precision: nvfp4`, `nvfp4_dir`): the projections come from the public
  compressed-tensors checkpoint machinez/karpo-decision-31B-NVFP4 @2ab6b034 (llm-compressor NVFP4 W4A4, calibrated static
  activation global scales), loaded layer by layer into the packed karpo backend (`engine/nv4_ct.py`: CUTLASS block-scaled FP4
  GEMM via `F.scaled_mm`, both global scales in the epilogue; activations quantized by `engine/fp4_triton.py`). Embeddings,
  norms and readout come from the BF16 checkpoint. At load, all 360 norm tensors must equal the NVFP4 checkpoint's (identity),
  and each projection's dequantized rows must be within 0.25 relative error of the BF16 rows (measured 0.095).
  `bench/nv4_check.py`: module output vs fake-quant(x) @ dequant(W)^T = 0.17 % relative (GEMM and scale conventions).
  Flash NVFP4 alone: 37 / 115 / 101 ms (row-wise FP8 on the same pod 57 / 167 / 158), 19 GiB resident; vs FP8, 58 / 2,360 fields
  flip on 1,000 rows and 1,068 / 48,330 on a 21,119-row public sample (2.2 %); bit-identical across runs and pods with the
  same driver. `nvfp4_mlp` (MLP only) 46 flips, slower: not used. `nvfp4_rtn` (own RTN of another checkpoint + donor
  activation scales) exists for members without a published NVFP4 (not used).
- **Weighted trio** utopia-r2-v1 row-wise FP8 1/2 + karpo NVFP4 1/6 + d3-ultra FP8 1/3 (weights by reax14-flash-pro on private
  cells). Serving: `stream_groups` [[utopia, karpo], [d3u]] (the two 31B parts in sequence on one CUDA stream with one shared
  graph pool; d3-ultra in parallel), 8k-token karpo packs, d3u 24k-token packs with `max_item_tokens` 100k (a request with an
  item above 24k packs all its calls under 100k: coverage and packing = the Pro duo on those rows), d3u `mlp_chunk` 24576,
  `parallel_plan`, `embed_host` for all three, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Resident 66.7 GiB.
  1,000 uniform public-0.3 rows, RTX PRO 6000 Server Edition, driver 595.91: **133 / 649 / 417 ms** (median / mean / p80),
  p95 1,070, p99 8,346, all 1,000 answered, peak 84.3 GiB allocated. Two runs: 0 flips / 2,503 fields.
  Three parallel streams OOM at row 201 (16k/50k and 8k/24k packs).
- Cross-driver: the NVFP4 part moves 46 / 2,360 near-tie fields between driver 580 and 595 (FP8: 25), and the members inside the
  trio move ~1-2 % of near-tie fields vs the same member run alone. The public run must be made with this engine and config.

## Equal-weight trio (26 Nov, flash-pro #88110)

`reax14/reax14f-trio-nv4e.json` = `reax14f-trio-nv4w.json` with the three part weights set to 1.0 (= 1/3 each after
`mix()` renormalizes); everything else is identical (huge-row packing `max_item_tokens` 100k, `parallel_plan`, stream
groups, packs, memory plan). Weights enter only `reax14_core.mix`, a CPU `fsum` after every part has run (gate off), so
GPU work and latency do not change. Evidence (`bench/replay_mix.py`): re-mixing the stored 1,000-row weighted run
(pod E, RTX PRO 6000) with its own weights reproduces all 1,000 stored answers bit-for-bit; re-mixing with equal weights
costs 9 us median / 160 us p99 per request and moves the top option on 15 of 2,503 fields. Latency of the equal trio =
the weighted run: median 133 / mean 649 / p80 417 / p95 1070 ms, 1000/1000 answered, peak 84.3 GiB, HF rule pass.

## 26 Nov 2026 (evening): REAX 1.4 release config + standalone NVFP4 load

- `reax14/reax14-release.json` = `reax14f-trio-nv4e.json` (the frozen equal trio) with the model-repo layout of
  decisionmodels/REAX-1.4: `part-utopia` (utopia-lab/utopia-r2-v1 @ee021e64, row-wise FP8), `part-karpo`
  (machinez/karpo-decision-31B-NVFP4 @2ab6b034, NVFP4), `part-d3u` (vllm-sr/d3-ultra @3ac9ff15, FP8). Serving, packing,
  memory plan and weights unchanged; `weights_repo` / `weights_revision` record each part's upstream.
- Standalone NVFP4 load (`engine/backends/karpo_packed.py` `load_text_cpu`, `nvfp4_dir` = the part's own dir): the
  NVFP4 checkpoint is the only source of the karpo part. All 422 non-projection text tensors (embed_tokens, norms, layer
  scalars) of the NVFP4 checkpoint are byte-identical to MachinePulseAI/karpo-decision-31B @b8e6fd74's (sha256 of each
  tensor's bytes via HTTP range reads), and readout.safetensors / decision_config.json / tokenizer.json / chat template
  are the same HF blobs, so the model state equals the 2c556aa two-checkpoint load. The per-load checks that need the BF16
  rows (norm identity, projection relative error) are skipped in this mode. CPU test `tests/test_nvfp4_standalone.py`;
  GPU A/B `reax14f-ab-karpo-frozen.json` vs `reax14f-ab-karpo-standalone.json` (same pod) before the public run.
