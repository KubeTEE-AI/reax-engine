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
