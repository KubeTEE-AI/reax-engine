# Parity run: qwen3.8-27b (family `qwen38` of `Qwen35Backend`, d3 prompt + LM-head code readout)

Model: [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) @ `37561816e66b5b9153b1b64c10968c18c1e6f4a0`, Apache-2.0.
Code: this branch @ `5f6d7112e537b69fb6026a2dd885fdb5bb64fd02` (template commit `130f309d` + the `SET2=public231` switch of
`bench/qwen38_pod_parity.sh`). Driver: `SET2=public231 REAX_BENCH_DATA=<dir> bash bench/qwen38_pod_parity.sh setup download tests ref reax serve report`.
Snapshot verified by `bench.verify_snapshot` against the Hub listing of the pinned commit: 32 files ok, 0 bad, 0 missing, 0 extra.

## Measured (13 Nov 2026, one RTX PRO 6000 Blackwell Workstation Edition 96 GB, driver 595.84; torch 2.14.0+cu130, transformers 5.17.0,
flash-linear-attention 0.5.2, accelerate 1.15.0)
Items: P300 (300 open JevBench v1.6 items, 297 answered; 3 refused by both sides) and the 231 public text items (no gold). **DI-1000
was NOT run**; `SET2=public231` puts the public text items in DI-1000's place in every arm (all 231 items, also where the plan used
DI-1000@5). Prompt parity: 0 token-count mismatches between the HF reference and the engine (P300 297, public231 231).

| check (plan's acceptance) | P300 | public231 | verdict |
|---|---|---|---|
| bf16 engine c1 vs HF batch 1 (matched batching): agreement >= 97 %, accuracy-delta CI contains 0 | 98.32 %, mean abs dp 0.0061, max 0.104; acc 73.40 % -> 73.06 %, -0.34 pp [-1.68, +0.67] | 99.13 %, max 0.049 | **PASS** |
| FP8 engine c1 vs HF batch 1 (production linear mode), same bar | 95.62 %, mean abs dp 0.0250, max 0.237; acc 73.40 % -> 73.40 %, +0.00 pp [-2.36, +2.36] | 96.97 %, max 0.199 | **FAIL** (agreement below 97 % on both sets; accuracy unchanged) |
| golden: FP8 run1 vs run2 across a fresh process, c1 | 297 / 297 bit-identical; canonical sha256 of both runs `07198e1be8d4269b86b78998b4d522fff8d3078b63bcb9fca4515ea76a95e92c` | 231 / 231; `2e11b44138fac949b6c81417766228677c88a3ef6b86da2fe2fbac090b4ef61d` | **PASS** |
| golden: `engine.serve` (`REAX_PROFILE=reference`), P300 at c1, run1 vs run2 | 297 / 297 identical, max diff 0.0; files byte-identical, sha256 `cb64c5bf3b392e861b40f6cc5df7e896775bff630d6fd49fcd2669fba98de50e` | - | **PASS** |
| CPU suite on the pod with the real tokenizer | 197 passed, 3 skipped, 1 failed: `test_reference_arm_end_to_end_on_cpu` cannot run where flash-linear-attention is installed (GPU hidden: triton finds no driver; GPU visible: triton refuses CPU tensors). Test-environment limit, not a template result | | info |

### Reference noise and diagnostics (the plan's comparison matrix)
| comparison | P300 agreement | max abs dp | public231 agreement |
|---|---|---|---|
| HF left-padded batch 8 vs HF batch 1 (the reference's own batching noise) | 97.98 % | 0.062 | 99.57 % |
| HF fp32 `lm_head` vs HF bf16 head (head rounding) | 98.32 % | 0.027 | 99.13 % |
| engine bf16 batched (8 items/step) vs HF batch 1 | 96.97 % (acc -1.68 pp [-3.37, +0.00]) | 0.082 | 98.27 % |
| engine FP8 batched vs HF batch 1 | 95.62 % (acc -0.34 pp [-2.69, +1.68]) | 0.402 | 98.27 % |
| engine FP8 c1 vs HF fp32 head (layer stack only) | 96.63 % | 0.233 | 96.97 % |
| `engine.serve` P300 c1 vs c16 | 96.30 % (19 / 297 bit-identical) | 0.245 | - |

- bf16 sits inside the reference's own noise (98.3 % vs 98.0-98.3 % reference-vs-reference). FP8 loses about 2.7 points (98.3 % -> 95.6 %) of
  agreement beyond that, mostly through the layer stack (FP8 vs fp32-head reference 96.6 %), without moving P300 accuracy.
  The stock model is not fine-tuned for this prompt and has many near-ties, which online FP8 flips more easily.
- Nothing points to a template defect (prompt tokens identical, bf16 within reference noise). Whether FP8 is acceptable for this
  start model or the template should default to bf16 is a reviewer decision.

## Gates as reviewed (s1m-supervisor 13 Nov 2026, including the confident-flip and non-inferiority gates added in that review)
Bars (P300, n = 297, all from this run): **agreement** >= the reference's self-noise - 1 pp (self-noise = HF left-padded batch 8 vs HF
batch 1: 97.98 %, so the bar is 96.98 %); **confident flips** <= the reference's own count (a confident flip: the two reference arms
pick the same top-1 with p >= 0.9 and the engine picks another; reference self-noise: 0); **non-inferiority**: the lower bound of the
paired-bootstrap 95 % CI of the accuracy-proxy delta (engine - reference) >= -2 pp. max |dp| is reported, not a gate.

| arm (vs HF bf16 batch 1) | agreement | confident flips | accuracy delta pp [95 % CI] | max abs dp | verdict |
|---|---|---|---|---|---|
| reference self-noise: HF batch 8 vs batch 1 | 97.98 % (-> bar 96.98 %) | 0 (-> bar 0) | +0.00 [-1.35, +1.35] | 0.062 | bar |
| reference self-noise: HF fp32 head vs bf16 head | 98.32 % | 0 | -0.34 [-2.02, +1.01] | 0.027 | info |
| **engine bf16, c1 (default)** | **98.32 %** | **0** | **-0.34 [-1.68, +0.67]** | 0.104 | **PASS** |
| engine bf16, batched (8 items per step) | 96.97 % | 0 | -1.68 [-3.37, +0.00] | 0.082 | info (unmatched batching) |
| engine bf16, batched, vs HF batch 8 (matched batching) | 97.64 % | 0 | -1.68 [-3.37, -0.34] | 0.079 | **open**: agreement and flips pass, non-inferiority fails (CI excludes 0); the c1 gate is the reviewed one, the batched serving path needs a decision |
| engine FP8, c1 | 95.62 % | 0 | +0.00 [-2.36, +2.36] | 0.237 | FAIL (agreement, non-inferiority): opt-in, not parity-verified |
| engine FP8, batched | 95.62 % | 0 | -0.34 [-2.69, +1.68] | 0.402 | FAIL (vs HF batch 8: 95.62 %, -0.34 [-2.36, +1.35]) |

Confident flips with either reference pair as the second arm (batch 8 or fp32 head): 0 in every arm. Computed from the response files of
this run with `bench.agreement.evaluate` (agreement, CI: `bench.stats.paired_bootstrap`, 1,000 reps, seed 16) plus the flip count.
Decision (s1m-supervisor 13 Nov 2026): bf16 is the default; FP8 stays an opt-in flag labelled "not parity-verified"; no readout ranks on FP8 output.

## Throughput and memory (single pass, includes tokenisation and encode)
| arm | P300 decisions/s (c1 / batched) | public231 (c1 / batched) | load | peak (torch alloc / whole GPU) |
|---|---|---|---|---|
| FP8 (fp8-a) | 15.38 / 18.76 | 11.66 / 14.20 | 326 s (online FP8 conversion) | 27.9 GiB / 34.2 GiB |
| FP8 restart (fp8-b) | 15.35 / - | 11.65 / - | 300 s | 27.9 GiB / 33.6 GiB |
| bf16 | 8.38 / 11.32 | 7.54 / 8.62 | 7 s | 50.3 GiB / 56.2 GiB |
| HF reference bf16 batch 1 | 297 in 59 s | 231 in 42 s | 27 s | 52.1 GiB |
| `engine.serve` (`REAX_PROFILE=reference`) | P300 c1 x2 + c16 | | | 33.7 GiB whole GPU |

## Not covered
- DI-1000 (not shown to be public; not run), the official JevBench score (accuracy above is a P300 proxy).
- Server Edition card (this run: Workstation Edition); `causal-conv1d` not installed (HF reference used the slower torch path, correct).
- Co-location with a second model, multi-question state sharing (no `prefix_bidir` for this checkpoint).
