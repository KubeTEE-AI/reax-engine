# Qwen3.8-27B (stock) on the REAX Engine: readout template `qwen38`

Model: [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) @ `37561816e66b5b9153b1b64c10968c18c1e6f4a0`, the official Qwen/Alibaba Cloud
release, Apache-2.0 ("Copyright 2026 Alibaba Cloud", `LICENSE` in the repo). Registry id `qwen3.8-27b` (aliases `qwen38`, `qwen3.8`),
backend `Qwen35Backend(family="qwen38")` on the native `PplxEngine`.

**Status: reviewed s1m-supervisor 13 Nov 2026, bf16 default.** The GPU parity run (`docs/models/PARITY-qwen3.8-27b.md`) passed in
bf16: P300 agreement 98.32 % with the transformers reference at matched batching (bar 96.98 % = the reference's own batching noise
97.98 % - 1 pp), 0 confident flips (reference self-noise: 0), accuracy proxy -0.34 pp [-1.68, +0.67] (bar: lower bound >= -2 pp).
FP8 (`linear=fp8`) is an opt-in flag and **not parity-verified** (95.62 %, below the bar; accuracy unchanged). No image or serving
route was changed.

## What the template does
The stock model has no trained readout (no `decision_config.json`, no `readout.safetensors`) and **causal** attention in both layer types
(`Qwen3_5Attention.is_causal = True`, Gated-DeltaNet layers causal). The template reads it like an instruct model answering a code-choice prompt:

| part | what | where |
|---|---|---|
| prompt | the d3 contract `d3-code-readout-v1`: system line "You are a decision engine ...", user turn `State:` / `Question:` / `Options:` (one code per option) / "Reply with only the code of the best option.", Qwen chat template with thinking off (`<think>\n\n</think>\n\n` already closed, readout follows it) | `engine/d3_contract.py` (vendored from vllm-sr/d3, unchanged) |
| codes | the first 255 of `A..Z, AA..ZZ` that stay one token right after the assistant turn opens: `A..Z` = token ids 32..57, `AA` = 5840 ... `JT` = 78382 | `d3_contract.answer_codes(tokenizer)`; identical (codes and ids) to the `codes` / `token_ids` of `vllm-sr/d3` `decision_config.json` @225be8b1 |
| readout | the LM-head rows of the code tokens, `lm_head.weight[token_ids]` in fp32, times the last-position hidden state (after the final norm); softmax over the question's own options only; temperature 1.0 (no calibration) | `PplxEngine._read_weights` (`slot_lm` path, as mammoth) with `decision_cfg` from `engine/stock_qwen.py` |
| attention | causal (`PplxEngine(causal=True)`); the last layer's readout row attends to the whole prompt, as the causal model does | `attention_mode: "causal"` in the engine config |
| limits | 8,192 input tokens per question (HTTP 422 above), 1-255 options, question types choice / noul / score; step budget 16,384 tokens; no state-once sharing (that needs `prefix_bidir`) | registry `production_opts` |
| refusals | a directory with `decision_config.json`, `readout.safetensors`, `joint_config.json`, `readout.json`, `calibration.json`, `dm_config.json`, `MODEL_MANIFEST.json`, `jevk5_config.json`, `quyet_config.json`, or `auto_map` in `config.json`, tied embeddings, or other text dimensions, is refused at load | `engine/stock_qwen.py` `check_model_dir` |

Answer shapes (noul order `[false, true]`, score legend, confidence) are the d3 ones (`d3_contract.product_answer`), so the server contract
is the same as for d3.

## Architecture check against the existing Qwen3.5 families (13 Nov 2026)
| check | result | source |
|---|---|---|
| architecture class | `Qwen3_5ForConditionalGeneration` (text + vision + MTP head); the engine uses the text stack and `lm_head` | `config.json` @37561816e6 |
| text config | 64 layers = 48 linear (Gated-DeltaNet) + 16 full attention (every 4th), hidden 5120, 24 heads / 4 KV, head_dim 256, vocab 248,320, `attn_output_gate`, rope theta 1e7, `tie_word_embeddings: false` | `tests/fixtures/qwen38_config.json` |
| weights | 1,199 tensors, all bf16, 18 shards, 55,562,855,904 bytes; 850 text tensors under `model.language_model.` + `lm_head.weight` [248320, 5120] + `model.visual.*` (333) + `mtp.*` (15) | safetensors headers via HTTP range reads, `tests/fixtures/qwen38_tensors.json` |
| vs d3 / mammoth | the 850 text tensors have the same names as `vllm-sr/d3`@225be8b1 and `baselabs/mammoth-1`@61cec44c; against d3 also the same shapes and dtypes | index files + safetensors headers |
| vs pplx / d3 / reax1 / mammoth | pplx, d3, reax1 read a trained `readout.safetensors` with noncausal (or prefix_bidir) attention; mammoth reads `lm_head` rows (`slot_lm`) with prefix_bidir. The stock model = mammoth's weight layout and readout kind with causal attention and d3's prompt | `engine/pplx_engine.py` `_read_weights` |
| parameters | 27.78B = 25.62B text body (incl. embedding) + 1.27B `lm_head` + 0.46B vision + 0.42B MTP; the engine does not load vision or MTP | headers |

## Code changes (additive)
- `engine/stock_qwen.py` (new, torch-free): layout checks, `engine_config`.
- `engine/pplx_engine.py`: optional constructor argument `decision_cfg` (default `None` = unchanged behaviour); `attention_mode: "causal"` is accepted and sets `causal=True`. Every existing checkpoint takes the same branches as before.
- `engine/backends/qwen35.py`: family `qwen38` (renders and answers through `d3_contract`).
- `engine/registry.py`: entry `qwen3.8-27b`. `tests/test_registry.py`: the expected id set gained this id.
- Not touched: `vllm_readout.py` (family `jeffan` and the registry entry `jeffan-31b-1710`), `champions/`, `reax13/`, `docker/`, images, CI.

## Evidence so far (CPU, no weights)
- Prompt goldens: 5 prompts (choice with `None` and JSON option text, noul with/without descriptions, score, empty state, 30 options, non-ASCII state) rendered with the pinned tokenizer and chat template; text, token count and token-id hash are fixed in `tests/fixtures/qwen38_template.json`; the test re-derives them from the real tokenizer when `QWEN38_TOKENIZER_DIR` points at the pinned files (tokenizer.json sha256 `0997f410...`).
- Layout: tensor names and shapes of the pinned checkpoint equal what the config formulas give (`test_tensor_layout_follows_config`); a tiny random checkpoint with the real tensor names goes through the real `PplxEngine.__init__` on CPU (it asserts that nothing but `mtp.*` is left over), and its readout equals `lm_head[token_ids]` in fp32.
- The paths of the existing families are unchanged (`decision_config.json` noncausal / prefix_bidir, unknown attention modes still refused).
- The reference arm of the parity harness (`bench/qwen38_parity.py ref`) runs end to end on a tiny random Qwen3.5 model on CPU: batch 1, fp32 head and left-padded batches agree within 3e-4 (random weights, so only the plumbing is shown).
- GPU numbers (13 Nov 2026, RTX PRO 6000 Workstation Edition): see "Measured" below and `docs/models/PARITY-qwen3.8-27b.md`.

## Measured (13 Nov 2026, phase B; reviewed s1m-supervisor 13 Nov, bf16 default)
| linear mode | P300 agreement vs HF batch 1 (c1) | confident flips | accuracy proxy delta | decisions/s c1 / batched | whole-GPU peak | status |
|---|---|---|---|---|---|---|
| `bf16` (default) | 98.32 % (bar 96.98 %) | 0 (bar 0) | -0.34 pp [-1.68, +0.67] | 8.38 / 11.32 | 56.2 GiB | parity-verified |
| `fp8` (opt-in) | 95.62 % | 0 | +0.00 pp [-2.36, +2.36] | 15.38 / 18.76 | 34.2 GiB | **not parity-verified** |

Golden (FP8 run1 vs run2 across a fresh process, and `engine.serve` c1 run1 vs run2): bit-identical. Not measured: DI-1000, the official
JevBench score, Server Edition card.

## Phase B: GPU parity (one RTX PRO 6000 96 GB, class C0)
`REAX_BENCH_DATA=<public P300 + DI files> bash bench/qwen38_pod_parity.sh all` on one pod (setup, hash-verified download, tests, reference arm, REAX arm, serve + golden, report). Estimate: about 1.5 GPU-hours of work (estimate, not measured).
Acceptance (same as the Jeffan note): the REAX arm at matched batching against the transformers reference on P300 and DI-1000, accuracy-delta CI includes 0, top-answer agreement >= 97 % (bf16 expected >= 99.5 %), the golden run1 == run2 bit-identical across a fresh restart. Report FP8 (production-style) and bf16, and the reference's own batching and head-rounding noise next to them.
Gates as reviewed (s1m-supervisor 13 Nov 2026): agreement >= the reference's self-noise in the same run - 1 pp, confident
flips (reference arms agree on top-1 with p >= 0.9, engine picks another) <= the reference's own count, accuracy-proxy lower 95 % bound
>= -2 pp (non-inferiority); max |dp| is reported, not a gate. Values: `docs/models/PARITY-qwen3.8-27b.md`.

## One request per engine step (scoring path)
The template is parity-verified at batch 1 only (engine c1 vs HF batch 1, above); the batched path (8 decisions per step) did not pass
non-inferiority. So `qwen38` serves **one decision per engine step**: `max_batch_items=1` is the family default and a production option,
`Qwen35Backend.run` refuses bigger steps, its warm-up only builds single-sequence shapes, and the `engine.serve` scheduler never packs
more than the backend's `max_batch_items` (a burst of requests queues and runs one by one). `--opt max_batch_items=0` lifts the limit
for a research arm only (the parity harness does that for `--modes batched`). Measured c1 throughput (phase B): 8.38 decisions/s on P300.

## Qwen 3.8 27B line entries (`--opt accept_finetunes=true`)
Rules v2.3 score every Qwen 3.8 27B line start/entry in this template (same prompt, causal attention, code-row readout, T=1). With
`accept_finetunes=true`, `stock_qwen.plan_checkpoint` locates the text stack and the code rows for the three head classes; native readout
files and `auto_map` are reported as ignored (the engine never imports repository code):

| class | text prefix | code rows | example (pinned) |
|---|---|---|---|
| `Qwen3_5ForConditionalGeneration` | `model.language_model.` | `lm_head.weight` rows (vision tower, MTP ignored) | Qwen/Qwen3.8-27B@37561816 |
| `Qwen3_5ForCausalLM` | `model.language_model.` (or `model.`) | `lm_head.weight` rows | tattrongvu/Jeffan-27B-1211@f0ce7043; apertixai/cerno-27b-v1.1@9dc1b3b3 (FP8 compressed-tensors, dequantised to bf16 at load) |
| `Qwen3_5Model` (headless) | `language_model.` | tied `embed_tokens` rows if `tie_word_embeddings`, else the 255-row `readout.safetensors` `weight` (fp32) when its `decision_config.json` `token_ids` equal the template's code ids, else refused | vllm-sr/d3-ultra@37fee019, Rover00/WeMM-JEV@a463f840 |

All five ship tokenizers/chat templates that give the template's 255 codes and the golden prompts token for token (checked 21 Nov 2026).
Not parity-verified yet for the fine-tunes: see the GPU plan of the lead's job. The native contracts are NOT served by this template
(Jeffan-27B: noncausal + layer loop; d3-ultra: prefix_bidir + per-question temperature; WeMM: noncausal; cerno: read-twice, T 1.059).

## Other Qwen3.8-27B checkpoints
Fine-tunes of this model that carry their own readout (a `decision_config.json`, `dm_config.json`, `MODEL_MANIFEST.json`, `readout.safetensors`, custom modeling code via `auto_map`) are not served by this family: `check_model_dir` refuses them at load, and each needs its own family and parity run. `engine_config(..., attention_mode="noncausal_full_attention")` gives the same LM-head readout with noncausal layers for such a family.
