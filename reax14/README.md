# REAX Engine: reax14

`Reax14Engine` is a custom engine for the public [Decision Index kit](https://github.com/apolinario/decision-index/blob/25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d/docs/engines.md)
and an HTTP server (`serve.py`: `POST /v1/systemone`, `GET /healthz`). It is reax13 generalised: N = 1..3 **parts** on **one NVIDIA RTX PRO 6000
Blackwell 96 GB**, each part an existing, unchanged backend of the REAX Engine model registry (`engine/registry.py`, built with
`registry.build(id, part dir, **opts)`: its own head files, prompt layout, readout and temperatures). Every request goes to every part
that supports it; per-option probabilities are mixed with weights taken **only from the config** (default 0.5 / 0.5, the plain mean).

| file | role |
| --- | --- |
| `reax14_core.py` | torch-free ensemble: drives each backend as `engine/serve.py` does (request-level plan or one item per question, packing by `max_batch_tokens` / `max_batch_items`, `combine`), coverage rule, gate, TTA, mix, config validation |
| `reax14_parts.py` | builds parts from the config through the registry; pinned revisions; precision; optional CUDA-stream parallelism |
| `reax14_precision.py` | per-part precision (table below) |
| `reax14_engine.py` | kit `Engine` class (`--engine reax14_engine:Reax14Engine`) |
| `serve.py` | HTTP server (from reax13/serve.py; adds the per-request coverage provenance to every response; optional TLS 1.3, required client certificate, health-only listener: see below) |
| `kubetee_evidence.py` | `GET /kubetee/evidence` on the client-certificate listener (KubeTEE confidential-VM evidence relay; standard library only) |
| `reax14_latency.py` | latency gate harness (median / mean / p80 per request on a fixed benchmark-proportional sample) |
| `reax14-b200.json` | `reax14-release.json` with `triton_attention` off, for B200 (sm_100); see below |
| `reax15-b200.json` | `reax15-pf3-30-55-calnv4.json` (REAX 1.5, per-field cascade) with `triton_attention` off, for B200 (sm_100); see below |
| `reax15-b200-unfused.json` | `reax15-b200.json` with `nvfp4_fused` off: the fallback if the B200 gate below fails on the fused path |
| `reax14.json` | `serve.py`'s `--config` default (the image runs `reax14-release.json`): karpo-decision-31b (FP8 block-128) + d3-ultra (FP8, the registry's own W8A8 path, state-once), 0.5 / 0.5 |
| `reax14-knowline.json`, `reax14-copernicus.json` | alternative partner configs (G path through the registry vLLM backend; not GPU-tested) |
| `Dockerfile` | image (build from the repository root) |
| `SHA256SUMS` | checksums of the shipped files |

## Parts

Allowed registry ids: `karpo-decision-31b`, `knowline-31b-gen2`, `copernicus-31b`, `d3-ultra`, `jeffan-27b-1211`, `jeffan-31b-1710`
(`bison-1` only with `allow_models_pending_gate`, after Build's G1 PASS). Every part names the registry `revision` it was pinned at; a
different weight snapshot is accepted only as `weights_revision` with a `weights_revision_note` (the default config uses d3-ultra
`3ac9ff15`, which differs from the registry pin `37fee019` only in the author runtime `d3_runtime.py`, README, manifest and eval files:
all 12 safetensors, `decision_config.json` and `readout.safetensors` have identical HF blob ids). `manifest` (optional) verifies the part
directory against a sha256 manifest before loading. Parts load in config order. With `production_opts: true` (default) each part starts
from its registry `production_opts` (the recipe of the reference images); `opts` override single options.

## Precision (per part, from the config)

| part family | `bf16` | `fp8` | `fp8_mlp` (opt-in) | `nvfp4` (opt-in) |
| --- | --- | --- | --- | --- |
| karpo | registry `dtype=bf16` | after-load swap of every decoder linear (attention q/k/v/o + MLP) to FP8 e4m3, block 128x128 weights, dynamic 1x128 activations (transformers `FP8Linear` = reax13's FineGrainedFP8 layout; GEMM = reax13 `fast_fp8_gemm.py`) | MLP gate/up/down only (attention, embeddings, readout BF16/FP32) | not available |
| d3-ultra, jeffan-27b-1211 | registry `linear=bf16` | registry `linear=fp8` (W8A8, per-channel weight / per-token activation scales) | not available | registry `nvfp4` groups + scales (opts) |
| KnowLine Gen2, Copernicus, Jeffan-31B (vLLM) | registry preset | `--quantization fp8` (vLLM online FP8) | not available | not available |

`fp8_mlp` and `nvfp4` need `allow_unverified_precision: true` and their own GPU parity before they can be a default.

## Combination, coverage, gate, TTA

* **Mix**: `p(option) = sum_i w_i p_i(option) / sum_i w_i` over the parts used; `w_i` only from the config (positive numbers; the kit
  `--option` cannot set weights, gate or TTA). Choice = argmax, score = expectation, noul = P(true).
* **Coverage rule** (per request, in the response provenance): a part whose `encode` / `encode_request` raises `ValueError` (the backend
  API's "bad or too long input", e.g. karpo's 32,768-token limit) declares the request unsupported. If another part supports it, the
  supporting part(s) answer alone (weights renormalized); only if no part supports it is the request refused (`Unsupported`, HTTP 422).
  Nothing is truncated. Errors raised during a forward are real failures and are not treated as refusals. A global size proxy cap
  (`max_input_proxy_tokens`, characters of the compact request JSON / 4, as reax13) refuses absurd inputs before any work.
* **Gate** (`gate.enabled`, default off): the base part runs first; the other parts run only when the base part's largest field
  uncertainty (1 - max option probability over the request's questions) is > `tau`. `tau <= 0` = always open (identical to gate off).
* **TTA** (`tta` per part, default off): a second read with each choice question's options in reversed order, mapped back by option key
  and averaged with the first read. noul and score keep their order.
* **parallel_parts** (default off): parts run in two host threads on separate CUDA streams (reax13's Triton autotuner lock).
* **pack** (per part): `serve` (default) packs a part's items into run() calls exactly as engine/serve.py; `request` puts all items of
  the request into one call (still capped by `max_batch_items`), which the d3 state-once path needs to encode the shared state once.
* **max_pack_tokens** (per `request` part; default 100,000 for d3-ultra, 0 = no cap): no run() call packs more tokens than this
  (state-once: each shared state block once + every item's suffix, as the backend's `plan_shared` groups them). A request over the
  cap is split into consecutive calls; under the cap packing is unchanged (one call). An item that alone exceeds the cap makes the
  part declare the request unsupported (coverage rule). Reason (public 0.3 run, 23 Nov 2026): d3-ultra's FP8 MLP GEMM failed with a
  CUDA error (CUBLAS_STATUS_EXECUTION_FAILED / illegal address, poisoning the CUDA context) on long ToolRet requests whose single
  forward packed >= ~133k tokens; it ran fine up to 130k. 186 of 140,620 public requests exceed 100k (largest single item 95k).
  Split calls are logged as `split_calls` in the part's provenance.

Provenance per request (kit raw output; HTTP `provenance` without the probabilities): `coverage` (`all` / `partial`), per part `status`
(`used` / `unsupported` + reason / `skipped_by_gate`), tokens, reads, `weights_used`, `gate`, `timings_ms`, `part_probabilities`,
peak allocated / reserved GPU bytes.

HTTP answer fields (`serve.py`), besides `provenance`:

| Field | Value |
|---|---|
| `answers.<id>.probabilities` | the mixed distribution (noul: `false` / `true`, added from `noul`) |
| `answers.<id>.choice`, `.score`, `.noul` | argmax option, expectation over levels, P(true) |
| `answers.<id>.confidence` | choice and score only, computed from that answer's `probabilities` with the System One formulas: choice `(p_max - 1/n) / (1 - 1/n)`; score `max(0, 1 - sum_i p_i * abs(i - m) / MAD_unif)`, `m` the most likely level (lowest on a tie), `MAD_unif = (1/n) * sum_i abs(i - (n-1)/2)`. Noul answers have none: `noul` is the probability to read |
| `answers.<id>.legend` | score only: `{"0": criteria[0], ...}`, the request's own levels |
| `usage.input_tokens` | the **largest** `tokens` among the parts with status `used` (each part tokenizes the request its own way; the request is counted once, not summed over parts). This sets the price of a request |
| `usage.output_tokens` | `0`: the engine reads option probabilities and generates no text |

## GPU parity (22 Nov 2026, one RTX PRO 6000 Server Edition, torch 2.14.0+cu130 / transformers 5.17.0)

300 public dev requests (benchmark-proportional, seed 20261122), the 753-row latency list, one ~34k-token coverage probe; each
part's reference = its own registry engine served by `engine/serve.py` (`REAX_PROFILE=reference`). Full record: `parity.json` of the
hand-off.

| | default `reax14.json` (karpo FP8 + d3u FP8 state-once) |
| --- | --- |
| kit status | 1,054 / 1,054 ok |
| karpo part vs registry karpo (BF16) | max abs dp 0.116, 4 flips / 688 fields, mean abs dp 0.0015 (FP8 effect; the BF16 part is exact: 5.6e-17, 0 flips) |
| d3u part vs registry d3u FP8 (full rows) | max abs dp 0.117, 1 flip / 688, mean 0.0014 (state-once vs full row; same size as registry FP8 vs BF16: mean 0.0017) |
| mixed output vs offline mix of its parts | max abs dp 1.1e-16, 0 flips |
| mixed output vs offline mix of the two registry engines | max abs dp 0.057, 3 flips / 688 |
| latency, 753 lat rows (kit wall, sequential) | median 266 ms, mean 606 ms, p80 520 ms: HF rule (all <= 1,000) PASS, budget mean <= 800 PASS |
| memory | peak 64.3 GiB allocated / 69.1 GiB reserved per request (nvidia-smi max incl. load 88.4 GB) |
| coverage probe (34k tokens) | karpo `unsupported` (32,768-token limit), d3u alone (`coverage: partial`, weights_used d3u 1.0), 4.3 s |

Measured and rejected: karpo **BF16** + d3u FP8 runs out of memory on a ~16k-token karpo block (89.6 GiB allocated); d3u with the
registry's **full-row** production recipe costs 37 s on a 64-question 8k-token request (lat mean 4.8 s on the first 96 rows).
`parallel_parts` gives identical answers and a small gain (first 244 lat rows: median 278 vs 344 ms, mean 1,020 vs 1,056) and stays
off. Karpo's time is attention-bound in the registry backend (dense masks + SDPA memory-efficient kernel): FP8 linears barely change
it (lat mean 379 ms for the karpo part). Not GPU-run: gate, TTA, fp8_mlp / nvfp4, the vLLM partner configs, the Docker image, the
HTTP server.

## Run

```bash
docker build -f reax14/Dockerfile -t reax14 .            # from the repository root
# model root: /model/part-karpo = MachinePulseAI/karpo-decision-31B@b8e6fd74, /model/part-d3u = vllm-sr/d3-ultra@3ac9ff15
docker run --rm --gpus device=0 --network none --read-only --tmpfs /tmp:exec -v "$PWD/model-root:/model:ro" -p 8080:8080 reax14
# kit
docker run --rm --gpus device=0 --network none --read-only --tmpfs /tmp:exec -v "$PWD/model-root:/model:ro" -v "$PWD/rows.jsonl:/in/rows.jsonl:ro" \
  -v "$PWD/out:/out" --entrypoint python reax14 -m decision_index run --engine reax14_engine:Reax14Engine \
  --option config=/engine/reax14.json --option model=/model --rows /in/rows.jsonl --out /out/run --fresh
# latency gate on a fixed sample
python reax14_latency.py --config reax14.json --model /model --rows lat.jsonl --out latency.json
```

Unlike reax13 (one isolated backend subprocess with a request timeout), reax14 runs the parts in the kit/server process; a vLLM-backed
part runs its own vLLM server process, as its registry backend does. External requests are serialized.

## B200 config (`reax14-b200.json`)

`reax14-b200.json` is `reax14-release.json` with one change: `triton_attention` is `false` on the two karpo-family parts
(utopia, karpo). karpo-decision's Triton kernel for the global (head size 512) layers runs on sm_120 GPUs only and refuses
any other GPU at load, so the release config cannot start on a B200 (sm_100). With the switch off, those layers use
PyTorch's memory-efficient attention instead, which karpo-decision documents as slower at 8k-32k tokens and within bf16
rounding of the Triton kernel. This config is **not validated against the published score**: its parity and latency
must be measured on a B200 before its results are relied on. `tests/test_reax14_b200_config.py` fails if the two
files differ in anything else. Run it with `--config /engine/reax14-b200.json`; the image default stays the release
config.

## REAX 1.5 B200 config (`reax15-b200.json`)

`reax15-b200.json` is `reax15-pf3-30-55-calnv4.json`, the REAX 1.5 per-field cascade (k78 NVFP4, then soup NVFP4, then
d3-ultra FP8; the `config.json` published with the REAX 1.5 weights differs from it only in `_note`, `KIT_REVISION` and an omitted
`max_input_proxy_tokens`, whose default is the same 160000), with the
same single change: `triton_attention` is `false` on the two karpo-family stages (k78, soup). Everything else is as
released, including `nvfp4_fused` (one shared NVFP4 activation quantization per q/k/v and gate/up group, through the
same Triton quantizer and block-scaled matrix product as before; it does not depend on the attention kernel). Like the
1.4 file, it is **not validated against the published score or latency** until it is measured on a B200.
`tests/test_reax15_b200_config.py` fails if the two files differ in anything else. Run it with
`--config /engine/reax15-b200.json --model <REAX 1.5 model root>`.

REAX validated 1.5 on RTX PRO 6000 Blackwell (sm_120) only. `triton_attention` is sm_120-only; the NVFP4 path (the
Triton activation quantizer and `F.scaled_mm`'s block-scaled FP4 product) was written for sm_120 too, though nothing in
it checks the GPU generation and the 1.4 B200 image already serves NVFP4 projections. `nvfp4_fused` only shares one
quantization call when the calibrated input scales are bit-identical, so it should give the same output as the
unfused path; `reax15-b200-unfused.json` (the same config with `nvfp4_fused` false, checked by the same test) is in
the image so the gate below can compare the two, and so serving can fall back without a rebuild.

**Gate before serving on a B200.** Run the Decision Index 0.3 kit exactly as REAX's model card gives it, on the B200,
with `--option config=/engine/reax15-b200.json` (and once with `reax15-b200-unfused.json` on a 1,000-request sample):
all requests answered, and the 0.3 score within the agreed tolerance of REAX's own 0.3 self-run on RTX PRO 6000
(75.48). The fused and unfused runs must give the same top choice on every field; if they do not, serve the unfused
config.

## Source of truth: the engine on Hugging Face

REAX ships the 1.5 engine as the `engine/` directory of the model repository `decisionmodels/REAX-1.5`.
`kubetee/reax15-hf-engine.json` pins one revision of that repository and lists every file of its `engine/` directory
with its git blob id and sha256 (`python kubetee/hf_engine.py write <revision>` fetches it from the Hub and checks each
file against the Hub's blob id). `python kubetee/hf_engine.py check` (also `tests/test_reax15_hf_engine.py` and the
image build) fails unless every upstream file of this branch equals that pinned file, apart from the files the KubeTEE
commits change, which are listed in `kubetee/hf_engine.py`. The image carries the manifest at
`/engine/reax15-hf-engine.json` and the labels `ai.kubetee.reax.hf-engine.repo` / `.revision`; the publish record and
the provenance attestation name the same revision and the manifest's sha256.

## Transport options (serve.py)

All optional; without them the server is plain HTTP on `--port` as before, and `POST /v1/systemone` is handled the same way in every mode.

| flag | effect |
| --- | --- |
| `--ssl-certfile`, `--ssl-keyfile` | the main listener speaks TLS 1.3 only (the handshake runs in the request thread, within the request deadline below) |
| `--ssl-ca-certs` | every client must present a certificate signed by this CA, or the handshake fails; also serves `GET /kubetee/evidence` |
| `--health-only-port` | a second, plain-HTTP listener that answers only `GET /healthz` (same readiness as the main listener) and 404 to everything else; requires `--ssl-ca-certs` |

Connection limits, in every mode and per listener (the two listeners never share a limit):

| listener | concurrent connections | handshake + request headers, from accept | each read or write after that |
| --- | --- | --- | --- |
| main (`--port`) | 128 | 10 s | 30 s |
| health-only | 16 | 5 s | 5 s |

A connection over the cap is closed at accept; one that has not sent its request headers by the deadline is closed without a
response. Requests still run one at a time on the engine, so connections beyond the first wait for it, not for the socket.

`/kubetee/evidence` relays the in-guest attestation agent (`127.0.0.1:8006`) and, with `KUBETEE_EVIDENCE_MINT_FRESH=1` and a
`?nonce=<64 hex>`, fresh GPU evidence through NVML. Environment: `KUBETEE_INITDATA_B64`, `KUBETEE_EVIDENCE_MINT_FRESH`,
`KUBETEE_EVIDENCE_GPU_COUNT` (default 1), `KUBETEE_EVIDENCE_GPU_ARCH` (default `BLACKWELL`), `KUBETEE_EVIDENCE_ROLE`,
`KUBETEE_EVIDENCE_DOMAIN`, `KUBETEE_EVIDENCE_EPOCH_TTL_S`, `KUBETEE_EVIDENCE_TEE_KEY`, `KUBETEE_AA_BASE`. It fails closed (503).

## Tests

CPU: `python -m pytest -q tests/test_reax14.py` (fake registry backends: config-only weights, coverage cases with provenance, gate
equivalence at tau 0, TTA round-trip, serve.py-equivalent packing, registry pins, precision mapping, latency harness, kit adapter,
HTTP); `tests/test_reax14_transport.py` and `tests/test_kubetee_evidence.py` (TLS, client certificates, health-only listener,
evidence route with the agent mocked); `tests/test_reax14_response_shape.py` (usage, confidence and legend, and every question type against the field checks of LiteLLM's decisions provider, vendored in `tests/litellm_decisions_schema.py`). GPU parity: `bench/reax14_parity.py` (each part vs its own registry engine served by `engine/serve.py`, mixed output vs an
offline mix, latency, memory). Results and status: see the hand-off notes of the branch.

Code: MIT. `fast_fp8_gemm.py` (copied into the image from reax13/) stays Apache-2.0 (reax13/third_party/finegrained-fp8/LICENSE).
Model weights keep their own licences (registry `licence_notice`).
