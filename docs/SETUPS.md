# Round-2 setups: start -> registry id -> backend -> served path, entry -> setup, cost per item

Status 21 Nov 2026 (branch `gr2-natives-integrated-20261121`). Source of truth in code: `engine/setups.py` (stdlib only).
Rules: RULES v2.4 4.2 (live 21 Nov 16:00Z). Start list: `tests/fixtures/list-v2.4.json` (sha256 1b9f7030..., the frozen release file).

## 1. The 16 starts

"Registry id" is the `engine/registry.py` id that serves the setup (all 16 filled, 21 Nov 2026 integration; no `pending-merge` skip
is left in `tests/test_setups.py`). Two setups have one front end per start (`Setup.start_registry`, `setups.registry_id_for(setup,
start)`): `knowline` = Gen1 -> `knowline-31b-gen1`, Gen1.5 -> `knowline-31b-gen1.5`; `d3` = d3-ultra -> `d3-ultra`, WeMM-JEV ->
`wemm-jev-27b`. The preview runner passes the unit's starts and refuses (setup_unserved) when none or both match. Setup ids are mapped to registry ids explicitly: setup `d3` (vllm-sr/d3-ultra) is NOT registry `d3`
(vllm-sr/d3@225be8b, a different model; `test_registry_d3_is_not_setup_d3`).

| # | start (repo@revision) | setup | registry id | backend | served (list v2.4) | source branch |
|---|---|---|---|---|---|---|
| 1 | tattrongvu/Jeffan-31b-1710@cebfa86c | `jeffan` | `jeffan-31b-1710` | vLLM readout | yes | main |
| 2 | google/gemma-4-31B-it@842da379 | `gemma4` | `gemma-4-31b-it` | vLLM readout | yes | gr2-tmpl-gemma4-20261113 f78915a (+ docs c7bd223) |
| 3 | Qwen/Qwen3.8-27B@37561816 | `qwen38` | `qwen3.8-27b` | native torch (Qwen path, one request at a time); preview kit keeps its vLLM path | yes | tmpl-qwen38-final 0ea222b + eng-qwen38-classes 5c6d38a |
| 4 | MachinePulseAI/karpo-decision-31B@b8e6fd74 | `karpo` | `karpo-decision-31b` | native torch (karpo_gemma.py) | no | gr2-tmpl-karpo-20261121 9dfeb309 |
| 5 | PelaAI/KnowLine-31B-Gen1@7d21f783 | `knowline` | `knowline-31b-gen1` | engine-managed vLLM, KnowLine front end (Gen1) | no | eng-knowline-native-1121 |
| 6 | PelaAI/KnowLine-31B-Gen1.5@35e7d7a9 (= Gen1 weights) | `knowline` | `knowline-31b-gen1.5` | engine-managed vLLM, KnowLine front end (Gen1.5 header) | no | eng-knowline-native-1121 |
| 7 | PelaAI/KnowLine-31B-Gen2@fd99a9ed | `knowline-gen2` | `knowline-31b-gen2` | engine-managed vLLM, KnowLine front end | no | eng-knowline-native-1121 |
| 8 | Poindexter-Labs/Copernicus-31B@ae28efb0 | `copernicus` | `copernicus-31b` | engine-managed vLLM, KnowLine Gen1 front end | no | eng-knowline-native-1121 |
| 9 | sthanika-ai/Sieve-31B-v3@8fcee858 | `sieve` | `sieve-31b-v3` | native torch (native_gemma.py) | no | eng-sieve-onejev-native-1121 557186aa |
| 10 | OmniJev/OneJev1.6g-31B@d6aa28a5 | `onejev` | `onejev1.6g-31b` | native torch (native_gemma.py; > 32,768 tokens: chunked block attention) | no | eng-sieve-onejev-native-1121 557186aa |
| 11 | turion-ai/turion-jev-31b@b32ba167 | `turion` | `turion-jev-31b` | engine-managed vLLM, Turion front end (turion_sigma.py); bf16 default, di-fp8 opt-in | no | eng-turion-sigma-native-1121 |
| 12 | logitshq/Logits-Sigma-1@5ee69b5a | `logits-sigma` | `logits-sigma-1` | engine-managed vLLM, Sigma front end (turion_sigma.py) | no | eng-turion-sigma-native-1121 |
| 13 | tattrongvu/Jeffan-27B-1211@f0ce7043 | `jeffan-27b` | `jeffan-27b-1211` | native torch (Qwen path) | no | gr2-qwen-natives-20261121 598cc52 |
| 14 | vllm-sr/d3-ultra@37fee019 | `d3` | `d3-ultra` | native torch (Qwen path, family d3u) | no | gr2-qwen-natives-20261121 598cc52 |
| 15 | apertixai/cerno-27b-v1.1@9dc1b3b3 | `cerno` | `cerno-27b-v1.1` | native torch (Qwen path, FP8 as stored) | no | gr2-qwen-natives-20261121 598cc52 |
| 16 | Rover00/WeMM-JEV@a463f840 | `d3` | `wemm-jev-27b` | native torch (Qwen path, family d3) | no | gr2-qwen-natives-20261121 598cc52 |

### Served-path commands

Preview/window kit (`preview/pod/preview_run.py` with `pod/setup_routing.py`, 21 Nov 2026):
- `jeffan`, `gemma4`, `qwen38` and units without a setup field: the kit's own path, unchanged:
  `vllm serve <model_dir> --served-model-name <repo> --host 127.0.0.1 --port <p> --dtype bfloat16 ... --max-model-len 16384` + the
  fast logprob readout (kit `lib/serve.py` `serve_command`, `kit/fast_logprobs.py`).
- every other setup: the REAX engine server of the shipped tree `preview/engine/` (this repo at the integrated commit, `ENGINE_COMMIT`):
  `env RUNTIME_ALLOW_NO_AUTH=1 REAX_MAX_WAIT_MS=0 <python> -I preview/engine/engine/serve.py --model <registry id> --model-dir <model_dir> --host 127.0.0.1 --port <p>`;
  each pool row goes to `POST /v1/systemone` as `{"state", "questions"}`.
- a setup without a registry id here: the unit is not scored (`setup_unserved`), never silently on vLLM.

Engine server (production / parity, any setup): `python -m engine.serve --model <registry id> --model-dir /model [--opt k=v]`
(`/internal/v1/decide` one question per call, `/v1/systemone` many).

## 2. Entry -> setup (RULES v2.4 4.2), `engine.setups.setup_for_entry(record, start_list, known=None, architecture=None)`

Pure function of the lineage record (reax-lineage/2) and the start list; `known` = setups already assigned to earlier entries
(`"uid:<n>"`) and own models (`"repo@revision"`); `architecture` = the start-list family of the entry's weights (from scratch only).

| record | setup | rule |
|---|---|---|
| one parent (fine-tune) | that parent's setup: a start -> its list `setup`; an earlier entry / own model -> `known`, else (own model) its first named parent, recursively | `fine-tune` |
| several parents (merge) | the parent with the largest declared `share`; equal shares -> the parent named first | `merge` |
| `from_scratch: true` | the setup of the family root on the list (`families.<f>.root`: gemma4 for gemma-4-31b, qwen38 for qwen3.5-hybrid-27b) | `from-scratch` |

Errors (`SetupError.code`): `no-parents`, `bad-share` (merge parent without a numeric share), `not-a-start` (`kind: list` but repo@revision
not on the list; another revision of a listed repo is not a start), `bad-parent`, `own-without-parents`, `no-architecture-default`,
`bad-record`. `SetupPending`: an earlier entry's setup is not known yet (hold, do not refuse). The decision carries `served` (some listed
model of that setup has `served: true`) and a `trace`. Choices where the rule text is silent: shares compared as declared (0.34 > 0.33);
parents of an own model carry no shares in the schema, so the first named decides. CLI: `python -m engine.setups RECORD.json LIST.json
[--architecture F] [--known K.json]` (exit 0 decision, 2 error, 3 pending).

## 3. Cost per item relative to `jeffan` (design estimate; the GPU parity workers measure the real numbers)

cost(setup) = token factor x architecture factor x batch factor x engine factor, divided by jeffan's.

Measured anchors (this repo's docs, RTX PRO 6000):
- jeffan re-reads 19 % of DI-1000 and 36 % of P300 questions with the read-twice prompt (`docs/models/jeffan-31b-1710.md`); the second
  prompt repeats the input, so it costs 1.0 (prefix cache hit on the first copy) to 2.0 extra reads: **jeffan = 1.19-1.72 reads, 1.4 for
  planning** (public items behave like P300).
- one-request-at-a-time penalty for prefill-only items: gemma-4-31b-it bf16 8.23 / 9.61 / 10.11 decisions/s at c1 / c8 / c32
  (`docs/models/gemma-4-31b-it.md`) and pplx-decider bf16 c1 10.61 vs c16 12.73 (`docs/MODELS.md`) -> **batch factor 1.2-1.25**.
- Qwen 27B vs Gemma 31B: the kit's preview minutes 4.2 vs 5.6 -> **architecture factor 0.75**.
- engine factor E = native torch backend time per token / the vLLM path's. Not measured for any new native backend; plan with E = 1.5
  (range 1-3: no paged attention or prefix cache, eager kernels). The existing REAX native Qwen engine is E <= 1.

| setup | design (per question) | token factor | arch | batch | relative to jeffan (E = 1) | at E = 1.5 |
|---|---|---|---|---|---|---|
| `jeffan` | one read + conditional read-twice (19-36 %) | 1.4 | 1 | 1 | **1.00** | - (vLLM) |
| `gemma4` | one read | 1.0 | 1 | 1 | 0.71 | - (vLLM) |
| `qwen38` | one read, one request at a time | 1.0 | 0.75 | 1.23 | 0.66 | - (kit: vLLM) |
| `karpo` | one prefill, bidirectional, 255-code head | 1.0 | 1 | 1 | 0.71 | 1.07 |
| `onejev` | one read, in-checkpoint template | 1.0 | 1 | 1 | 0.71 | 1.07 |
| `turion` | one read (assumed; design not seen by this worker) | 1.0 | 1 | 1 | 0.71 | 1.07 |
| `knowline`, `knowline-gen2`, `copernicus` | read twice (input written twice, prompts <= 3,000 tokens; one prefill of ~2x tokens) | 2.0 | 1 | 1 | 1.43 | 2.14 |
| `sieve` | two option orders averaged (two prefills; ~1.1-1.3 if the state prefix is shared) | 2.0 | 1 | 1 | 1.43 | 2.14 |
| `logits-sigma` | read twice up to 3,000 tokens (bf16 KV; FP8 KV as submitted would be cheaper) | 2.0 | 1 | 1 | 1.43 | 2.14 |
| `jeffan-27b` | one read, bidirectional full-attention layers, one request at a time | 1.0 | 0.75 | 1.23 | 0.66 | 0.99 |
| `cerno` | read twice up to 3,000 tokens, FP8 as published, one at a time | 2.0 | 0.75 | 1.23 | 1.32 | 1.98 |
| `d3` (d3-ultra, WeMM-JEV) | loops: layers 32-43 and 44-55 run twice (64 + 24 = 88 layer passes), one at a time | 1.375 | 0.75 | 1.23 | 0.91 | 1.36 |

Multi-question blocks (requests with several questions read in one prefill, e.g. karpo-blocks / KnowLine Gen1.5 question header) make
a request cheaper per question; the preview and window pools carry one question per row, so the table counts one question per item.

Window budget check (EVAL-PLAN section 4: about 27.5 min official harness per 10-36B model at the one-read fast readout, i.e. the
`gemma4` cost 0.71; capacity about 16 h x 2 GPUs = 32 GPU-h): minutes(setup) ~ 27.5 x 1.4 x (relative to jeffan). One official pass of
the 16 listed starts (Gen1 and Gen1.5 counted twice; same weights, so 15 runs suffice):

| engine factor E (native setups) | sum of relative costs | minutes | GPU-h |
|---|---|---|---|
| 1 | 16.9 | 650 | 10.8 |
| 1.5 (planning) | 24.1 | 929 | 15.5 |
| 1.5, read-twice setups at 2 | 29.1 | 1,119 | 18.7 |
| 2 | 31.4 | 1,208 | 20.1 |
| 3 | 45.9 | 1,766 | 29.4 |

(For comparison: 16 one-read vLLM runs = 16 x 27.5 = 440 min = 7.3 GPU-h.) The starts are scored in the window next to up to 24 entries
and the champion, so at E >= 2 the window needs the second GPU-day or fewer comparator re-runs (cached start answers). Re-check with the
measured E and token factors from the parity runs before the first window.
