# Round-2 Qwen native setups: Jeffan-27B-1211, Cerno 27B v1.1, d3-ultra, WeMM-JEV

Status (21 Nov 2026): templates and CPU tests done; **GPU parity not yet run** (plan: `bench/natives_pod_parity.sh`).
Code: `engine/qwen_natives.py` (torch-free templates), families `jeffan27`, `cerno`, `d3u` of `engine/backends/qwen35.py`,
registry ids `jeffan-27b-1211`, `cerno-27b-v1.1`, `d3-ultra`, `wemm-jev-27b`. Every round-2 entry is scored in its base's own
setup, i.e. what the Decision Index ran ("the author's serving"). All four are one request at a time on the Qwen path.

All facts below were read as text from the pinned revisions (no author code was run); paths are repo-relative.

## Which models share a setup

Four different weight sets (different shard sha256), so four registry entries. Three new setups. WeMM-JEV needs no new code: its
prompt, attention and readout are those of the existing `d3` family.

| model @ revision | setup | prompt | attention (full-attention layers) | readout | T | re-reads | limits |
|---|---|---|---|---|---|---|---|
| tattrongvu/Jeffan-27B-1211 @ f0ce7043 | `jeffan27` (new) | Jeffan state_first code prompt (chat template) | bidirectional over the prompt | lm_head rows of 255 codes, fp32, last position | 1.0 | none (reads=1, loop P=1) | 65,536 tokens |
| apertixai/cerno-27b-v1.1 @ 9dc1b3b3 | `cerno` (new) | decider prompt, no chat template | causal | vLLM label logprobs (bf16 logits, top-300 cut), FP8 weights | 1.059 | read twice if char estimate <= 3,000 | state 16,384 tokens (truncated), row < 20,480 |
| vllm-sr/d3-ultra @ 37fee019 | `d3u` (new) | d3-code-readout-v1 + header-v1 | prefix_bidir | readout.safetensors fp32 | 1.046 for 1 question, else 1.0 | none (no loop) | 131,072 tokens per question (`validated_length`) |
| Rover00/WeMM-JEV @ a463f840 | `d3` (existing) | d3-code-readout-v1 | noncausal | readout.safetensors fp32 | 1.0 | none (permutation averaging off) | none |

## Jeffan-27B-1211 (`jeffan27`)

- Prompt: `inference/jeffan_engine/render.py` (`CodeRenderer`, reads=1, layout `state_first`): chat template with thinking off,
  system line "You are a decision engine. ...", `State:\n{state}\n\nQuestion:\n{q}\n\nOptions:`, then `enc("\n{code}:") + enc(" {option}")`
  per option in request order, `enc("\n\nReply with only the code of the best option.") + chat_post`. Options: choice
  `key: description` (or the key), noul `No / false` / `Yes / true` (or the criteria texts), score levels plus the line
  "The options are ordered levels, from the lowest to the highest." Codes: A..Z, AA.. that stay one token after the assistant
  turn opens (`answer_codes`); for this tokenizer they equal d3's 255 codes / ids. This is token for token the read-1 prompt of
  the existing jeffan-31b template (`JeffanRenderer`), so `jeffan27` reuses it and the jeffan goldens are untouched.
- Attention: `dm_config.json` `"attention": "noncausal"`; `engine.py _forward`: `mask = {"full_attention": att[:, None, None, :]...,
  "linear_attention": None}`, i.e. full-attention layers see every real prompt token, Gated DeltaNet causal. Card: "the stock causal
  mask gives a different model".
- Readout: `engine.py`: `hl = h[last]`, `W = lm_head.weight[code_ids[:K]]`, `logits = hl.float() @ W.float().t()` (bf16 autocast
  backbone), `log_softmax` over the question's codes, `answer()` softmax at T = 1. One read (`reads: 1`), options in request order.
- Loop: `config.json` `jeffan_loop {"blocks": "24-35,36-47", "passes": 1}`; `loop.py`/`hf.py`: hooks only when passes > 1;
  P = 1 is the plain model (card: "default 1"). The DI note says "one read per question".
- Limits: `max_len=65536` (engine default; card command line also passes `max_len=65536 budget=65536`), 255 codes, nothing truncated.
- DI serving: `python -m decision_index pipeline --engine jeffan_engine:DecisionEngine` (card), bf16, sdpa, transformers 5.17.0.
  Within a request prompts are right-padded to a multiple of 256 and batched; pads are masked and DeltaNet is causal, so this only
  changes numerics, not the function.

## Cerno 27B v1.1 (`cerno`)

- Engine the DI ran: `inference/evals/decision_index/engine_vllm.py` `VllmEngine` (card "The complete public suite, exactly as
  submitted"; DI note "author's serving (FP8 (compressed-tensors))"), vLLM 0.31.0 + transformers 5.17.0 (`requirements-27b-v1.1.txt`).
- Settings: `decider_config.json` `{"attention": "causal", "read_twice_tokens": 3000, "temperature": 1.059}`.
- Request path (`engine.py CernoEngine.__call__`): choice with < 2 or > 255 options, score with < 2 levels, other types ->
  `Unsupported`; questions copied as `{type, instructions, criteria}`; **read twice** when `_est_tokens(state, qs) <= 3000`, where
  `_est_tokens` = `len(json.dumps(state) + json.dumps(qs)) / 3.5` below 24,000 characters (else tokenizer count x 1.08); the
  state becomes `"{state}\n\nQuestions:\n- ...\n\nRead the same input again before answering:\n\n{state}"` (`_read_twice`,
  Python `str()` formatting of non-string values). A read-twice row over the served context falls back to one read (`VllmEngine.__call__`).
- Rows (`VllmEngine._run` + `third_party/decider/decider/prompt.py build(layout="state_first")`): one row per question;
  `render_state` (JSON with `_index` written into arrays of >= 8 items, `annotate_indices`), `render_question`, `neutralize_options`
  ("none of the above"/"none"/"n/a"/"none of these" -> "not listed here"); text `Context:\n{state}` truncated to 16,384 tokens at
  the token level then decoded; `\n\nQuestion: {q}\nOptions:` + `\n(A) {opt}` ... + `\nAnswer: (`, tokenised as ONE string for <= 10
  options (`JOINT_FIRST_PIECE`, `LOCAL_CHANGES.md` item 1), else `"\n(" + label id + ") {opt}"` from ids. No chat template, no BOS.
  Labels (`label_table`): A..Z then the first single-token two-letter strings (255).
- Readout: `SamplingParams(max_tokens=1, temperature=0.0, logprobs=300)`, `p = exp(logprob)` of the label tokens (0 if not in the
  returned top 300), `p ** (1/T)`, renormalised (uniform if all 0). vLLM's logprobs come from bf16 logits over the full vocabulary,
  so the engine computes bf16 logits with the full LM head, cuts labels below the 300th vocabulary logit and takes
  `softmax(logit / 1.059)` over the rest (identical to the author's arithmetic). Answers are rounded to 4 decimals (`format_answer`).
- Weights: FP8 compressed-tensors (`config.json quantization_config`: weights per-channel static, activations per-token dynamic,
  `ignore: ["lm_head"]`); every Linear including `in_proj_a/b` is FP8 (safetensors headers). The engine uses the stored fp8 values
  and scales as they are (`FP8W`, no re-quantization).
- Served context: `max_model_len=20480` (a row needs len + 1 <= 20,480); prefix caching on; the rows of a request in one batch.

## d3-ultra (`d3u`)

- Engine the DI ran: "Served with the model repo's own engine" (DI note) = `d3_runtime.py` (sha256 `810f88c0…`) + `d3_format.py`.
- `decision_config.json`: `format_id d3-code-readout-v1`, `attention_mode prefix_bidir`, `readout_dtype float32`,
  `prompt_layout header-v1`, `temperature 1.0`, `temperature_by_questions {"max_questions": [1, 4, 16], "temperature": [1.046, 1.0, 1.0, 1.0]}`,
  `max_length null`, `validated_length 131072`. `d3_runtime.question_cap(False)` makes the validated length the default
  per-question cap: a longer question is `max_length_exceeded` (nothing truncated; `long_context=True` lifts it, the DI did not).
- header-v1 (`d3_format.py header_lines/user_prompt`): the user turn starts with `Questions in this request:`, then every question
  of the request that validates (`d3_runtime.prepare`: `normalize_question(...).rendered`, invalid ones skipped), numbered,
  `   - {text}` per choice option (scores render as choices of their level texts), one empty line, then the d3 prompt
  (`State:` ... `Reply with only the code of the best option.`). The header sits before `State:`, so it is in the state block.
- Temperature: `d3_runtime.run` -> `request_temperature(len(prepared.questions))` -> `temperature_for`: n <= 1 -> 1.046, else 1.0.
- Attention/readout: prefix_bidir exactly as d3-turbo (state block bidirectional on itself, question block reads all, DeltaNet
  causal), `readout.safetensors` [255, 5120] in fp32. Text path otherwise identical to vllm-sr/d3@225be8b (`normalize_question`,
  `product_answer`, `_confidence` byte-identical; `render`/`probabilities` differ only by the header and state-block arguments).
- **No layer loop.** `d3_runtime.py` runs `zip(language_model.layers[:depth], config.layer_types[:depth])` once; no config file has a
  loop key. The loop [32,43],[44,55] at P = 2 named in board #74512 is the REAX 1.3 rebuild-kit patch
  (`looped-decision-model .../ref/loops.py`: "kit patch, not part of the released engine"; #74512 itself says it was not checked
  against this exact revision). The native d3-ultra setup therefore runs every layer once.
- Not served: box / track questions, images, videos (text decisions only, as the round's suite).

## WeMM-JEV (registry `wemm-jev-27b`, family `d3`)

- `d3_format.py` sha256 `3badfbc7…` = vllm-sr/d3@225be8b's (the revision the engine's d3 contract was verified against);
  `d3_runtime.py` sha256 `3a38391f…` = vllm-sr/d3 v3.1.1 / v3.1.2 (`c166d59`, `241ccd5`), which differs from 225be8b only in
  manifest verification. `decision_config.json`: `noncausal_full_attention`, `temperature 1.0`, no `prompt_layout`, codes = d3's.
- DI engine `inference/engine.py D3Engine`: `permutation_average=False` by default, batch 8 / 8,192 padded tokens per forward
  (numerics only), invalid questions raise.

## Engine changes

- `Encoded.temperature` (per item) and `PplxEngine.probs(..., temperature=list)`; `Backend.encode_request` + `request_level`, used by
  `serve.py` for cerno/d3u only (other backends keep per-question `encode`, unchanged calls).
- `PplxEngine`: pre-quantized FP8 weights (`FP8W`, compressed-tensors `weight` + `weight_scale`) used as stored in fp8 mode,
  dequantized (fp32 math) in bf16 mode; `slot_lm` readout honours `readout_dtype` (bf16) and `readout_topk` (full LM head).
- Existing families, defaults and goldens unchanged (CPU suite: see RESULT of worker eng-qwen-natives-1121).

## Production options (REAX_PROFILE=reference)

Input caps follow the author engines: jeffan27 65,536, cerno 20,479 (row + 1 <= 20,480), d3u 131,072, wemm 262,144 (the d3 family
default; the author runtime has no cap). The step budget stays 16,384 (20,480 for cerno): a longer single item runs alone in its step
(serve.py Scheduler). GPU memory at these lengths is not measured yet: `bench/natives_pod_parity.sh long` probes it.

## Not yet verified

GPU numerics of all four (parity gates P300), memory at 65k tokens (jeffan27), the FP8 engine path against vLLM's CUTLASS kernels
(cerno), state-once vs full-row prefix_bidir on d3u (the author runs `StateOnce` by default; the engine runs the full row unless
`shared_state` is set).
