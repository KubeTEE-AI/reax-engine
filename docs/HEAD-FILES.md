# Head files of the native setups (RULES v2.5-v2.7 4.2)

> Where a setup reads its answers through a head file that ships with the model, we use the head file in the repo of the model
> being scored; without one, we use the head file of the model whose setup it gets (for a merge, the parent with the largest
> share). The head file must have the start's file name and shape and an allowed format; one that does not fit is an
> incompatible setup, and we do not fall back silently.

Code: `engine/head_files.py` (`resolve`, `SOURCES`, format checks), stdlib only. Order for each head file:

1. the scored model's directory: used as is (origin `model`), never mixed with or replaced by the source's file;
2. else the setup's source model (origin `source`): `head_dir=` / `$REAX_HEAD_DIR` if it holds the file, else the engine's own
   copy in `engine/head_sources/<registry id>/` (small JSON files only). Every source file must hash to its pin;
3. else `IncompatibleSetup("incompatible setup: ...")` (also for a file of the wrong shape, schema or format).

Each backend records the provenance (`name`, `path`, `origin`, `sha256`) in `backend.head_files`. Pins are the HF LFS sha256 or
the sha256 of the git blob whose git oid equals the HF tree entry at the pinned revision (checked 22 Nov 2026).

| setup (registry id) | head files the backend reads from the model dir | source pin (repo@revision, sha256) | shape / schema checked | not head files |
|---|---|---|---|---|
| karpo (karpo-decision-31b) | readout.safetensors, decision_config.json | karpo-decision-31B@b8e6fd74: `ccb630d8...`, `9a450270...` (manifest) | [codes, hidden] in readout_dtype, one `weight`; karpo-blocks-v1 config | - |
| sieve (sieve-31b-v3) | head.pt (safe literal reader) | Sieve-31B-v3@8fcee858 `75b2073d...` | letters, bidirectional, serving policy, prompt format | - |
| onejev (onejev1.6g-31b) | decision_config.json | OneJev1.6g-31B@d6aa28a5 `eb519ccf...` | must equal the reviewed contract | chat_template.jinja (hash-checked tokenizer file) |
| knowline Gen1 (knowline-31b-gen1) | temperatures.json | KnowLine-31B-Gen1@7d21f783 `463a46c5...` (bundled) | object {noul/choice/score: positive number} (the author's `--temperatures` format) | lm_head (tied embedding, weights) |
| knowline Gen1.5 (knowline-31b-gen1.5) | temperatures.json | KnowLine-31B-Gen1.5@35e7d7a9 `463a46c5...` (bundled) | as Gen1 | as Gen1 |
| knowline-gen2 (knowline-31b-gen2) | temperatures.json | KnowLine-31B-Gen2@fd99a9ed `9b4e8ed4...` (bundled) | as Gen1 | as Gen1 |
| copernicus (copernicus-31b) | none: the repo ships no temperatures.json and the DI ran copernicus_server.py without `--temperatures` (T = 1) | - | - | everything (a scored model's temperatures.json is not read) |
| turion (turion-jev-31b) | calibration.json, prompt_config.json | turion-jev-31b@b32ba167 `1825117d...`, `f1b59802...` (bundled) | `temperatures` object {choice/noul/score: positive}; prompt_config keys repeat_max_chars/layout/max_slots over the author's defaults = v2, 255, 12000 | turion_jev.json (not read by the engine or the author's predictor), lm_head |
| logits-sigma (logits-sigma-1) | merge.json (only its `decision_config`) | Logits-Sigma-1@5ee69b5a `bc442114...` (bundled) | `decision_config` object, layout v5, not bidirectional | lm_head |
| jeffan-27b (jeffan-27b-1211) | dm_config.json | Jeffan-27B-1211@f0ce7043 `580d115f...` (bundled) | attention noncausal, readout code, layout state_first, reads 1, loop passes 1 | the code readout = lm_head.weight rows in the shards; config.json jeffan_loop |
| cerno (cerno-27b-v1.1) | decider_config.json | cerno-27b-v1.1@9dc1b3b3 `c883429a...` (bundled) | attention causal, temperature > 0, read_twice_tokens int >= 0, neutralize_none bool | the label readout = lm_head.weight rows in the shards |
| d3 / d3-ultra (d3-ultra) | decision_config.json, readout.safetensors | d3-ultra@37fee019 `607d50a7...` (bundled), `a60b7a43...` (LFS; give via head_dir) | d3-code-readout-v1, prefix_bidir, header-v1, 255 codes, fp32 readout; readout one `weight` [255, hidden] F32/BF16/F16 | - |
| d3 / WeMM-JEV (wemm-jev-27b) | decision_config.json, readout.safetensors | WeMM-JEV@a463f840 `fe87936d...` (bundled), `cda91c34...` (LFS; give via head_dir) | d3-code-readout-v1, noncausal_full_attention, 255 codes, fp32 readout; readout as d3-ultra | - |

The vLLM-served setups (jeffan, gemma4, qwen38) read their readout from the weights (lm_head rows) and have no head file.
Tokenizer files and chat templates are part of the scored model's tokenizer, not head files.

## The preview runner and head files (served-fix-1122, 22 Nov 2026)

The GPU preview smoke found that a unit could not be scored at all in the native Sieve setup: the kit's staging filter drops `*.pt`, so the
scored model's `head.pt` never reached the model directory, and the runner never set `REAX_HEAD_DIR` for a model without its own file.

* `engine/setups.py` `Setup.head_files` declares, per setup, every file besides weights / tokenizer / `config.json` that the backend reads
  from the scored directory (tests/test_setups.py ties it to `SOURCES`). The runner stages the declared files the kit filter would drop
  (only Sieve's `head.pt`) by exact name, size-capped, from the unit's own pinned revision.
* `head_files.start_sources(registry_id)` lists the start's head files the engine does NOT bundle (karpo's `readout.safetensors` and
  `decision_config.json`, Sieve's `head.pt`, OneJev's `decision_config.json`, the d3-ultra / WeMM-JEV `readout.safetensors`). For a scored
  model that lacks one, the runner downloads it from the START's repo at its pinned revision, checks the sha256, and starts the engine
  with `REAX_HEAD_DIR` set to that directory. The engine uses it only for a missing file and re-checks the pin; a stand-in is refused by
  both. Bundled JSON files (`engine/head_sources/`) need nothing from the runner.
* Nothing falls back silently: a start file that cannot be fetched, or is not the pinned one, fails the unit with the reason.
