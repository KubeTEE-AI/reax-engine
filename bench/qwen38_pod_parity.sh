#!/usr/bin/env bash
# Phase B of the stock Qwen/Qwen3.8-27B template (registry id qwen3.8-27b): parity on ONE rented 96 GB GPU (RTX PRO 6000 Blackwell or
# equivalent), docker-free. Public model + public evaluation sets + our public code only (confidentiality class C0).
#
#   REAX_BENCH_DATA=/workspace/data bash bench/qwen38_pod_parity.sh <step> [<step> ...]
#
# steps (in this order; `all` = every step; each is restartable and skips finished work):
#   setup     venv with the pinned stack of docker/ref-qwen35 (torch 2.14.0+cu130, transformers 5.17.0, fla 0.5.2, ...), pip freeze
#   download  pinned snapshot (registry revision) + bench.verify_snapshot against the Hub listing (sha256 / git blob sha1 of every file)
#   tests     the CPU test suite on the pod, with the real tokenizer goldens (QWEN38_TOKENIZER_DIR)
#   ref       reference arm (transformers bf16): A = batch 1, native head, P300 + DI-1000;  B = batch 1, fp32 head, P300 + DI-1000@5;
#             C = left-padded batches of 8, native head, P300 + DI-1000@5 (the reference's own batching noise)
#   reax      REAX arm, three weight loads: fp8-a = FP8 c1 + batched, P300 + DI-1000;  fp8-b = restart, FP8 c1, P300 + DI-1000@5 (golden run2);
#             bf16 = bf16 c1 + batched, P300 + DI-1000@5
#   serve     engine.serve with REAX_PROFILE=reference (the production recipe), decide_dump P300 at c1 twice (run1 == run2), once at c16
#   report    bench.qwen38_parity compare of every arm pair -> $WORK/out/REPORT-*.json + summary.txt
# Environment: WORK (/workspace/qwen38)  REAX_BENCH_DATA (required for ref/reax/serve/report)  REPO (this repo)  PORT (8741)
#   DI (1000)  DI_SUB (5: the every-Kth subset used for the extra arms)  PYTHON (python3 for `setup`)
#   SET2 (di: DI-1000 is the second set; SET2=public231 replaces DI-1000 and DI-1000@K by the 231 public text items, no gold, no DI file needed)
#   MODEL_REPO / MODEL_REV / MODEL_TAG (default: the registry's Qwen/Qwen3.8-27B): another Qwen 3.8 27B line checkpoint; weights go to
#   $WORK/weights/$MODEL_TAG, outputs to $WORK/out/$MODEL_TAG, and the REAX arms + serve get --opt accept_finetunes=true
#   ARMS (fp8,bf16) / BF16_MODES (c1,batched): e.g. ARMS=bf16 BF16_MODES=c1 for the one-request scoring path only
# Writes only under $WORK. Rents and stops nothing on the provider side: the lead releases the pod (gpu-broker release) afterwards.
set -euo pipefail

REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
WORK=${WORK:-/workspace/qwen38}
DI=${DI:-1000}; DI_SUB=${DI_SUB:-5}; PORT=${PORT:-8741}; SET2=${SET2:-di}
if [ "$SET2" = di ]; then S2FULL="di:$DI"; S2SUB="di:$DI@$DI_SUB"; S2FILE=di5k-rows.jsonl; else S2FULL=$SET2; S2SUB=$SET2; S2FILE=jevbench_public231.jsonl; fi
MODEL_TAG=${MODEL_TAG:-}
if [ -n "$MODEL_TAG" ]; then M=$WORK/weights/$MODEL_TAG; OUT=$WORK/out/$MODEL_TAG; LOGS=$WORK/logs/$MODEL_TAG; FT=(--opt accept_finetunes=true)
else M=$WORK/weights/qwen3.8-27b; OUT=$WORK/out; LOGS=$WORK/logs; FT=(); fi
VENV=$WORK/venv
ARMS=${ARMS:-fp8,bf16}; BF16_MODES=${BF16_MODES:-c1,batched}   # ARMS=bf16 BF16_MODES=c1: the scoring path only (no FP8, no batched arm)
PY=$VENV/bin/python
mkdir -p "$WORK" "$OUT" "$LOGS"
cd "$REPO"
log() { echo "[$(date -u +%T)] $*" | tee -a "$LOGS/steps.log"; }
spec() { python3 -m engine.registry qwen3.8-27b | python3 -c "import json,sys; print(json.load(sys.stdin)[sys.argv[1]])" "$1"; }
REV=${MODEL_REV:-$(spec revision)}; REPOID=${MODEL_REPO:-$(spec hf_repo)}
if [ -n "$MODEL_TAG" ] && { [ -z "${MODEL_REPO:-}" ] || [ -z "${MODEL_REV:-}" ]; }; then echo "MODEL_TAG needs MODEL_REPO and MODEL_REV (full sha)"; exit 2; fi
DATA=${REAX_BENCH_DATA:-}
need_data() { [ -n "$DATA" ] && [ -f "$DATA/p300-input.jsonl" ] && [ -f "$DATA/$S2FILE" ] || { echo "set REAX_BENCH_DATA to the directory with p300-input.jsonl, p300-gold.jsonl, di5k-rows.jsonl, di5k-ids.json (bench/sets.py)"; exit 2; }; }
need_weights() { [ -f "$M/.verified-$REV" ] || { echo "run the download step first ($M/.verified-$REV missing)"; exit 2; }; }
have() { [ -s "$1" ]; }   # an output file exists: skip

step_setup() {
  [ -x "$PY" ] && { log "setup: venv exists"; return; }
  log "setup: venv $VENV"
  python3 -m venv "$VENV"
  "$PY" -m pip install -q "pip==26.2.1"
  PIP_CONFIG_FILE=/dev/null "$PY" -m pip install -q torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu130
  "$PY" -m pip install -q "transformers==5.17.0" "accelerate==1.15.0" "safetensors==0.8.0" "flash-linear-attention==0.5.2" "kernels==0.16.1" \
      "huggingface-hub==1.31.0" "einops==0.8.2" hf_xet pillow numpy "uvicorn==0.29.0" "uvloop==0.22.1" "httptools==0.8.0" aiohttp pytest
  "$PY" -m pip freeze > "$OUT/pip-freeze.txt"
  "$PY" -c "import torch, fla, transformers; print('versions', torch.__version__, fla.__version__, transformers.__version__, torch.cuda.is_available())" | tee -a "$LOGS/steps.log"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$OUT/gpu.txt"
}

step_download() {
  [ -f "$M/.verified-$REV" ] && { log "download: already verified"; return; }
  df -BG --output=avail "$WORK" | tail -1 | awk -v w="$WORK" '{ if ($1+0 < 130) { print "need >= 130 GB free in " w ", have " $1; exit 1 } }'
  log "download: $REPOID @ $REV -> $M"
  "$PY" -c "import sys; from huggingface_hub import snapshot_download as s; s(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])" "$REPOID" "$REV" "$M"
  "$PY" -m bench.verify_snapshot "$REPOID" "$REV" "$M" --manifest "$OUT/MANIFEST.sha256" | tee "$OUT/verify.json"   # exit 1 on any mismatch (set -e)
  touch "$M/.verified-$REV"
  log "download: verified, manifest $OUT/MANIFEST.sha256"
}

step_tests() {
  need_weights
  QWEN38_TOKENIZER_DIR=$M "$PY" -m pytest -q tests 2>&1 | tee "$OUT/cpu-tests-on-pod.txt" | tail -3
}

ref_arm() {  # tag batch head sets
  local tag=$1 batch=$2 head=$3 sets=$4
  have "$OUT/$tag.meta.json" && { log "ref $tag: done"; return; }
  log "ref $tag (batch $batch, head $head, sets $sets)"
  "$PY" -m bench.qwen38_parity ref --model "$M" --sets "$sets" --out-dir "$OUT" --tag "$tag" --batch "$batch" --head "$head" --data-dir "$DATA" 2>&1 | tee "$LOGS/$tag.log"
}
step_ref() {
  need_weights; need_data
  ref_arm ref-b1-native 1 native "p300,$S2FULL"
  ref_arm ref-b1-fp32 1 fp32 "p300,$S2SUB"
  ref_arm ref-b8-native 8 native "p300,$S2SUB"
}

reax_arm() {  # tag linear modes sets [extra args]
  local tag=$1 linear=$2 modes=$3 sets=$4; shift 4
  have "$OUT/$tag.meta.json" && { log "reax $tag: done"; return; }
  log "reax $tag (linear $linear, modes $modes, sets $sets)"
  ( while :; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 2; done > "$OUT/$tag.mem.csv" 2>/dev/null ) & local S=$!
  "$PY" -m bench.qwen38_parity reax --model "$M" --sets "$sets" --out-dir "$OUT" --tag "$tag" --linear "$linear" --modes "$modes" --data-dir "$DATA" "${FT[@]}" "$@" 2>&1 | tee "$LOGS/$tag.log" || { kill $S 2>/dev/null; return 1; }
  kill $S 2>/dev/null || true; wait $S 2>/dev/null || true
  sort -n "$OUT/$tag.mem.csv" | tail -1 > "$OUT/$tag.peak-mem-mib.txt"
}
step_reax() {
  need_weights; need_data
  export HF_HUB_OFFLINE=1 CIE_LAZY_LOAD=1
  if [[ ",$ARMS," == *",fp8,"* ]]; then
    reax_arm reax-fp8-a fp8 c1,batched "p300,$S2FULL" --warm-steps 200
    reax_arm reax-fp8-b fp8 c1 "p300,$S2SUB" --warm-steps 200                    # fresh process: golden run2
  fi
  CIE_LAZY_LOAD=0 reax_arm reax-bf16 bf16 "$BF16_MODES" "p300,$S2SUB" --warm-steps 0   # bf16 weights (55.6 GB) next to the activations
}

step_serve() {
  need_weights; need_data
  export HF_HUB_OFFLINE=1 CIE_LAZY_LOAD=1 RUNTIME_ALLOW_NO_AUTH=1 REAX_PROFILE=reference
  have "$OUT/serve-c1-run2.json" && { log "serve: done"; return; }
  log "serve: engine.serve (REAX_PROFILE=reference) on :$PORT"
  ( while :; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 2; done > "$OUT/serve.mem.csv" 2>/dev/null ) & local S=$!
  "$PY" -m engine.serve --model qwen3.8-27b --model-dir "$M" --port "$PORT" "${FT[@]}" > "$LOGS/serve.log" 2>&1 & local SRV=$!
  for _ in $(seq 1 1800); do curl -sf -m 3 "http://127.0.0.1:$PORT/health" > /dev/null && break; kill -0 $SRV 2>/dev/null || { tail -40 "$LOGS/serve.log"; echo "server exited"; kill $S 2>/dev/null; exit 3; }; sleep 2; done
  curl -sf -m 3 "http://127.0.0.1:$PORT/health" > /dev/null || { echo "server not healthy after 60 min"; kill $SRV $S 2>/dev/null; exit 3; }
  python3 tools/decide_dump.py dump --url "http://127.0.0.1:$PORT" --items "$DATA/p300-input.jsonl" --conc 1 --out "$OUT/serve-c1-run1.json" --contract systemone
  python3 tools/decide_dump.py dump --url "http://127.0.0.1:$PORT" --items "$DATA/p300-input.jsonl" --conc 1 --out "$OUT/serve-c1-run2.json" --contract systemone
  python3 tools/decide_dump.py dump --url "http://127.0.0.1:$PORT" --items "$DATA/p300-input.jsonl" --conc 16 --out "$OUT/serve-c16.json" --contract systemone
  curl -s "http://127.0.0.1:$PORT/health" > "$OUT/serve-health.json" || true
  kill $SRV 2>/dev/null || true; wait $SRV 2>/dev/null || true
  kill $S 2>/dev/null || true; wait $S 2>/dev/null || true
  sort -n "$OUT/serve.mem.csv" | tail -1 > "$OUT/serve.peak-mem-mib.txt"
  python3 tools/decide_dump.py compare "$OUT/serve-c1-run1.json" "$OUT/serve-c1-run2.json" | tee "$OUT/serve-golden-run1-vs-run2.txt" || true
  python3 tools/decide_dump.py compare "$OUT/serve-c1-run1.json" "$OUT/serve-c16.json" | tee "$OUT/serve-c1-vs-c16.txt" || true
}

step_report() {
  need_data
  { echo "== $(date -u +%FT%TZ)  repo $(git rev-parse HEAD)  revision $REV"
    if [ -f "$OUT/gpu.txt" ]; then cat "$OUT/gpu.txt"; fi
    "$PY" -m bench.qwen38_parity report --out-dir "$OUT" --data-dir "$DATA" --di "$DI" --sub "$DI_SUB" $([ "$SET2" = di ] || echo --second "$SET2")
    for p in "$OUT"/*.peak-mem-mib.txt; do if [ -f "$p" ]; then echo "$(basename "$p"): $(cat "$p") MiB (whole GPU)"; fi; done
  } > "$OUT/summary-full.txt"; cat "$OUT/summary-full.txt"
}

STEPS=("$@"); [ "${STEPS[0]:-}" = all ] && STEPS=(setup download tests ref reax serve report)
[ ${#STEPS[@]} -gt 0 ] || { sed -n 2,22p "$0"; exit 2; }
for s in "${STEPS[@]}"; do
  case "$s" in setup|download|tests|ref|reax|serve|report) "step_$s" ;; *) echo "unknown step $s"; exit 2 ;; esac
done
log "done: ${STEPS[*]}"
