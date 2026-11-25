#!/usr/bin/env bash
# GPU parity run of the karpo family (karpo-decision-31b, template karpo-blocks-v1; docs/models/karpo-decision-31b.md) on ONE 96 GB
# card. Runs INSIDE a venv with the author's pins (torch 2.14.1+cu130, transformers 5.21.0, accelerate 1.15.0, safetensors 0.8.0)
# plus huggingface_hub, uvicorn, aiohttp, numpy, pillow. Rents, stops and deletes nothing on the provider side. One phase per call:
#
#   WORK=/workspace/karpo DATA_P300=/workspace/data/p300 KEYS=/workspace/p300-keys-297.json \
#     bash bench/karpo_parity.sh <env|fetch|render-check|ref-bf16|ref-bf16-eager|ref-fp32|arm-c1|arm-c8|load|gates|all>
#
#   DATA_P300  dir with p300-input.jsonl (+ p300-gold.jsonl): the public open split of JevBench v1.6 (class C0), as in the gemma4 run
#   KEYS       JSON list of the 297 item keys of the earlier gates (the reference runs only these; gates use items answered by both)
#   GATES      path of gates.py (lead's copy of tmpl-final/scripts/gates.py)
#   CPU_GIB    ref-fp32 CPU share of the offload (default 34, as the gemma4 fp32 run on a 62 GB-RAM pod; the rest spills to disk)
# Server: REAX server on :8741 (loopback), token S1M_INTERNAL_TOKEN=parity. Knob: DRY_RUN=1 prints the commands only.
set -euo pipefail

PHASE=${1:?usage: bench/karpo_parity.sh <phase>}
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
WORK=${WORK:-/workspace/karpo}; OUT=$WORK/out; PY=${PY:-python3}; DRY=${DRY_RUN:-0}
M=$WORK/weights/karpo-decision-31b
REPO=MachinePulseAI/karpo-decision-31B; REV=b8e6fd7463cea8662c556d6257955d7ef9c10d19
SPORT=8741; URL=http://127.0.0.1:$SPORT
export S1M_INTERNAL_TOKEN=parity HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
cd "$ROOT"; export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUT"
log() { echo "[$(date -u +%T)] $*"; }
run() { if [ "$DRY" = 1 ]; then echo "+ $*"; else "$@"; fi; }
need() { [ -n "${!1:-}" ] || { echo "set $1 (see the header of $0)"; exit 2; }; }

SRV_PID=""; MEM_PID=""
stop_server() { [ -n "$MEM_PID" ] && kill "$MEM_PID" 2>/dev/null || true; [ -n "$SRV_PID" ] && kill "$SRV_PID" 2>/dev/null && wait "$SRV_PID" 2>/dev/null || true; SRV_PID=""; MEM_PID=""; }
trap stop_server EXIT
start_server() {  # tag
  log "REAX server: --model karpo-decision-31b ($1)"
  if [ "$DRY" = 1 ]; then echo "+ $PY -m engine.serve --model karpo-decision-31b --model-dir $M --host 127.0.0.1 --port $SPORT"; return 0; fi
  "$PY" -m engine.serve --model karpo-decision-31b --model-dir "$M" --host 127.0.0.1 --port $SPORT > "$OUT/server-$1.log" 2>&1 &
  SRV_PID=$!
  ( while sleep 2; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; done > "$OUT/gpu-mem-$1.txt" ) & MEM_PID=$!
  for _ in $(seq 1 300); do curl -sf -m 3 "$URL/health" >/dev/null && { log "server ready"; return 0; }; kill -0 $SRV_PID || { tail -30 "$OUT/server-$1.log"; exit 3; }; sleep 3; done
  echo "server not healthy after 900 s"; exit 4
}
agree() {  # tag workers ref-file
  run "$PY" -m bench.agreement --ref "$3" --cand "$URL" --contract s1 --set p300 --data-dir "$DATA_P300" --workers "$2" \
      --cand-cache "$OUT/cand-p300-$1.jsonl" --out "$OUT/agreement-$1.json"
}
ref() {  # name dtype attn [extra]
  need DATA_P300; need KEYS
  log "HF reference $1 ($2, $3)"
  run "$PY" -m bench.karpo_reference hf-run --model-dir "$M" --set p300 --data-dir "$DATA_P300" --keys "$KEYS" --dtype "$2" --attn "$3" \
      --out "$OUT/ref-$1.jsonl" "${@:4}"
}

case "$PHASE" in
  env)
    run nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
    run "$PY" -c 'import torch,transformers,accelerate,safetensors;print("VERS",torch.__version__,transformers.__version__,accelerate.__version__,safetensors.__version__,torch.cuda.is_available())'
    ;;
  fetch)
    log "download $REPO@$REV (assets excluded) and verify the sha256 manifest"
    run hf download "$REPO" --revision "$REV" --local-dir "$M" --exclude "assets/*"
    run bash -c "cd '$M' && sha256sum -c '$ROOT/manifests/karpo-decision-31b-b8e6fd74.sha256'"
    ;;
  render-check)  # CPU: reference renderer == engine renderer on every P300 item; digest + token-length quantiles
    need DATA_P300
    run "$PY" -m bench.karpo_reference render-check --tokenizer "$M" --set p300 --data-dir "$DATA_P300" --out "$OUT/render-check.json"
    ;;
  ref-bf16) ref bf16-sdpa bfloat16 sdpa ;;                        # REF  (what the author serves: bf16)
  ref-bf16-eager) ref bf16-eager bfloat16 eager ;;                # REF2 (self-noise: same reference, eager attention)
  ref-fp32) ref fp32 float32 sdpa --offload-folder "$WORK/offload" --gpu-gib 86 --cpu-gib "${CPU_GIB:-34}" ;;   # adjudicates flips
  arm-c1) need DATA_P300; start_server c1; agree c1 1 "$OUT/ref-bf16-sdpa.jsonl"; stop_server ;;
  arm-c8) need DATA_P300; start_server c8; agree c8 8 "$OUT/ref-bf16-sdpa.jsonl"; stop_server ;;
  load)  # closed-loop latency/throughput at c1 and c8 (not a gate)
    need DATA_P300; start_server load
    run "$PY" -m bench.loadgen --url "$URL" --contract s1 --set p300 --data-dir "$DATA_P300" --concurrency 1,8 --seconds 60 --out "$OUT/load-p300.json"
    stop_server ;;
  gates)
    need DATA_P300; need GATES
    for R in bf16-sdpa fp32; do
      [ -f "$OUT/ref-$R.jsonl" ] || continue
      R2=$([ $R = bf16-sdpa ] && echo bf16-eager || echo bf16-sdpa)
      run "$PY" "$GATES" --repo "$ROOT" --data "$DATA_P300" --ref "$OUT/ref-$R.jsonl" --ref2 "$OUT/ref-$R2.jsonl" \
          --cand engine-c1="$OUT/cand-p300-c1.jsonl" --cand engine-c8="$OUT/cand-p300-c8.jsonl" --json "$OUT/gates-vs-$R.json"
    done ;;
  all)
    for p in env fetch render-check ref-bf16 ref-bf16-eager arm-c1 arm-c8 load ref-fp32 gates; do bash "$0" "$p"; done ;;
  *) echo "unknown phase $PHASE"; exit 2 ;;
esac
