#!/usr/bin/env bash
# GPU parity of the round-2 Qwen native setups (engine/qwen_natives.py) on ONE rented 96 GB GPU per setup group (RTX PRO 6000
# Blackwell class), docker-free. Public weights + public evaluation sets + our code only (confidentiality class C0).
#
#   SETUP=<jeffan27|cerno|d3u|wemm> REAX_BENCH_DATA=/workspace/data bash bench/natives_pod_parity.sh <step> [<step> ...]
#
# steps (each restartable; `all` = every step in this order):
#   setup     engine venv (the pinned stack of bench/qwen38_pod_parity.sh: torch 2.14.0+cu130, transformers 5.17.0, fla 0.5.2);
#             SETUP=cerno also a second venv with vllm==0.31.0 (the author's pin, requirements-27b-v1.1.txt)
#   download  pinned snapshot (registry revision) + bench.verify_snapshot (sha256 / git blob sha1 of every file)
#   tests     the CPU suite on the pod with NATIVES_TOKENIZER_DIR built from the downloaded snapshot
#   ref       reference arms on P300: ref-bf16 (the author's numerics: jeffan27/d3u/wemm transformers bf16; cerno = stock vLLM 0.31.0
#             as engine_vllm.VllmEngine) and ref-fp32 (the adjudication arm, whole model fp32 with CPU offload; cerno: FP8 weights
#             dequantized); ref-bf16-r2 = a second process of the reference (its own restart noise)
#   reax      engine arm c1 (one decision per step), twice in one process (-r2 = golden repeat) + a fresh process (restart)
#   long      engine peak memory / time at long prompts up to the setup's input cap (bench.natives_parity longprobe)
#   report    compare + gates (bench/natives_gates.py) of every arm vs ref-bf16 (self-noise ref-fp32 / ref-bf16-r2) -> summary.txt
# Environment: WORK (/workspace/natives-$SETUP)  REAX_BENCH_DATA (required)  REPO (this repo)  PYTHON (python3)
# Writes only under $WORK. Rents and releases nothing: the lead releases the pod by exact id (gpu-broker release) afterwards.
set -euo pipefail

SETUP=${SETUP:?set SETUP=jeffan27|cerno|d3u|wemm}
case "$SETUP" in jeffan27) RID=jeffan-27b-1211 ;; cerno) RID=cerno-27b-v1.1 ;; d3u) RID=d3-ultra ;; wemm) RID=wemm-jev-27b ;; *) echo "bad SETUP"; exit 2 ;; esac
REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
WORK=${WORK:-/workspace/natives-$SETUP}
M=$WORK/weights/$RID; OUT=$WORK/out; LOGS=$WORK/logs; VENV=$WORK/venv; VVENV=$WORK/venv-vllm
PY=$VENV/bin/python; VPY=$VVENV/bin/python
mkdir -p "$WORK" "$OUT" "$LOGS"
cd "$REPO"
log() { echo "[$(date -u +%T)] $*" | tee -a "$LOGS/steps.log"; }
spec() { python3 -m engine.registry "$RID" | python3 -c "import json,sys; print(json.load(sys.stdin)[sys.argv[1]])" "$1"; }
REV=$(spec revision); REPOID=$(spec hf_repo)
DATA=${REAX_BENCH_DATA:-}
need_data() { [ -n "$DATA" ] && [ -f "$DATA/p300-input.jsonl" ] || { echo "set REAX_BENCH_DATA (p300-input.jsonl, p300-gold.jsonl)"; exit 2; }; }
need_weights() { [ -f "$M/.verified-$REV" ] || { echo "run the download step first"; exit 2; }; }
have() { [ -s "$1" ]; }

step_setup() {
  if [ ! -x "$PY" ]; then
    log "setup: engine venv"
    ${PYTHON:-python3} -m venv "$VENV"
    "$PY" -m pip install -q "pip==26.2.1"
    PIP_CONFIG_FILE=/dev/null "$PY" -m pip install -q torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130
    "$PY" -m pip install -q "transformers==5.17.0" "accelerate==1.15.0" "safetensors==0.8.0" "flash-linear-attention==0.5.2" "kernels==0.16.1" \
        "huggingface-hub==1.31.0" "einops==0.8.2" hf_xet pillow numpy aiohttp pytest
    "$PY" -m pip freeze > "$OUT/pip-freeze.txt"
  fi
  if [ "$SETUP" = cerno ] && [ ! -x "$VPY" ]; then
    log "setup: vllm 0.31.0 venv (author pin)"
    ${PYTHON:-python3} -m venv "$VVENV"
    "$VPY" -m pip install -q "vllm==0.31.0" "transformers==5.17.0" "huggingface-hub==1.31.0" hf_xet
    "$VPY" -m pip freeze > "$OUT/pip-freeze-vllm.txt"
  fi
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$OUT/gpu.txt"
  free -g | tee "$OUT/ram.txt"
}

step_download() {
  [ -f "$M/.verified-$REV" ] && { log "download: verified"; return; }
  df -BG --output=avail "$WORK" | tail -1 | awk -v w="$WORK" '{ if ($1+0 < 140) { print "need >= 140 GB free in " w " (weights + fp32 offload), have " $1; exit 1 } }'
  log "download: $REPOID @ $REV"
  "$PY" -c "import sys; from huggingface_hub import snapshot_download as s; s(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])" "$REPOID" "$REV" "$M"
  "$PY" -m bench.verify_snapshot "$REPOID" "$REV" "$M" --manifest "$OUT/MANIFEST.sha256" | tee "$OUT/verify.json"   # exit 1 on any mismatch
  touch "$M/.verified-$REV"
}

step_tests() {
  need_weights
  T=$WORK/tok; mkdir -p "$T/qwen38-jeffan" "$T/d3-ultra"
  case "$SETUP" in
    jeffan27|cerno) cp "$M"/tokenizer.json "$M"/tokenizer_config.json "$T/qwen38-jeffan/"; cp "$M"/chat_template.jinja "$T/qwen38-jeffan/" ;;
    d3u|wemm) cp "$M"/tokenizer.json "$M"/tokenizer_config.json "$M"/chat_template.jinja "$M"/vocab.json "$M"/merges.txt "$T/d3-ultra/" ;;
  esac
  NATIVES_TOKENIZER_DIR=$T "$PY" -m pytest -q tests 2>&1 | tee "$OUT/cpu-tests-on-pod.txt" | tail -3
}

ref_arm() {  # tag dtype arm
  local tag=$1 dtype=$2 arm=$3 py=$PY
  have "$OUT/$tag.meta.json" && { log "ref $tag: done"; return; }
  [ "$arm" = vllm ] && py=$VPY
  log "ref $tag ($dtype, $arm)"
  "$py" -m bench.natives_parity ref --setup "$SETUP" --model "$M" --sets p300 --out-dir "$OUT" --tag "$tag" --dtype "$dtype" --arm "$arm" --data-dir "$DATA" 2>&1 | tee "$LOGS/$tag.log"
}
step_ref() {
  need_weights; need_data
  export HF_HUB_OFFLINE=1
  if [ "$SETUP" = cerno ]; then
    ref_arm ref-bf16 bfloat16 vllm; ref_arm ref-bf16-r2 bfloat16 vllm
  else
    ref_arm ref-bf16 bfloat16 hf; ref_arm ref-bf16-r2 bfloat16 hf
  fi
  ref_arm ref-fp32 float32 hf
}

reax_arm() {  # tag [extra args]
  local tag=$1; shift
  have "$OUT/$tag.meta.json" && { log "reax $tag: done"; return; }
  log "reax $tag"
  ( while :; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 2; done > "$OUT/$tag.mem.csv" 2>/dev/null ) & local S=$!
  "$PY" -m bench.natives_parity reax --setup "$SETUP" --model "$M" --sets p300 --out-dir "$OUT" --tag "$tag" --data-dir "$DATA" "$@" 2>&1 | tee "$LOGS/$tag.log" || { kill $S 2>/dev/null; return 1; }
  kill $S 2>/dev/null || true; wait $S 2>/dev/null || true
  sort -n "$OUT/$tag.mem.csv" | tail -1 > "$OUT/$tag.peak-mem-mib.txt"
}
step_reax() {
  need_weights; need_data
  export HF_HUB_OFFLINE=1
  reax_arm reax-a --warm-steps 200 --repeat 2       # c1 twice in one process (golden repeat)
  reax_arm reax-b --warm-steps 200                  # fresh process (restart)
}

step_long() {  # peak memory at long prompts up to the setup's input cap (engine arm, c1); OOM is recorded, not fatal
  need_weights
  have "$OUT/long.json" && { log "long: done"; return; }
  case "$SETUP" in jeffan27) L=8192,32768,65536 ;; cerno) L=8192,20000 ;; d3u) L=8192,32768,65536,131072 ;; wemm) L=8192,32768,65536,131072 ;; esac
  log "long: $L"
  HF_HUB_OFFLINE=1 "$PY" -m bench.natives_parity longprobe --setup "$SETUP" --model "$M" --out-dir "$OUT" --tag long --lengths "$L" 2>&1 | tee "$LOGS/long.log" || true
}

step_report() {
  need_data
  G=bench/natives_gates.py
  { echo "== $(date -u +%FT%TZ) setup $SETUP ($RID @ $REV) repo $(git rev-parse HEAD)"; cat "$OUT/gpu.txt" 2>/dev/null || true
    for self in ref-fp32 ref-bf16-r2; do
      echo "-- gates vs ref-bf16, self-noise = $self"
      python3 "$G" --repo "$REPO" --data "$DATA" --set p300 --ref "$OUT/ref-bf16-p300.jsonl" --ref2 "$OUT/$self-p300.jsonl" \
        --cand "c1=$OUT/reax-a-c1-p300.jsonl" --cand "c1-r2=$OUT/reax-a-c1-p300-r2.jsonl" --cand "restart=$OUT/reax-b-c1-p300.jsonl" \
        --json "$OUT/gates-vs-ref-bf16-self-$self.json" || true
    done
    echo "-- gates vs ref-fp32 (fp32 adjudicates), self-noise = ref-bf16"
    python3 "$G" --repo "$REPO" --data "$DATA" --set p300 --ref "$OUT/ref-fp32-p300.jsonl" --ref2 "$OUT/ref-bf16-p300.jsonl" \
      --cand "c1=$OUT/reax-a-c1-p300.jsonl" --json "$OUT/gates-vs-ref-fp32.json" || true
    for p in "$OUT"/*.peak-mem-mib.txt; do [ -f "$p" ] && echo "$(basename "$p"): $(cat "$p") MiB"; done
    python3 -m bench.natives_parity compare "$OUT/reax-a-c1-p300.jsonl" "$OUT/reax-a-c1-p300-r2.jsonl" | grep -E '"bit_identical"|"n"' || true
  } > "$OUT/summary.txt" 2>&1; cat "$OUT/summary.txt"
}

STEPS=("$@"); [ "${STEPS[0]:-}" = all ] && STEPS=(setup download tests ref reax long report)
[ ${#STEPS[@]} -gt 0 ] || { sed -n 2,19p "$0"; exit 2; }
for s in "${STEPS[@]}"; do
  case "$s" in setup|download|tests|ref|reax|long|report) "step_$s" ;; *) echo "unknown step $s"; exit 2 ;; esac
done
log "done: ${STEPS[*]}"
