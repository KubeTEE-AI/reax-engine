#!/usr/bin/env bash
# GPU parity run of the gemma4-code-v1 template (docs/models/gemma-4-31b-it.md) on ONE 96 GB card. Runs INSIDE an environment that
# has python3, torch, transformers, accelerate, vllm 0.30.0, huggingface_hub (the pinned vLLM image, or a venv with those pins);
# it rents, stops and deletes nothing on the provider side. One phase per call, or `all`:
#
#   WORK=/workspace/gemma4-parity DATA_P300=/data/p300 DATA_PUB231=/data/pub231 [DATA_DI=/data/di] [BASE_ROOT=/work/repo-base] \
#     bash bench/gemma4_parity.sh <env|fetch stock|fetch jeffan|render-check|hf-ref|arm bf16|arm fp8-kv|golden|jeffan-golden|summary|all>
#
#   DATA_P300    dir with p300-input.jsonl (+ p300-gold.jsonl)             public open split of JevBench v1.6   -> class C0
#   DATA_PUB231  dir with jevbench_public231.jsonl                          public text items                    -> class C0
#   DATA_DI      dir with di5k-rows.jsonl + di5k-ids.json (optional; set RUN_DI=1 to use it): provenance NOT established -> class C1
#   BASE_ROOT    pre-change checkout/extract of main @ 3ef684ed (git archive); needed by `jeffan-golden` only
# Knobs: PY (python3)  DRY_RUN=1 (print the commands, run nothing)  GOLDEN_N_GOLD (200: public231 rows added to the 300 P300 rows)
#        SKIP_DIGEST=1 (do not compare item digests with the CPU run)  RESTART=1 (golden: third pass after a server restart)
# Servers: vLLM on :8000 (flags of the preset), REAX server on :8741, token S1M_INTERNAL_TOKEN=parity, loopback only.
set -euo pipefail

PHASE=${1:?usage: bench/gemma4_parity.sh <phase> [arg]}; ARG=${2:-}
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
WORK=${WORK:-/workspace/gemma4-parity}; OUT=$WORK/out; REF=$WORK/ref; PY=${PY:-python3}
RUN_DI=${RUN_DI:-0}; DRY=${DRY_RUN:-0}
STOCK_DIR=$WORK/weights/gemma-4-31b-it; JEFFAN_DIR=$WORK/weights/jeffan-31b-1710
VPORT=8000; SPORT=8741; URL=http://127.0.0.1:$SPORT
export S1M_INTERNAL_TOKEN=parity HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
cd "$ROOT"; export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
# item digests of the CPU render-check (tokenizer files cc8d3a0c... / ae53464b...; docs/models/gemma-4-31b-it.md): the pod must see the same items
EXPECT_P300=0ecb5121f13c79a6fd931e9619ad18bd5515ac612e0a414fa2ce6db63abafe01
EXPECT_PUB231=d7ef6f3a12da7191b97d42efede427df835ccf517f21602314d9524af29638da
EXPECT_DI=188caabfd29e9d00e6629e4db9fda73df57bec2cde36af1594e3e8a154efb696

log() { echo "[$(date -u +%T)] $*"; }
run() { if [ "$DRY" = 1 ]; then echo "+ $*"; else "$@"; fi; }
need() { [ -n "${!1:-}" ] || { echo "set $1 (see the header of $0)"; exit 2; }; }
mkdir -p "$OUT" "$REF"

sets() {  # -> "name=dir" words of the sets in use
  echo "p300=${DATA_P300:-/nonexistent}" "public231=${DATA_PUB231:-/nonexistent}"
  [ "$RUN_DI" = 1 ] && echo "di=${DATA_DI:-/nonexistent}"
  return 0
}

# ------------------------------------------------------------------------------------------------ servers
VLLM_PID=""; SRV_PID=""; MEM_PID=""
stop_servers() {
  [ -n "$MEM_PID" ] && kill "$MEM_PID" 2>/dev/null || true
  [ -n "$SRV_PID" ] && kill "$SRV_PID" 2>/dev/null || true
  [ -n "$VLLM_PID" ] && kill "$VLLM_PID" 2>/dev/null || true
  [ -n "$SRV_PID$VLLM_PID" ] && wait 2>/dev/null || true
  VLLM_PID=""; SRV_PID=""; MEM_PID=""
}
trap stop_servers EXIT

wait_http() {  # url seconds pid
  [ "$DRY" = 1 ] && return 0
  for _ in $(seq 1 $(($2 / 3))); do
    curl -sf -m 3 "$1/health" >/dev/null && return 0
    kill -0 "$3" 2>/dev/null || { echo "process $3 died while waiting for $1"; return 3; }
    sleep 3
  done
  echo "$1 not healthy after $2 s"; return 4
}

start_vllm() {  # family preset dir tag
  local fam=$1 preset=$2 dir=$3 tag=$4
  log "vLLM: $fam $preset $dir"
  if [ "$DRY" = 1 ]; then echo "+ (cd $ROOT && PYTHONPATH=$ROOT $PY -m engine.backends.vllm_readout $fam $preset $dir --port $VPORT --exec)"; return 0; fi
  ( cd "$ROOT" && exec env PYTHONPATH="$ROOT" "$PY" -m engine.backends.vllm_readout "$fam" "$preset" "$dir" --port $VPORT --exec ) > "$OUT/vllm-$tag.log" 2>&1 &
  VLLM_PID=$!
  wait_http "http://127.0.0.1:$VPORT" 2400 "$VLLM_PID"
  ( while :; do nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits; sleep 2; done ) > "$OUT/mem-$tag.csv" 2>/dev/null &
  MEM_PID=$!
}

start_reax() {  # root model dir tag [extra --opt ...]
  local root=$1 model=$2 dir=$3 tag=$4; shift 4
  log "REAX server ($root): --model $model $*"
  if [ "$DRY" = 1 ]; then echo "+ (cd $root && PYTHONPATH=$root REAX_VLLM_BASE_URL=http://127.0.0.1:$VPORT $PY -m engine.serve --model $model --model-dir $dir --host 127.0.0.1 --port $SPORT $*)"; return 0; fi
  ( cd "$root" && exec env PYTHONPATH="$root" REAX_VLLM_BASE_URL="http://127.0.0.1:$VPORT" "$PY" -m engine.serve --model "$model" --model-dir "$dir" \
      --host 127.0.0.1 --port $SPORT "$@" ) > "$OUT/reax-$tag.log" 2>&1 &
  SRV_PID=$!
  wait_http "$URL" 1800 "$SRV_PID"
}

stop_reax() { [ -n "$SRV_PID" ] && kill "$SRV_PID" 2>/dev/null && wait "$SRV_PID" 2>/dev/null || true; SRV_PID=""; }

peak_mem() {  # tag -> MiB (whole GPU, sampled every 2 s)
  [ -f "$OUT/mem-$1.csv" ] && sort -n "$OUT/mem-$1.csv" | tail -1 > "$OUT/peak-mem-$1.txt" || true
}

# ------------------------------------------------------------------------------------------------ phases
phase_env() {
  log "environment"
  if [ "$DRY" = 1 ]; then echo "+ record versions to $OUT/env.json"; return 0; fi
  nvidia-smi -L | grep -q . || { echo "no GPU visible"; exit 2; }
  local free; free=$(df -BG --output=avail "$WORK" | tail -1 | tr -dc 0-9)
  [ "$free" -ge 200 ] || { echo "need >= 200 GB free in $WORK (two 62.5 GB checkpoints + caches), have ${free} GB"; exit 2; }
  "$PY" - "$ROOT" "$OUT/env.json" <<'EOF'
import importlib.metadata as m, json, platform, subprocess, sys
def v(p):
    try: return m.version(p)
    except m.PackageNotFoundError: return None
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
rev = subprocess.run(["git", "-C", sys.argv[1], "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
if not rev:   # a `git archive` extract has no .git: put the commit into <repo>/.rev
    try: rev = open(sys.argv[1] + "/.rev").read().strip()
    except OSError: rev = "unknown"
env = {"gpu": gpu, "python": platform.python_version(), "repo_rev": rev,
       **{p: v(p) for p in ("torch", "transformers", "vllm", "accelerate", "huggingface_hub", "tokenizers")}}
json.dump(env, open(sys.argv[2], "w"), indent=1); print(json.dumps(env))
EOF
}

phase_fetch() {  # stock | jeffan
  local repo rev man dir
  case "$ARG" in
    stock)  repo=google/gemma-4-31B-it;        rev=842da3794eaa0b77d5f08bae87a17459d91ff475; man=$ROOT/manifests/gemma-4-31b-it-842da379.sha256;  dir=$STOCK_DIR ;;
    jeffan) repo=tattrongvu/Jeffan-31b-1710;   rev=cebfa86c2bed2b5c83b12e44de4374b20c87fd79; man=$ROOT/manifests/jeffan-31b-1710-cebfa86c.sha256; dir=$JEFFAN_DIR ;;
    *) echo "fetch stock|jeffan"; exit 2 ;;
  esac
  [ -f "$dir/.complete-$rev" ] && { log "$repo already verified"; return 0; }
  log "download $repo @ $rev -> $dir (only the files of the manifest)"
  run mkdir -p "$dir"
  run "$PY" -c "
import sys
from huggingface_hub import snapshot_download
names = [l.split(None, 1)[1].strip() for l in open(sys.argv[3]) if l.strip()]
snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[4], allow_patterns=names)" "$repo" "$rev" "$man" "$dir"
  log "verify sha256 of every file (sha256sum --check --strict) and that nothing else is in the directory"
  if [ "$DRY" = 1 ]; then echo "+ (cd $dir && sha256sum --check --strict --quiet $man)"; return 0; fi
  ( cd "$dir" && sha256sum --check --strict --quiet "$man" )
  extra=$(cd "$dir" && find . -type f -not -path './.cache/*' -not -name '.complete-*' | sed 's|^\./||' | sort | comm -13 <(awk '{print $2}' "$man" | sort) -)
  [ -z "$extra" ] || { echo "unlisted files in $dir: $extra"; exit 3; }
  touch "$dir/.complete-$rev"
}

phase_render_check() {
  local args=() s
  for s in $(sets); do args+=(--set "$s"); done
  log "render check (CPU): reference renderer vs engine renderer vs jeffan family"
  run "$PY" -m bench.gemma4_reference render-check --tokenizer "$STOCK_DIR" "${args[@]}" --limit 1000 --out "$OUT/render-check.json"
  [ "$DRY" = 1 ] || [ "${SKIP_DIGEST:-0}" = 1 ] || "$PY" - "$OUT/render-check.json" "$EXPECT_P300" "$EXPECT_PUB231" "$EXPECT_DI" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1]))["sets"]
for name, want in (("p300", sys.argv[2]), ("public231", sys.argv[3]), ("di", sys.argv[4])):
    if name in r and r[name]["ids_digest_sha256"] != want:
        sys.exit(f"item digest of {name} differs from the CPU run: the pod sees other items than the plan was sized on")
print("item digests equal the CPU run")
EOF
}

phase_hf_ref() {
  local s name dir lim
  for s in $(sets); do
    name=${s%%=*}; dir=${s#*=}; lim=0; if [ "$name" = di ]; then lim=1000; fi
    log "HF transformers reference (bf16, batch 1): $name"
    run "$PY" -m bench.gemma4_reference hf-run --model-dir "$STOCK_DIR" --set "$name" --data-dir "$dir" --limit "$lim" --dtype bfloat16 --out "$REF/ref-$name.jsonl"
  done
}

phase_arm() {  # bf16 | fp8-kv  (matched batching: engine concurrency 1 vs HF batch 1; then the engine against itself at c8)
  local preset=$ARG tag="arm-$ARG" s name dir lim
  [ -n "$preset" ] || { echo "arm <preset>"; exit 2; }
  mkdir -p "$OUT/$tag"
  start_vllm gemma4 "$preset" "$STOCK_DIR" "$tag"
  start_reax "$ROOT" gemma4-code-v1 "$STOCK_DIR" "$tag" --opt "preset=$preset"
  for s in $(sets); do
    name=${s%%=*}; dir=${s#*=}; lim=0; if [ "$name" = di ]; then lim=1000; fi
    log "$tag: $name  HF reference vs engine, concurrency 1"
    run "$PY" -m bench.agreement --ref "$REF/ref-$name.jsonl" --cand "$URL" --contract s1 --set "$name" --data-dir "$dir" --limit $lim \
      --workers 1 --cand-cache "$OUT/$tag/cand-$name-c1.jsonl" --out "$OUT/$tag/agreement-$name-hf-vs-engine-c1.json"
    log "$tag: $name  engine concurrency 8 vs engine concurrency 1 (batching effect)"
    run "$PY" -m bench.agreement --ref "$OUT/$tag/cand-$name-c1.jsonl" --cand "$URL" --contract s1 --set "$name" --data-dir "$dir" --limit $lim \
      --workers 8 --cand-cache "$OUT/$tag/cand-$name-c8.jsonl" --out "$OUT/$tag/agreement-$name-engine-c8-vs-c1.json"
  done
  log "$tag: closed-loop load (P300)"
  run "$PY" -m bench.loadgen --url "$URL" --contract s1 --set p300 --data-dir "${DATA_P300:-/nonexistent}" --concurrency 1,8,32 --seconds 60 --out "$OUT/$tag/load-p300.json"
  peak_mem "$tag"
  stop_reax; stop_servers
}

golden_items() {  # P300 (300 rows) + the first GOLDEN_N_GOLD rows of the public text items = the 500 golden items (all public)
  local f=$OUT/golden500.jsonl
  [ "$DRY" = 1 ] && { echo "+ build $f"; return 0; }
  { cat "$DATA_P300/p300-input.jsonl"; head -n "${GOLDEN_N_GOLD:-200}" "$DATA_PUB231/jevbench_public231.jsonl"; } > "$f"
  wc -l < "$f" | xargs -I{} echo "golden items: {}"
}

phase_golden() {  # deterministic recipe: run1 == run2 (and after a restart when RESTART=1)
  golden_items
  start_vllm gemma4 fp8-kv-colo-bi "$STOCK_DIR" golden
  start_reax "$ROOT" gemma4-code-v1 "$STOCK_DIR" golden --opt preset=fp8-kv-colo-bi
  run "$PY" tools/decide_dump.py dump --url "$URL" --items "$OUT/golden500.jsonl" --conc 16 --contract s1 --out "$OUT/golden-run1.json"
  run "$PY" tools/decide_dump.py dump --url "$URL" --items "$OUT/golden500.jsonl" --conc 16 --contract s1 --out "$OUT/golden-run2.json"
  run "$PY" tools/decide_dump.py compare "$OUT/golden-run1.json" "$OUT/golden-run2.json" | tee "$OUT/golden-run1-vs-run2.txt" || echo "GOLDEN run1 != run2"
  if [ "${RESTART:-0}" = 1 ]; then
    stop_reax; stop_servers
    start_vllm gemma4 fp8-kv-colo-bi "$STOCK_DIR" golden-restart
    start_reax "$ROOT" gemma4-code-v1 "$STOCK_DIR" golden-restart --opt preset=fp8-kv-colo-bi
    run "$PY" tools/decide_dump.py dump --url "$URL" --items "$OUT/golden500.jsonl" --conc 16 --contract s1 --out "$OUT/golden-run3-restart.json"
    run "$PY" tools/decide_dump.py compare "$OUT/golden-run1.json" "$OUT/golden-run3-restart.json" | tee "$OUT/golden-run1-vs-run3.txt" || echo "GOLDEN run1 != run3 (restart)"
  fi
  peak_mem golden; stop_reax; stop_servers
}

phase_jeffan_golden() {  # same vLLM process, two code trees: BASE_ROOT (pre-change) vs ROOT (this change); outputs must be byte-identical
  need BASE_ROOT
  [ "$DRY" = 1 ] || [ -f "$BASE_ROOT/engine/registry.py" ] || { echo "BASE_ROOT $BASE_ROOT has no engine/registry.py"; exit 2; }
  golden_items
  local o=(--opt preset=fp8-kv-colo-bi --opt max_input_tokens=8192 --opt max_options=255)   # registry production_opts of jeffan-31b-1710
  start_vllm jeffan fp8-kv-colo-bi "$JEFFAN_DIR" jeffan
  start_reax "$BASE_ROOT" jeffan-31b-1710 "$JEFFAN_DIR" jeffan-base "${o[@]}"
  run "$PY" "$ROOT/tools/decide_dump.py" dump --url "$URL" --items "$OUT/golden500.jsonl" --conc 16 --contract s1 --out "$OUT/jeffan-base1.json"
  run "$PY" "$ROOT/tools/decide_dump.py" dump --url "$URL" --items "$OUT/golden500.jsonl" --conc 16 --contract s1 --out "$OUT/jeffan-base2.json"
  stop_reax
  start_reax "$ROOT" jeffan-31b-1710 "$JEFFAN_DIR" jeffan-branch "${o[@]}"
  run "$PY" "$ROOT/tools/decide_dump.py" dump --url "$URL" --items "$OUT/golden500.jsonl" --conc 16 --contract s1 --out "$OUT/jeffan-branch1.json"
  run "$PY" "$ROOT/tools/decide_dump.py" compare "$OUT/jeffan-base1.json" "$OUT/jeffan-base2.json"   | tee "$OUT/jeffan-base1-vs-base2.txt"   || echo "NOISE FLOOR: base run1 != base run2"
  run "$PY" "$ROOT/tools/decide_dump.py" compare "$OUT/jeffan-base1.json" "$OUT/jeffan-branch1.json" | tee "$OUT/jeffan-base-vs-branch.txt"  || echo "JEFFAN GOLDEN CHANGED"
  stop_reax; stop_servers
}

phase_summary() { run "$PY" -m bench.gemma4_parity_summary --out-dir "$OUT"; }

case "$PHASE" in
  env) phase_env ;;
  fetch) phase_fetch ;;
  render-check) phase_render_check ;;
  hf-ref) phase_hf_ref ;;
  arm) phase_arm ;;
  golden) phase_golden ;;
  jeffan-golden) phase_jeffan_golden ;;
  summary) phase_summary ;;
  all)
    need DATA_P300; need DATA_PUB231
    phase_env
    ARG=stock phase_fetch; phase_render_check; phase_hf_ref
    ARG=bf16 phase_arm; ARG=fp8-kv phase_arm
    phase_golden
    if [ -n "${BASE_ROOT:-}" ]; then ARG=jeffan phase_fetch; phase_jeffan_golden; else echo "BASE_ROOT not set: jeffan-golden skipped"; fi
    phase_summary ;;
  *) echo "unknown phase $PHASE"; exit 2 ;;
esac
log "phase $PHASE done"
