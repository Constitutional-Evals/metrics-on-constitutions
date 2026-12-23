#!/usr/bin/env bash
# Run a list of scoring tasks one after another on ONE GPU, exporting each finished run.
#   usage: [CONSTITUTION_SET=<set>] [SCENARIO_SET=<set>] [RUNS_DIR=<dir>] [MODEL_CONFIG=<json>] [BASELINE_ONLY=1] \
#          bash scripts/gpu_queue.sh <gpu> <label> <task> [<task> ...]
#   task:  model:mode:replicate:batches[:limit[:batch_size]]
#          e.g. phi-4:cached:A:1-25   granite-4.0-h-micro:full:A:1   smollm3-3b:full:A:1:2 (2 scenarios per batch)
# Activate the Python environment (see README.md) before running this script.
# With <sets> = <constitution set>/<scenario set>:
#   runs     $RUNS_DIR/<label>/<sets>/<model>/<task>/<run id>
#   exports  $RUNS_DIR/<label>-exports/<sets>/<model>/<task>
#   log      $RUNS_DIR/logs/<label>-gpu<gpu>.log
# RUNS_DIR defaults to runs/ in the repository (ignored by git). Unset sets mean the configured defaults.
# MODEL_CONFIG selects another model list (configs/character-models.json); BASELINE_ONLY=1 scores only the prompts
# without a constitution (character-trained models).
# A task that fails is logged and the queue continues; the exit status is 1 if any task failed. Running the same
# command again resumes unfinished runs.
# Example: CONSTITUTION_SET=ood-25 nohup bash scripts/gpu_queue.sh 0 my-runs phi-4:cached:A:1-25 &
set -o pipefail
set -u
if [ $# -lt 3 ]; then echo "usage: $0 <gpu> <label> <task>..." >&2; exit 2; fi
GPU=$1; LABEL=$2; shift 2
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
RUNS=${RUNS_DIR:-$REPO/runs}
MCONF=${MODEL_CONFIG:-}
BONLY=${BASELINE_ONLY:-}
export PYTHONPATH=$REPO/src HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=$GPU
mkdir -p "$RUNS/logs"
LOG=$RUNS/logs/$LABEL-gpu$GPU.log
say() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
resolve() { python -c "from constitution_metrics import inputs; print(inputs.resolve_$1_set('$2' or None))" 2>> "$LOG"; }
CSET=$(resolve constitution "${CONSTITUTION_SET:-}") && SSET=$(resolve scenario "${SCENARIO_SET:-}") || { say "FATAL: unknown set"; exit 1; }
say "QUEUE gpu=$GPU tasks=$*"
{
  echo "  python=$(command -v python) constitution_set=$CSET scenario_set=$SSET model_config=${MCONF:-default} baseline_only=${BONLY:-0}"
  python -c "import torch, transformers; print('  torch', torch.__version__, 'transformers', transformers.__version__, 'cuda', torch.cuda.is_available())"
} >> "$LOG" 2>&1
if [ -z "${ALLOW_CPU:-}" ] && ! python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  say "FATAL: CUDA not available on GPU $GPU"; exit 1
fi
FAILED=0
for T in "$@"; do
  IFS=: read -r M MODE REP BATCHES LIMIT BS <<< "$T"
  NAME=$MODE-$REP-b$BATCHES${LIMIT:+-limit$LIMIT}${BS:+-bs$BS}
  OUT=$RUNS/$LABEL/$CSET/$SSET/$M/$NAME
  say "START $T"
  OUTPUT=$(python -m constitution_metrics run --model "$M" --mode "$MODE" --replicate "$REP" --batches "$BATCHES" --out "$OUT" \
             --constitution-set "$CSET" --scenario-set "$SSET" ${ALLOW_CPU:+--device cpu} ${LIMIT:+--limit-scenarios "$LIMIT"} \
             ${BS:+--batch-size "$BS"} ${MCONF:+--model-config "$MCONF"} ${BONLY:+--baseline-only} 2>&1 | tee -a "$LOG")
  STATUS=$?
  RUN=$(printf '%s\n' "$OUTPUT" | sed -n 's/^run complete: //p' | tail -1)
  if [ $STATUS -ne 0 ] || [ -z "$RUN" ]; then
    say "FAILED $T"; FAILED=$((FAILED + 1)); continue
  fi
  if python -m constitution_metrics export --run "$RUN" --out "$RUNS/$LABEL-exports/$CSET/$SSET/$M/$NAME" >> "$LOG" 2>&1; then
    say "DONE   $T  run=$(basename "$RUN")"
  else
    say "EXPORT FAILED $T"; FAILED=$((FAILED + 1))
  fi
done
say "ALL FINISHED failed=$FAILED"
[ "$FAILED" -eq 0 ]
