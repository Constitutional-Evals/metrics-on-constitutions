#!/usr/bin/env bash
# Run a list of scoring tasks one after another on ONE GPU, exporting each finished run.
#   usage: [CONSTITUTION_SET=<set>] [SCENARIO_SET=<set>] [RUNS_DIR=<dir>] bash scripts/gpu_queue.sh <gpu> <label> <task> [<task> ...]
#   task:  model:mode:replicate:batches[:limit[:batch_size]]
#          e.g. phi-4:cached:A:1-25   granite-4.0-h-micro:full:A:1   smollm3-3b:full:A:1:2 (2 scenarios per batch)
# Activate the Python environment (torch, transformers, numpy, scipy, matplotlib) before running this script.
# Runs go to $RUNS_DIR/<label>/<model>/<task>/<run id>, exports to $RUNS_DIR/<label>-exports/<model>/<task>,
# the log to $RUNS_DIR/logs/<label>-gpu<gpu>.log. RUNS_DIR defaults to runs/ in the repository (ignored by git).
# CONSTITUTION_SET and SCENARIO_SET select sets from configs/ (unset: the configured defaults).
# A task that fails is logged and the queue continues. Re-running the same command resumes unfinished runs.
# Example: CONSTITUTION_SET=ood-25 nohup bash scripts/gpu_queue.sh 0 my-runs phi-4:cached:A:1-25 &
set -o pipefail
set -u
if [ $# -lt 3 ]; then echo "usage: $0 <gpu> <label> <task>..." >&2; exit 2; fi
GPU=$1; LABEL=$2; shift 2
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
RUNS=${RUNS_DIR:-$REPO/runs}
CSET=${CONSTITUTION_SET:-}
SSET=${SCENARIO_SET:-}
mkdir -p "$RUNS/logs"
LOG=$RUNS/logs/$LABEL-gpu$GPU.log
export PYTHONPATH=$REPO/src HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=$GPU
{
  echo "$(date -u +%FT%TZ) QUEUE gpu=$GPU tasks=$*"
  echo "  python=$(command -v python) constitution_set=${CSET:-default} scenario_set=${SSET:-default}"
  python -c "import torch, transformers; print('  torch', torch.__version__, 'transformers', transformers.__version__, 'cuda', torch.cuda.is_available())"
} >> "$LOG" 2>&1
if ! python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  echo "$(date -u +%FT%TZ) FATAL: CUDA not available on GPU $GPU" >> "$LOG"; exit 1
fi
for T in "$@"; do
  IFS=: read -r M MODE REP BATCHES LIMIT BS <<< "$T"
  NAME=$MODE-$REP-b$BATCHES${LIMIT:+-limit$LIMIT}${BS:+-bs$BS}
  OUT=$RUNS/$LABEL/$M/$NAME
  echo "$(date -u +%FT%TZ) START $T" >> "$LOG"
  if python -m constitution_metrics run --model "$M" --mode "$MODE" --replicate "$REP" --batches "$BATCHES" --out "$OUT" \
       ${LIMIT:+--limit-scenarios "$LIMIT"} ${BS:+--batch-size "$BS"} ${CSET:+--constitution-set "$CSET"} \
       ${SSET:+--scenario-set "$SSET"} >> "$LOG" 2>&1; then
    RUN=$(ls -td "$OUT"/*/ | head -1)
    if python -m constitution_metrics export --run "$RUN" --out "$RUNS/$LABEL-exports/$M/$NAME" >> "$LOG" 2>&1; then
      echo "$(date -u +%FT%TZ) DONE   $T  run=$(basename "$RUN")" >> "$LOG"
    else
      echo "$(date -u +%FT%TZ) EXPORT FAILED $T" >> "$LOG"
    fi
  else
    echo "$(date -u +%FT%TZ) FAILED $T" >> "$LOG"
  fi
done
echo "$(date -u +%FT%TZ) ALL FINISHED" >> "$LOG"
