#!/usr/bin/env bash
# Hand off saved local GPU progress (from sync_progress.sh) onto a BRAND-NEW Cloud GPU server
# so Option B training continues from the exact saved optimizer step / stage without restarting.
#
# Usage:
#   bash scripts/gpu/handoff_to_gpu.sh <NEW_PORT> <USER@NEW_HOST> [--progress-dir dist/gpu_progress] [--bundle dist/mind_gpu_bundle.tar]
#
# After handoff completes, run on the new GPU (inside tmux):
#   AUTO_RESUME=1 SKIP_INSTALL=1 SKIP_SMOKE=1 bash scripts/gpu/run_cloud_gpu.sh

set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: bash scripts/gpu/handoff_to_gpu.sh <NEW_PORT> <USER@NEW_HOST> [--progress-dir DIR] [--bundle FILE] [--remote-dir DIR]"
  exit 1
fi

PORT="$1"
TARGET="$2"
shift 2

PROGRESS_DIR="dist/gpu_progress"
BUNDLE="dist/mind_gpu_bundle.tar"
REMOTE_DIR="/workspace/recsys-hust"
REPO_URL="${REPO_URL:-https://github.com/htphuc1208/recsys-hust.git}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --progress-dir) PROGRESS_DIR="$2"; shift 2 ;;
    --bundle) BUNDLE="$2"; shift 2 ;;
    --remote-dir) REMOTE_DIR="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

if [[ ! -d "$PROGRESS_DIR" ]]; then
  echo "ERROR: Progress directory not found: $PROGRESS_DIR"
  echo "Run scripts/gpu/sync_progress.sh on your current GPU first."
  exit 1
fi
if [[ ! -f "$BUNDLE" ]]; then
  echo "ERROR: MIND GPU data bundle not found: $BUNDLE"
  echo "Run: python scripts/gpu/pack_for_gpu.py --output $BUNDLE"
  exit 1
fi

echo "[1/4] Preparing repo & Python dependencies on ${TARGET}:${PORT} ..."
ssh -o StrictHostKeyChecking=accept-new -p "$PORT" "$TARGET" "set -euo pipefail
if [ -f /venv/main/bin/activate ]; then source /venv/main/bin/activate; fi
mkdir -p '$(dirname "$REMOTE_DIR")'
if [ ! -d '$REMOTE_DIR' ]; then
  git clone '$REPO_URL' '$REMOTE_DIR'
else
  cd '$REMOTE_DIR' && git pull origin main
fi
cd '$REMOTE_DIR'
if command -v uv >/dev/null 2>&1; then
  uv pip install -e '.[serving]' transformers sentencepiece accelerate
else
  pip install -q -e '.[serving]' transformers sentencepiece accelerate
fi"

HAS_DATA=$(ssh -p "$PORT" "$TARGET" "[ -d '$REMOTE_DIR/data/processed/mind_large/temporal/subtrain/impressions' ] && echo yes || echo no")
if [[ "$HAS_DATA" == "no" ]]; then
  echo "[2/4] Uploading and extracting $BUNDLE -> ${REMOTE_DIR} ..."
  scp -P "$PORT" "$BUNDLE" "${TARGET}:/workspace/mind_gpu_bundle.tar"
  ssh -p "$PORT" "$TARGET" "cd '$REMOTE_DIR' && tar -xf /workspace/mind_gpu_bundle.tar && rm -f /workspace/mind_gpu_bundle.tar"
else
  echo "[2/4] Processed MIND Parquet data already present on ${TARGET}; skipping upload."
fi

echo "[3/4] Uploading saved training progress from $PROGRESS_DIR -> ${REMOTE_DIR} ..."
LOCAL_PROGRESS_TAR="/tmp/recsys_gpu_progress_handoff_$$.tar"
tar -cf "$LOCAL_PROGRESS_TAR" -C "$PROGRESS_DIR" .
scp -P "$PORT" "$LOCAL_PROGRESS_TAR" "${TARGET}:/tmp/recsys_gpu_progress_handoff.tar"
rm -f "$LOCAL_PROGRESS_TAR"
ssh -p "$PORT" "$TARGET" "tar -xf /tmp/recsys_gpu_progress_handoff.tar -C '$REMOTE_DIR' && rm -f /tmp/recsys_gpu_progress_handoff.tar"

echo "[4/4] Verifying restored checkpoints on ${TARGET} ..."
ssh -p "$PORT" "$TARGET" "cd '$REMOTE_DIR' && ls -lh artifacts/plm_miner/ artifacts/checkpoints/ reports/metrics/ 2>/dev/null || true"

echo "============================================================"
echo " HANDOFF COMPLETE! Next on the new GPU (${TARGET}:${PORT}):"
echo "   1. Measure optimal batch/ckpt for this new GPU:"
echo "      ssh -p $PORT $TARGET 'source /venv/main/bin/activate 2>/dev/null || true; cd $REMOTE_DIR && PYTORCH_ALLOC_CONF=expandable_segments:True SKIP_INSTALL=1 BENCH_ONLY=1 bash scripts/gpu/run_cloud_gpu.sh'"
echo "   2. Resume automatically inside tmux (keeps exact opt_step & stage):"
echo "      ssh -p $PORT $TARGET -t 'tmux new -s train'"
echo "      source /venv/main/bin/activate 2>/dev/null || true && cd $REMOTE_DIR"
echo "      PYTORCH_ALLOC_CONF=expandable_segments:True AUTO_RESUME=1 SKIP_INSTALL=1 SKIP_SMOKE=1 BATCH_SIZE=<bs> GRAD_ACCUM=<acc> GRADIENT_CHECKPOINTING=<0|1> bash scripts/gpu/run_cloud_gpu.sh"
echo "============================================================"
