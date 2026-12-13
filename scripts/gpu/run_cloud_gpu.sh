#!/usr/bin/env bash
# One-command cloud GPU training & Full Dev evaluation script for RunPod / Vast.ai.
#
# Recommended usage (inside tmux so SSH disconnects never kill training):
#   tmux new -s train
#   bash scripts/gpu/run_cloud_gpu.sh
#
# Optional env overrides:
#   SKIP_INSTALL=1     Skip pip install step
#   SKIP_SMOKE=1       Skip 20-step GPU smoke check
#   SKIP_FULL_DEV=1    Skip Full Dev 376K evaluation on the cloud machine
#   CONFIG=...         Override experiment YAML (default: configs/experiment/exp06_mind_plm_miner.yaml)

set -euo pipefail

CONFIG="${CONFIG:-configs/experiment/exp06_mind_plm_miner.yaml}"
LOG_DIR="logs/gpu_run"
mkdir -p "$LOG_DIR" dist

echo "============================================================"
echo " RecSys HUST — PLM-MINER Cloud GPU Pipeline"
echo " Config: $CONFIG"
echo "============================================================"

if [[ "${SKIP_INSTALL:-0}" != "1" ]]; then
  echo "[1/5] Installing Python dependencies..."
  pip install -q -e ".[serving]" transformers sentencepiece accelerate
fi

echo "[2/5] Inspecting GPU & selecting optimal batch/memory settings..."
read -r GPU_NAME VRAM_GB BATCH_SIZE GRAD_ACCUM CKPT_FLAG < <(
python - <<'PY'
import torch

if not torch.cuda.is_available():
    raise SystemExit("ERROR: CUDA GPU not detected. Verify your RunPod / Vast.ai instance.")

name = torch.cuda.get_device_name(0).replace(" ", "_")
vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
if vram >= 70:
    bs, accum, ckpt = 64, 1, "--no-gradient-checkpointing"
elif vram >= 35:
    bs, accum, ckpt = 64, 1, "--gradient-checkpointing"
else:
    bs, accum, ckpt = 32, 2, "--gradient-checkpointing"
print(f"{name} {vram:.1f} {bs} {accum} {ckpt}")
PY
)
echo "  GPU: $GPU_NAME (${VRAM_GB} GB VRAM)"
echo "  Selected: batch_size=$BATCH_SIZE, grad_accum=$GRAD_ACCUM (effective=64), $CKPT_FLAG"

if [[ "${SKIP_SMOKE:-0}" != "1" ]]; then
  echo "[3/5] Running 20-step GPU smoke check (verifies tokens, VRAM, loss, Val eval)..."
  python -m src.models.plm_miner.train \
    --config "$CONFIG" \
    --max-steps 20 \
    --batch-size "$BATCH_SIZE" \
    --grad-accum "$GRAD_ACCUM" \
    "$CKPT_FLAG" \
    2>&1 | tee "$LOG_DIR/smoke.log"
fi

echo "[4/5] Starting FULL end-to-end PLM-MINER training..."
python -m src.models.plm_miner.train \
  --config "$CONFIG" \
  --batch-size "$BATCH_SIZE" \
  --grad-accum "$GRAD_ACCUM" \
  "$CKPT_FLAG" \
  2>&1 | tee "$LOG_DIR/train.log"

if [[ "${SKIP_FULL_DEV:-0}" != "1" ]]; then
  echo "[5/5] Evaluating trained PLM-MINER on Full Dev (376,471 impressions)..."
  python -m src.evaluate --config "$CONFIG" 2>&1 | tee "$LOG_DIR/eval_dev.log"
fi

RESULT_ARCHIVE="dist/plm_miner_results.tar.gz"
tar -czf "$RESULT_ARCHIVE" \
  artifacts/checkpoints/exp06_mind_plm_miner_plm_miner.pkl \
  artifacts/plm_miner/exp06_news_table.npy \
  reports/metrics/exp06_mind_plm_miner_training.json \
  $( [[ -f reports/metrics/exp06_mind_plm_miner_dev.json ]] && echo reports/metrics/exp06_mind_plm_miner_dev.json ) \
  "$LOG_DIR"

echo "============================================================"
echo " DONE! Download results to your local machine:"
echo "   scp -P <PORT> root@<HOST>:$(pwd)/$RESULT_ARCHIVE ./dist/"
echo " Then extract locally:"
echo "   tar -xzf dist/plm_miner_results.tar.gz"
echo "============================================================"
