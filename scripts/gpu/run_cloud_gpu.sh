#!/usr/bin/env bash
# One-command Option B Cloud GPU training & Full Dev evaluation script for RunPod / Vast.ai.
#
# Strict Option B Protocol (zero Dev peeking, 100% aligned Full Train comparison):
#   Stage 1: Train PLM-MINER on Sub-Train (09–13/11), select best_opt_step on Temporal Val (14/11)
#            tracking BOTH val_ndcg@10 and val_catalog_cold_ndcg@10.
#   Stage 2: Lock hyperparameters & epoch-equivalent optimizer-step budget, refit PLM-MINER on
#            Full Train (09–14/11) with val_impressions=null (never touches Dev).
#   Stage 3: Evaluate the Full-Train refitted PLM-MINER on Full Dev (15/11, 376,471 impressions)
#            using the 100% aligned Full Train cold/warm mask.
#   Optional: Train & evaluate full-data ID-SASRec (exp05c, 3.38M clicks) for a fair baseline.
#
# Recommended usage (inside tmux so SSH disconnects never kill training):
#   tmux new -s train
#   bash scripts/gpu/run_cloud_gpu.sh
#
# Optional env overrides:
#   SKIP_INSTALL=1             Skip pip install step
#   RUN_BENCH=1                Run real-batch VRAM/throughput probe before smoke/training
#   BENCH_ONLY=1               Run only the real-batch GPU probe and exit
#   SMOKE_ONLY=1               Stop after the isolated 1-epoch smoke check (do not start Stage 1)
#   SKIP_SMOKE=1               Skip isolated 1-epoch GPU smoke check
#   SMOKE_STEPS=20             Microbatches for smoke check (default: 20, 1 epoch)
#   SMOKE_VAL_IMPRESSIONS=2000 Val impressions cap for smoke check (default: 2000)
#   SMOKE_DIR=...              Isolated output dir for smoke (default: artifacts/smoke/gpu_check)
#   BATCH_SIZE=32              Override microbatch size (default: safe 32)
#   GRAD_ACCUM=4               Override gradient accumulation (default: 4, effective=128)
#   GRADIENT_CHECKPOINTING=1   1=--gradient-checkpointing (default), 0=--no-gradient-checkpointing
#   FROZEN_CACHE_DEVICE=auto   Override frozen lower-layer cache placement (auto|gpu|cpu)
#   AUTO_RESUME=1              1=auto-skip completed stages & resume *_resume.pt (default: 1), 0=fresh run
#   SAVE_RESUME_EVERY=2500     Save atomic *_resume.pt every N opt steps (default: 2500, ~11 min on L40S)
#   SKIP_REFIT=1               Skip Stage 2 Full Train refit (evaluate Stage 1 Sub-Train model only)
#   SKIP_FULL_DEV=1            Skip Full Dev 376K evaluation on the cloud machine
#   SKIP_SASREC_FULL=1         Skip full-data ID-SASRec baseline (exp05c)
#   RUN_ABLATIONS=1            Also run SOTA baselines/ablations (exp06a..exp06d) on Sub-Train -> Val/Dev
#   CONFIG=...                 Override Stage 1 YAML (default: configs/experiment/exp06_mind_plm_miner.yaml)
#   REFIT_CONFIG=...           Override Stage 2 YAML (default: configs/experiment/exp06_mind_plm_miner_refit.yaml)

set -euo pipefail

CONFIG="${CONFIG:-configs/experiment/exp06_mind_plm_miner.yaml}"
REFIT_CONFIG="${REFIT_CONFIG:-configs/experiment/exp06_mind_plm_miner_refit.yaml}"
SASREC_CONFIG="${SASREC_CONFIG:-configs/experiment/exp05c_mind_sasrec_full.yaml}"
SMOKE_DIR="${SMOKE_DIR:-artifacts/smoke/gpu_check}"
SMOKE_STEPS="${SMOKE_STEPS:-20}"
SMOKE_VAL_IMPRESSIONS="${SMOKE_VAL_IMPRESSIONS:-2000}"
LOG_DIR="logs/gpu_run"
mkdir -p "$LOG_DIR" dist

echo "============================================================"
echo " RecSys HUST — PLM-MINER Cloud GPU Pipeline (Option B)"
echo " Stage 1 Config: $CONFIG"
echo " Stage 2 Refit:  $REFIT_CONFIG"
echo "============================================================"

if [[ "${SKIP_INSTALL:-0}" != "1" ]]; then
  echo "[1/7] Installing Python dependencies..."
  pip install -q -e ".[serving]" transformers sentencepiece accelerate
fi

echo "[2/7] Inspecting GPU & configuring safe batch/memory settings..."
read -r GPU_NAME VRAM_GB < <(
python - <<'PY'
import torch

if not torch.cuda.is_available():
    raise SystemExit("ERROR: CUDA GPU not detected. Verify your RunPod / Vast.ai instance.")

name = torch.cuda.get_device_name(0).replace(" ", "_")
vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
print(f"{name} {vram:.1f}")
PY
)
# Safe starting point across all GPUs (effective batch = 128) given ~2,554 unique articles/batch
# at bs=128 and 17.9 GiB 16-bit frozen catalog cache. Scale up after measuring with RUN_BENCH=1.
BATCH_SIZE="${BATCH_SIZE:-32}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
if [[ "${GRADIENT_CHECKPOINTING:-1}" == "0" ]]; then
  CKPT_FLAG="--no-gradient-checkpointing"
else
  CKPT_FLAG="--gradient-checkpointing"
fi
EXTRA_TRAIN_ARGS=()
if [[ -n "${FROZEN_CACHE_DEVICE:-}" ]]; then
  EXTRA_TRAIN_ARGS+=(--frozen-cache-device "$FROZEN_CACHE_DEVICE")
fi
AUTO_RESUME="${AUTO_RESUME:-1}"
SAVE_RESUME_EVERY="${SAVE_RESUME_EVERY:-2500}"
EXTRA_TRAIN_ARGS+=(--save-resume-every-steps "$SAVE_RESUME_EVERY")

_stage_state() {
  # Print "<completed|resume|fresh> <resume_path>" for a PLM-MINER experiment YAML.
  STAGE_CFG="$1" python - <<'PY'
import json
import os
from pathlib import Path
import yaml

cfg = yaml.safe_load(Path(os.environ["STAGE_CFG"]).read_text(encoding="utf-8"))
out = cfg["output"]
summary_path = Path(out["summary"])
ckpt_path = Path(out["checkpoint"])
nt_path = Path(out["news_table"])
resume_path = Path(out["resume_checkpoint"]) if out.get("resume_checkpoint") else nt_path.with_name(f"{nt_path.stem}_resume.pt")

completed = False
if summary_path.is_file() and ckpt_path.is_file():
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        completed = bool(summary.get("completed"))
    except Exception:
        completed = False

if completed:
    print(f"completed {resume_path}")
elif resume_path.is_file():
    print(f"resume {resume_path}")
else:
    print(f"fresh {resume_path}")
PY
}

_dev_report_path() {
  STAGE_CFG="$1" python - <<'PY'
import os
from pathlib import Path
import yaml

cfg = yaml.safe_load(Path(os.environ["STAGE_CFG"]).read_text(encoding="utf-8"))
print(f"reports/metrics/{cfg['experiment_name']}_dev.json")
PY
}

EFF_BATCH=$((BATCH_SIZE * GRAD_ACCUM))
echo "  GPU: $GPU_NAME (${VRAM_GB} GB VRAM)"
echo "  Selected: batch_size=$BATCH_SIZE, grad_accum=$GRAD_ACCUM (effective=$EFF_BATCH), $CKPT_FLAG, auto_resume=$AUTO_RESUME, save_resume_every=$SAVE_RESUME_EVERY"

if [[ "${RUN_BENCH:-0}" == "1" || "${BENCH_ONLY:-0}" == "1" ]]; then
  echo "[2b/7] Probing peak VRAM & clicks/s across microbatch/checkpointing configs on real batches..."
  BENCH_ARGS=(
    --config "$CONFIG"
    --effective-batch "$EFF_BATCH"
    --json-out "$LOG_DIR/gpu_batch_probe.json"
  )
  if [[ -n "${FROZEN_CACHE_DEVICE:-}" ]]; then
    BENCH_ARGS+=(--frozen-cache-device "$FROZEN_CACHE_DEVICE")
  fi
  python scripts/gpu/benchmark_gpu_batch.py "${BENCH_ARGS[@]}" \
    2>&1 | tee "$LOG_DIR/gpu_batch_probe.log"
  if [[ "${BENCH_ONLY:-0}" == "1" ]]; then
    echo "BENCH_ONLY=1 set; exiting after GPU batch probe."
    exit 0
  fi
fi

if [[ "${SKIP_SMOKE:-0}" != "1" ]]; then
  echo "[3/7] Running isolated 1-epoch GPU smoke check (${SMOKE_STEPS} steps -> ${SMOKE_DIR})..."
  rm -rf "$SMOKE_DIR"
  python -m src.models.plm_miner.train \
    --config "$CONFIG" \
    --epochs 1 \
    --max-steps "$SMOKE_STEPS" \
    --max-val-impressions "$SMOKE_VAL_IMPRESSIONS" \
    --log-every 5 \
    --output-dir "$SMOKE_DIR" \
    --batch-size "$BATCH_SIZE" \
    --grad-accum "$GRAD_ACCUM" \
    "$CKPT_FLAG" \
    ${EXTRA_TRAIN_ARGS[@]+"${EXTRA_TRAIN_ARGS[@]}"} \
    2>&1 | tee "$LOG_DIR/smoke.log"
  if [[ "${SMOKE_ONLY:-0}" == "1" ]]; then
    echo "SMOKE_ONLY=1 set; exiting after isolated smoke check."
    exit 0
  fi
fi

read -r STAGE1_STATE STAGE1_RESUME_PATH < <(_stage_state "$CONFIG")
if [[ "$AUTO_RESUME" == "1" && "$STAGE1_STATE" == "completed" ]]; then
  echo "[4/7] Stage 1 ALREADY COMPLETED (AUTO_RESUME=1); skipping Sub-Train training."
else
  STAGE1_ARGS=(
    --config "$CONFIG"
    --batch-size "$BATCH_SIZE"
    --grad-accum "$GRAD_ACCUM"
    "$CKPT_FLAG"
    ${EXTRA_TRAIN_ARGS[@]+"${EXTRA_TRAIN_ARGS[@]}"}
  )
  if [[ "$AUTO_RESUME" == "1" && "$STAGE1_STATE" == "resume" ]]; then
    echo "[4/7] Stage 1: RESUMING PLM-MINER Sub-Train from $STAGE1_RESUME_PATH ..."
    STAGE1_ARGS+=(--resume "$STAGE1_RESUME_PATH")
  else
    echo "[4/7] Stage 1: Training PLM-MINER on Sub-Train (09–13/11) with Temporal Val (14/11) selection..."
  fi
  python -m src.models.plm_miner.train "${STAGE1_ARGS[@]}" \
    2>&1 | tee -a "$LOG_DIR/train_stage1_subtrain.log"
fi

FINAL_CONFIG="$CONFIG"
if [[ "${SKIP_REFIT:-0}" != "1" ]]; then
  read -r STAGE2_STATE STAGE2_RESUME_PATH < <(_stage_state "$REFIT_CONFIG")
  if [[ "$AUTO_RESUME" == "1" && "$STAGE2_STATE" == "completed" ]]; then
    echo "[5/7] Stage 2 Refit ALREADY COMPLETED (AUTO_RESUME=1); skipping Full Train refit."
  else
    # Lock epoch-equivalent optimizer steps from Stage 1's best Temporal Val checkpoint:
    # Full Train has 3,383,656 clicks vs Sub-Train 2,712,612 clicks (ratio 1.24738).
    REFIT_OPT_STEPS=$(
    STAGE1_CFG="$CONFIG" python - <<'PY'
import json
import os
from pathlib import Path
import yaml

cfg = yaml.safe_load(Path(os.environ["STAGE1_CFG"]).read_text(encoding="utf-8"))
summary_path = Path(cfg["output"]["summary"])
summary = json.loads(summary_path.read_text(encoding="utf-8"))
best_opt = int(summary.get("best_opt_step") or summary.get("best_global_step") or summary.get("final_opt_step") or 0)
scale = 3383656.0 / 2712612.0
print(max(1, int(round(best_opt * scale))) if best_opt > 0 else "")
PY
    )
    echo "[5/7] Stage 2 (Option B Refit): Full Train (09–14/11), zero Dev peeking..."
    echo "  Locked refit optimizer-step budget (epoch-equivalent to Stage 1 best): ${REFIT_OPT_STEPS:-full epochs}"
    REFIT_ARGS=(
      --config "$REFIT_CONFIG"
      --no-val
      --batch-size "$BATCH_SIZE"
      --grad-accum "$GRAD_ACCUM"
      "$CKPT_FLAG"
      ${EXTRA_TRAIN_ARGS[@]+"${EXTRA_TRAIN_ARGS[@]}"}
    )
    if [[ -n "$REFIT_OPT_STEPS" ]]; then
      REFIT_ARGS+=(--max-total-steps "$REFIT_OPT_STEPS")
    fi
    if [[ "$AUTO_RESUME" == "1" && "$STAGE2_STATE" == "resume" ]]; then
      echo "  RESUMING Stage 2 Refit from $STAGE2_RESUME_PATH ..."
      REFIT_ARGS+=(--resume "$STAGE2_RESUME_PATH")
    fi
    python -m src.models.plm_miner.train "${REFIT_ARGS[@]}" \
      2>&1 | tee -a "$LOG_DIR/train_stage2_refit.log"
  fi
  FINAL_CONFIG="$REFIT_CONFIG"
fi

if [[ "${SKIP_FULL_DEV:-0}" != "1" ]]; then
  echo "[6/7] Stage 3: Evaluating trained PLM-MINER on Full Dev (376,471 impressions)..."
  FINAL_DEV_REPORT=$(_dev_report_path "$FINAL_CONFIG")
  if [[ "$AUTO_RESUME" == "1" && -f "$FINAL_DEV_REPORT" ]]; then
    echo "  Found existing $FINAL_DEV_REPORT (AUTO_RESUME=1); skipping duplicate eval."
  else
    python -m src.evaluate --config "$FINAL_CONFIG" 2>&1 | tee -a "$LOG_DIR/eval_dev_refit.log"
  fi
  if [[ "$FINAL_CONFIG" != "$CONFIG" ]]; then
    STAGE1_DEV_REPORT=$(_dev_report_path "$CONFIG")
    if [[ "$AUTO_RESUME" == "1" && -f "$STAGE1_DEV_REPORT" ]]; then
      echo "  Found existing $STAGE1_DEV_REPORT (AUTO_RESUME=1); skipping duplicate eval."
    else
      python -m src.evaluate --config "$CONFIG" 2>&1 | tee -a "$LOG_DIR/eval_dev_stage1.log"
    fi
  fi
fi

if [[ "${SKIP_SASREC_FULL:-0}" != "1" && -f "$SASREC_CONFIG" ]]; then
  SASREC_DEV_REPORT=$(_dev_report_path "$SASREC_CONFIG")
  if [[ "$AUTO_RESUME" == "1" && -f "artifacts/checkpoints/exp05c_mind_sasrec_full_sasrec.pkl" && -f "$SASREC_DEV_REPORT" ]]; then
    echo "[7/7] Full-data ID-SASRec (exp05c) ALREADY COMPLETED (AUTO_RESUME=1); skipping."
  else
    echo "[7/7] Training & evaluating full-data ID-SASRec baseline (exp05c, Full Train 3.38M clicks)..."
    python -m src.train --config "$SASREC_CONFIG" 2>&1 | tee -a "$LOG_DIR/train_sasrec_full.log"
    if [[ "${SKIP_FULL_DEV:-0}" != "1" ]]; then
      python -m src.evaluate --config "$SASREC_CONFIG" 2>&1 | tee -a "$LOG_DIR/eval_sasrec_full_dev.log"
    fi
  fi
fi

if [[ "${RUN_ABLATIONS:-0}" == "1" ]]; then
  echo "[Ablations] Running SOTA baselines & ablations (exp06a..exp06d)..."
  for abl_cfg in \
    configs/experiment/exp06a_roberta_mean.yaml \
    configs/experiment/exp06b_plm_nrms.yaml \
    configs/experiment/exp06c_miner_vanilla.yaml \
    configs/experiment/exp06d_roberta_miner_v2.yaml; do
    if [[ -f "$abl_cfg" ]]; then
      abl_name=$(basename "$abl_cfg" .yaml)
      echo "  -> Training $abl_name..."
      python -m src.models.plm_miner.train \
        --config "$abl_cfg" \
        --batch-size "$BATCH_SIZE" \
        --grad-accum "$GRAD_ACCUM" \
        "$CKPT_FLAG" \
        ${EXTRA_TRAIN_ARGS[@]+"${EXTRA_TRAIN_ARGS[@]}"} \
        2>&1 | tee "$LOG_DIR/train_${abl_name}.log"
      if [[ "${SKIP_FULL_DEV:-0}" != "1" ]]; then
        python -m src.evaluate --config "$abl_cfg" 2>&1 | tee "$LOG_DIR/eval_${abl_name}_dev.log"
      fi
    fi
  done
fi

RESULT_ARCHIVE="dist/plm_miner_results.tar.gz"
ARCHIVE_FILES=("$LOG_DIR")
for optional in \
  artifacts/checkpoints/exp06_mind_plm_miner_plm_miner.pkl \
  artifacts/plm_miner/exp06_news_table.npy \
  reports/metrics/exp06_mind_plm_miner_training.json \
  artifacts/plm_miner/exp06_news_encoder_trainable.pt \
  artifacts/checkpoints/exp06_mind_plm_miner_refit_plm_miner.pkl \
  artifacts/plm_miner/exp06_refit_news_table.npy \
  artifacts/plm_miner/exp06_refit_news_encoder_trainable.pt \
  reports/metrics/exp06_mind_plm_miner_refit_training.json \
  reports/metrics/exp06_mind_plm_miner_refit_dev.json \
  reports/metrics/exp06_mind_plm_miner_dev.json \
  artifacts/checkpoints/exp05c_mind_sasrec_full_sasrec.pkl \
  reports/metrics/exp05c_mind_sasrec_full_dev.json \
  reports/metrics/exp06a_roberta_mean_training.json \
  reports/metrics/exp06a_roberta_mean_dev.json \
  reports/metrics/exp06b_plm_nrms_training.json \
  reports/metrics/exp06b_plm_nrms_dev.json \
  reports/metrics/exp06c_miner_vanilla_training.json \
  reports/metrics/exp06c_miner_vanilla_dev.json \
  artifacts/checkpoints/exp06d_roberta_miner_v2_plm_miner.pkl \
  artifacts/plm_miner/exp06d_news_table.npy \
  artifacts/plm_miner/exp06d_news_encoder_trainable.pt \
  reports/metrics/exp06d_roberta_miner_v2_training.json \
  reports/metrics/exp06d_roberta_miner_v2_dev.json; do
  if [[ -f "$optional" ]]; then
    ARCHIVE_FILES+=("$optional")
  fi
done

tar -czf "$RESULT_ARCHIVE" "${ARCHIVE_FILES[@]}"

echo "============================================================"
echo " DONE! Download results to your local machine:"
echo "   scp -P <PORT> root@<HOST>:$(pwd)/$RESULT_ARCHIVE ./dist/"
echo " Then extract locally:"
echo "   tar -xzf dist/plm_miner_results.tar.gz"
echo "============================================================"
