#!/usr/bin/env bash
# Pull resumable GPU training progress from a remote Vast.ai / RunPod instance to local disk.
#
# Uses tar-over-SSH (works on every container even without rsync) to safely snapshot:
#   - Resumable checkpoints (*_resume.pt, ~180 MB each)
#   - Best model checkpoints (*.pkl, *_news_table.npy, *_news_encoder_trainable.pt)
#   - Training & Full Dev JSON reports and GPU logs
#
# Usage:
#   bash scripts/gpu/sync_progress.sh <PORT> <USER@HOST> [--dest dist/gpu_progress] [--watch 15]
#
# Example:
#   bash scripts/gpu/sync_progress.sh 42373 root@84.109.43.115
#   bash scripts/gpu/sync_progress.sh 42373 root@84.109.43.115 --watch 15

set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: bash scripts/gpu/sync_progress.sh <PORT> <USER@HOST> [--dest DIR] [--remote-dir DIR] [--watch MINUTES]"
  exit 1
fi

PORT="$1"
TARGET="$2"
shift 2

DEST="dist/gpu_progress"
REMOTE_DIR="/workspace/recsys-hust"
WATCH_MIN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dest) DEST="$2"; shift 2 ;;
    --remote-dir) REMOTE_DIR="$2"; shift 2 ;;
    --watch) WATCH_MIN="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

sync_once() {
  mkdir -p "$DEST"
  local ts
  ts=$(date +"%Y-%m-%d %H:%M:%S")
  echo "[$ts] Syncing resumable GPU progress from ${TARGET}:${PORT} -> ${DEST} ..."

  # Pack only finalized files (never *.tmp) on the remote host, then copy via scp
  # (avoids Vast.ai/RunPod SSH banners ever corrupting a piped stdout tar stream).
  local remote_tar="/tmp/recsys_gpu_progress_sync.tar"
  local local_tar="${DEST}/.sync_incoming.tar"
  local count
  count=$(ssh -o BatchMode=yes -o ConnectTimeout=20 -p "$PORT" "$TARGET" \
    "cd '$REMOTE_DIR' && python3 - <<'PY'
import glob, tarfile
from pathlib import Path

patterns = [
    'artifacts/plm_miner/exp06*_resume.pt',
    'artifacts/plm_miner/exp06*_news_table.npy',
    'artifacts/plm_miner/exp06*_news_encoder_trainable.pt',
    'artifacts/checkpoints/exp06*_plm_miner.pkl',
    'artifacts/checkpoints/exp05c*_sasrec.pkl',
    'reports/metrics/exp06*_training.json',
    'reports/metrics/exp06*_dev.json',
    'reports/metrics/exp05c*_dev.json',
    'logs/gpu_run/*.log',
    'logs/gpu_run/*.json',
    'logs/gpu_run/exit_status.txt',
]
files = sorted({p for pat in patterns for p in glob.glob(pat) if Path(p).is_file() and not p.endswith('.tmp')})
with tarfile.open('$remote_tar', 'w') as tar:
    for f in files:
        tar.add(f)
print(f'SYNC_FILE_COUNT={len(files)}')
PY" | awk -F= '/^SYNC_FILE_COUNT=/{print $2}' | tail -n 1)

  if [[ -z "$count" || "$count" == "0" ]]; then
    echo "[$ts] No checkpoint/log files found on remote yet."
    return 0
  fi

  scp -o BatchMode=yes -o ConnectTimeout=20 -P "$PORT" "${TARGET}:${remote_tar}" "$local_tar"
  tar -xf "$local_tar" -C "$DEST"
  rm -f "$local_tar"
  ssh -o BatchMode=yes -o ConnectTimeout=20 -p "$PORT" "$TARGET" "rm -f '$remote_tar'" || true

  echo "[$ts] Sync complete. Local files in $DEST:"
  find "$DEST" -type f -printf '  %10s  %TY-%Tm-%Td %TH:%TM  %p\n' 2>/dev/null | sort || ls -lhR "$DEST"
}

if [[ "$WATCH_MIN" -gt 0 ]]; then
  echo "Watching every ${WATCH_MIN} minutes (Ctrl+C to stop)..."
  while true; do
    sync_once || echo "WARN: sync failed (network or GPU offline); retrying in ${WATCH_MIN} min..."
    sleep "$((WATCH_MIN * 60))"
  done
else
  sync_once
fi
