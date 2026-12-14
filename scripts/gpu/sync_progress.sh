#!/usr/bin/env bash
# Pull resumable GPU training progress from a remote Vast.ai / RunPod instance to local disk.
#
# Uses rsync (--partial --timeout=45) so interrupted/throttled international transfers resume
# mid-file and never re-download unchanged checkpoints.
#
# Modes:
#   default       Sync resumable checkpoints (*_resume.pt, *_news_encoder_trainable.pt), JSON reports & logs
#   --full        Also sync full inference artifacts (*.pkl, *_news_table.npy)
#   --logs-only   Fast (<3s) sync of JSON metrics and logs only (use when SSH egress is heavily throttled)
#
# Usage:
#   bash scripts/gpu/sync_progress.sh <PORT> <USER@HOST> [--dest dist/gpu_progress] [--full|--logs-only] [--watch 15]

set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: bash scripts/gpu/sync_progress.sh <PORT> <USER@HOST> [--dest DIR] [--remote-dir DIR] [--full|--logs-only] [--watch MINUTES]"
  exit 1
fi

PORT="$1"
TARGET="$2"
shift 2

DEST="dist/gpu_progress"
REMOTE_DIR="/workspace/recsys-hust"
WATCH_MIN=0
MODE="lite"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dest) DEST="$2"; shift 2 ;;
    --remote-dir) REMOTE_DIR="$2"; shift 2 ;;
    --watch) WATCH_MIN="$2"; shift 2 ;;
    --full) MODE="full"; shift ;;
    --logs-only) MODE="logs"; shift ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

SSH_CMD="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -p $PORT"

sync_once() {
  mkdir -p "$DEST"
  local ts
  ts=$(date +"%Y-%m-%d %H:%M:%S")
  echo "[$ts] Syncing ($MODE) from ${TARGET}:${PORT} -> ${DEST} ..."

  # Discover finalized remote files (never *.tmp) to avoid rsync glob errors on missing paths.
  local file_list
  file_list=$(ssh -o BatchMode=yes -o ConnectTimeout=15 -p "$PORT" "$TARGET" \
    "cd '$REMOTE_DIR' && MODE='$MODE' python3 - <<'PY'
import glob, os
from pathlib import Path

mode = os.environ['MODE']
patterns = [
    'reports/metrics/exp06*_training.json',
    'reports/metrics/exp06*_dev.json',
    'reports/metrics/exp05c*_dev.json',
    'logs/gpu_run/*.log',
    'logs/gpu_run/*.json',
    'logs/gpu_run/exit_status.txt',
]
if mode in ('lite', 'full'):
    patterns += [
        'artifacts/plm_miner/exp06*_news_encoder_trainable.pt',
        'artifacts/plm_miner/exp06*_resume.pt',
    ]
if mode == 'full':
    patterns += [
        'artifacts/plm_miner/exp06*_news_table.npy',
        'artifacts/checkpoints/exp06*_plm_miner.pkl',
        'artifacts/checkpoints/exp05c*_sasrec.pkl',
    ]

files = sorted({p for pat in patterns for p in glob.glob(pat) if Path(p).is_file() and not p.endswith('.tmp')})
for f in files:
    print(f'SYNC_FILE={f}')
PY" | awk -F= '/^SYNC_FILE=/{print $2}')

  if [[ -z "$file_list" ]]; then
    echo "[$ts] No matching files found on remote yet."
    return 0
  fi

  local tmp_list
  tmp_list=$(mktemp)
  printf '%s\n' "$file_list" > "$tmp_list"
  trap 'rm -f "${tmp_list:-}"' RETURN

  local attempt=1
  local max_attempts=3
  while (( attempt <= max_attempts )); do
    if rsync -av --partial --timeout=45 --files-from="$tmp_list" -e "$SSH_CMD" \
      "${TARGET}:${REMOTE_DIR}/" "${DEST}/"; then
      break
    fi
    echo "[$ts] WARN: rsync interrupted (attempt ${attempt}/${max_attempts}); resuming partial transfer..."
    attempt=$((attempt + 1))
    sleep 2
  done

  echo "[$ts] Synced files in $DEST:"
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
