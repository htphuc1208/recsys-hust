#!/usr/bin/env bash
set -euo pipefail
python -m pip install -e '.[dev,neural-content]' -c configs/colab_ncb_constraints.txt
python -m src.models.neural_content.cli preflight --device cuda
