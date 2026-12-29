#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON_BIN="${INREL_PYTHON:-python3}"
exec env -u PYTHONPATH PYTHONNOUSERSITE=1 MPLCONFIGDIR="$ROOT_DIR/.mplconfig" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 "$PYTHON_BIN" "$@"
