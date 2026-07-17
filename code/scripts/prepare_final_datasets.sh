#!/usr/bin/env bash

set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 /path/to/epi_weekly_2015_2019.xlsx" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PROJECT_ROOT="$(cd "${CODE_DIR}/.." && pwd)"
PYTHON_BIN="${PROJECT_ROOT}/env/bin/python"
INPUT_PATH="$1"

if [[ ! -f "${INPUT_PATH}" ]]; then
  echo "EPI source file not found: ${INPUT_PATH}" >&2
  exit 1
fi

EPI_SOURCE_DIR="$(cd "$(dirname "${INPUT_PATH}")" && pwd)"
EPI_SOURCE_PATH="${EPI_SOURCE_DIR}/$(basename "${INPUT_PATH}")"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Python environment not found: ${PYTHON_BIN}" >&2
  exit 1
fi

echo "Step 1/2: downloading and aggregating regional weather data"
(
  cd "${CODE_DIR}"
  "${PYTHON_BIN}" -m src.data.weather_load
)

echo "Step 2/2: building final research datasets"
(
  cd "${CODE_DIR}"
  "${PYTHON_BIN}" - <<PY
from pathlib import Path

from src.data.build_research_datasets import build_research_datasets

summary = build_research_datasets(epi_source_path=Path(r"${EPI_SOURCE_PATH}"))
print(summary)
PY
)

echo "Done. Final datasets are available in ${CODE_DIR}/data/final"
