#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${AHEF_PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PYTHON="${AHEF_PYTHON:-python}"
CACHE_ROOT="${AHEF_CACHE_ROOT:-${PROJECT_ROOT}/data/processed/ahef_event_cache}"
OUTPUT_DIR="${AHEF_OUTPUT_DIR:-${PROJECT_ROOT}/temp/sensitivity_analysis}"
PARALLEL="${AHEF_PARALLEL:-8}"
PERMUTATION_REPEATS="${AHEF_PERMUTATION_REPEATS:-50}"
TASK_FILE="${OUTPUT_DIR}/tasks.tsv"

mkdir -p "${OUTPUT_DIR}/logs"

"${PYTHON}" "${PROJECT_ROOT}/scripts/ahef/run_sensitivity_analyses.py" \
  --datasets nitrc_stroke_nirs hefmi_ich_patient \
  --cache-root "${CACHE_ROOT}" \
  --write-task-file "${TASK_FILE}"

run_fold() {
  local dataset="$1"
  local subject="$2"
  local safe_subject="${subject//\//_}"
  "${PYTHON}" "${PROJECT_ROOT}/scripts/ahef/run_sensitivity_analyses.py" \
    --dataset "${dataset}" \
    --test-subject "${subject}" \
    --cache-root "${CACHE_ROOT}" \
    --output-dir "${OUTPUT_DIR}" \
    --permutation-repeats "${PERMUTATION_REPEATS}" \
    >"${OUTPUT_DIR}/logs/${dataset}_${safe_subject}.log" 2>&1
}

export PROJECT_ROOT PYTHON CACHE_ROOT OUTPUT_DIR PERMUTATION_REPEATS
export -f run_fold

xargs -P "${PARALLEL}" -n 2 bash -c 'run_fold "$1" "$2"' _ <"${TASK_FILE}"

"${PYTHON}" "${PROJECT_ROOT}/scripts/ahef/summarize_sensitivity_analyses.py" \
  --input-dir "${OUTPUT_DIR}" \
  --output-dir "${OUTPUT_DIR}/summary"
