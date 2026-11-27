#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/data/home/wangyongyan/miniconda3/envs/DeSCORT/bin/python}"
METRIC_SCRIPT="${METRIC_SCRIPT:-$SCRIPT_DIR/04_calculate_vcc2026_metric_few_shot_1.9w.py}"
# The existing input directory is spelled DesSCORT; result labels use DeSCORT.
DATA_DIR="${DATA_DIR:-/fse/home/wangyongyan/Project/CellPainting/DeSCORT/tutorials/06_vc/test_anndata/few_shot_1.9w/data/DesSCORT}"
RESULT_ROOT="${RESULT_ROOT:-/fse/home/wangyongyan/Project/CellPainting/DeSCORT/tutorials/06_vc/test_anndata/few_shot_1.9w/result}"
SHOTS="${SHOTS:-0 10 50 100 500 1000}"
read -r -a SHOT_ARRAY <<< "$SHOTS"

PERT_COL="${PERT_COL:-Perturb_Gene}"
CONTROL_NAME="${CONTROL_NAME:-nontargeting}"
DEDUP_CONTROLS="${DEDUP_CONTROLS:-true}"
STRICT_ALIGNMENT="${STRICT_ALIGNMENT:-true}"
COPY_TRUTH_CONTROLS="${COPY_TRUTH_CONTROLS:-false}"
FDR_SCOPE="${FDR_SCOPE:-per_pert}"
N_JOBS="${N_JOBS:-8}"
BLAS_THREADS="${BLAS_THREADS:-4}"
SCIPY_CHECKS="${SCIPY_CHECKS:-100}"
REUSE_CACHE="${REUSE_CACHE:-true}"
SHOW_PROGRESS="${SHOW_PROGRESS:-true}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$BLAS_THREADS}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$BLAS_THREADS}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-$BLAS_THREADS}"

PARAMS=(
    --data_dir "$DATA_DIR"
    --result_root "$RESULT_ROOT"
    --shots "${SHOT_ARRAY[@]}"
    --pert_col "$PERT_COL"
    --control_name "$CONTROL_NAME"
    --dedup_controls "$DEDUP_CONTROLS"
    --strict_alignment "$STRICT_ALIGNMENT"
    --copy_truth_controls "$COPY_TRUTH_CONTROLS"
    --fdr_scope "$FDR_SCOPE"
    --n_jobs "$N_JOBS"
    --blas_threads "$BLAS_THREADS"
    --scipy_checks "$SCIPY_CHECKS"
    --reuse_cache "$REUSE_CACHE"
    --show_progress "$SHOW_PROGRESS"
)
# PM is perturb_mean_data.h5ad; both PM and DeSCORT are evaluated for every shot.
# Output: RESULT_ROOT/{DeSCORT,PM}/shot_N/ and DeSCORT_PM_comparison.csv/.xlsx.
if [[ -n "${CACHE_DIR:-}" ]]; then PARAMS+=(--cache_dir "$CACHE_DIR"); fi
if [[ -n "${GROUND_TRUTH_LAYER:-}" ]]; then PARAMS+=(--ground_truth_layer "$GROUND_TRUTH_LAYER"); fi
if [[ -n "${PREDICTION_LAYER:-}" ]]; then PARAMS+=(--prediction_layer "$PREDICTION_LAYER"); fi
if [[ -n "${BASELINE_LAYER:-}" ]]; then PARAMS+=(--baseline_layer "$BASELINE_LAYER"); fi
exec "$PYTHON_BIN" -u "$METRIC_SCRIPT" "${PARAMS[@]}" "$@"
