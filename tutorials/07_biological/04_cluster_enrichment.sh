#!/usr/bin/env bash
# Plot saved cluster enrichment bubbles; trailing CLI arguments override these defaults.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/data/home/wangyongyan/miniconda3/envs/DeSCORT/bin/python}"
PYTHON_SCRIPT="$SCRIPT_DIR/04_cluster_enrichment.py"

# Enrichment from hit_10_cluster. Analyze all ten clusters (IDs 0 through 9).
DEFAULT_ENRICHMENT_FILE="/fse/home/wangyongyan/Project/CellPainting/DeSCORT/other_model/DeSCORT/tutorials/07_biological/result/03_de_cluster/hit_10_cluster/results/cluster_pathway_complex_enrichment.csv"
DEFAULT_OUTPUT_DIR="/fse/home/wangyongyan/Project/CellPainting/DeSCORT/other_model/DeSCORT/tutorials/07_biological/result/04_cluster_enrichment/hit_10_cluster"
ENRICHMENT_FILE="${ENRICHMENT_FILE:-$DEFAULT_ENRICHMENT_FILE}"
OUTPUT_DIR="${OUTPUT_DIR:-$DEFAULT_OUTPUT_DIR}"
# Examples: CLUSTER="3" or CLUSTER="2 3 4".
CLUSTER="${CLUSTER:-0 1 2 3 4 5 6 7 8 9}"
read -r -a CLUSTER_IDS <<< "$CLUSTER"
PARAMS=(
    # Maximum number of pathways per cluster after raw P < 0.05 filtering.
    --top-n 10
    --fdr 0.05
    --figure-formats pdf svg png
    --png-dpi 400
)
export MPLCONFIGDIR="/tmp/descort_cluster_enrichment_matplotlib_1021"
exec "$PYTHON_BIN" -u "$PYTHON_SCRIPT" \
    --enrichment-file "$ENRICHMENT_FILE" --output-dir "$OUTPUT_DIR" \
    --cluster "${CLUSTER_IDS[@]}" "${PARAMS[@]}" "$@"
