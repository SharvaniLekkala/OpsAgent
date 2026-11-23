#!/usr/bin/env bash
# scripts/run_all.sh
# Reproduce all OpsAgent results end-to-end from a clean state.
# Usage: bash scripts/run_all.sh
set -euo pipefail

echo "=== Step 1: Generate synthetic building data ==="
python data/generate.py --db-path data/building.duckdb --gt-path evals/ground_truth.json --days 14 --seed 42
echo "Done: data/building.duckdb, evals/ground_truth.json"

echo ""
echo "=== Step 2: Run test suite ==="
pytest tests/ -v
echo "All tests passed."

echo ""
echo "=== Step 3: Run reliability evaluation suite (k=3, 90 runs) ==="
python evals/run_evals.py \
  --db-path data/building.duckdb \
  --gt-path evals/ground_truth.json \
  --results-dir results \
  -k 3

echo ""
echo "=== Step 4: Final lint check ==="
ruff check src/ tests/ evals/

echo ""
echo "==================================================================="
echo " OpsAgent — All results reproduced."
echo " Results written to: results/"
echo "==================================================================="
