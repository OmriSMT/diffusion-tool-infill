#!/usr/bin/env bash
# Score every template of one model, both tables.  [scoring environment]
#   bash scripts/score_all.sh llada
set -euo pipefail
MODEL=$1
for TEMPLATE in none bracket label cot; do
  RUN="results/${MODEL}-${TEMPLATE}"
  [ -d "$RUN" ] || continue
  # Main table: stock BFCL parsing (only meaningful for none and bracket).
  python src/evaluate.py --run "$RUN" --template "$TEMPLATE" --mode stock
  # Second table: the same extraction rule for every template.
  python src/evaluate.py --run "$RUN" --template "$TEMPLATE" --mode extract
done
