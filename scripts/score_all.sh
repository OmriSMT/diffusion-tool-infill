#!/usr/bin/env bash
# Score every arm of one model, both tables.  [scoring environment]
#   bash scripts/score_all.sh llada
set -euo pipefail
MODEL=$1
for ARM in none A B C; do
  RUN="results/${MODEL}-${ARM}"
  [ -d "$RUN" ] || continue
  # Main table: stock BFCL parsing (only meaningful for none and A).
  python src/evaluate.py --run "$RUN" --arm "$ARM" --mode stock
  # Second table: the same extraction rule for every arm.
  python src/evaluate.py --run "$RUN" --arm "$ARM" --mode extract
done
