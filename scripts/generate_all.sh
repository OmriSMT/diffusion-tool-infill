#!/usr/bin/env bash
# Generate every template for one model.  [model environment]
#   bash scripts/generate_all.sh llada work/prompts_test.jsonl
set -euo pipefail
MODEL=$1
PROMPTS=${2:-work/prompts_test.jsonl}
for TEMPLATE in none bracket label cot; do
  python src/run.py --model "$MODEL" --template "$TEMPLATE" --prompts "$PROMPTS" --out "results/${MODEL}-${TEMPLATE}"
done
