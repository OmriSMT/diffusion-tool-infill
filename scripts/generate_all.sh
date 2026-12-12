#!/usr/bin/env bash
# Generate every arm for one model.  [model environment]
#   bash scripts/generate_all.sh llada work/prompts_test.jsonl
set -euo pipefail
MODEL=$1
PROMPTS=${2:-work/prompts_test.jsonl}
for ARM in none A B C; do
  python src/run.py --model "$MODEL" --arm "$ARM" --prompts "$PROMPTS" --out "results/${MODEL}-${ARM}"
done
