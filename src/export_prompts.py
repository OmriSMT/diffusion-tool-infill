"""Export the official BFCL v3 prompts to a JSONL file.

Builds each item's messages exactly as BFCL's prompting handlers do
(base_oss_handler._pre_query_processing_prompting): language hints on the
function docs, then the official system prompt with the function list.

Writes one line per item: {"id", "category", "messages"}.
Also writes a dev split: items NOT in the test subset, for template pilots.

Usage:
  python src/export_prompts.py --out work/prompts_test.jsonl --dev-out work/prompts_dev.jsonl
"""
from __future__ import annotations

import argparse
import copy
import json
import random
from typing import Any
from pathlib import Path

from bfcl_eval.constants.eval_config import PROMPT_PATH
from bfcl_eval.model_handler.utils import (
    func_doc_language_specific_pre_processing,
    system_prompt_pre_processing_chat_model,
)
from bfcl_eval.utils import load_file

REPO = Path(__file__).resolve().parents[1]
SINGLE_TURN = [
    "simple", "multiple", "parallel", "parallel_multiple", "java", "javascript",
    "live_simple", "live_multiple", "live_parallel", "live_parallel_multiple",
    "irrelevance", "live_irrelevance", "live_relevance",
]


def build_messages(entry: dict[str, Any]) -> list[dict[str, str]]:
    entry = copy.deepcopy(entry)
    category = entry["id"].rsplit("_", 1)[0]
    functions = func_doc_language_specific_pre_processing(entry["function"], category)
    first_turn = entry["question"][0]
    return system_prompt_pre_processing_chat_model(first_turn, functions, category)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default=str(REPO / "data/subset_ids_v3.json"))
    ap.add_argument("--out", required=True, help="output JSONL file for test prompts")
    ap.add_argument("--dev-out", default=None, help="output JSONL file for dev prompts")
    ap.add_argument("--dev-per-category", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    subset = json.load(open(args.subset))
    rng = random.Random(args.seed)
    test_rows, dev_rows = [], []

    for category in SINGLE_TURN:
        entries = load_file(PROMPT_PATH / f"BFCL_v3_{category}.json")
        by_id = {e["id"]: e for e in entries}
        wanted = subset[category]
        missing = [i for i in wanted if i not in by_id]
        if missing:
            raise SystemExit(f"{category}: {len(missing)} subset ids not in BFCL data, e.g. {missing[:3]}")
        for item_id in wanted:
            test_rows.append({"id": item_id, "category": category,
                              "messages": build_messages(by_id[item_id])})
        rest = sorted(set(by_id) - set(wanted))
        for item_id in rng.sample(rest, min(args.dev_per_category, len(rest))):
            dev_rows.append({"id": item_id, "category": category,
                             "messages": build_messages(by_id[item_id])})

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for r in test_rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(test_rows)} test prompts to {args.out}")
    if args.dev_out:
        with open(args.dev_out, "w") as f:
            for r in dev_rows:
                f.write(json.dumps(r) + "\n")
        print(f"wrote {len(dev_rows)} dev prompts to {args.dev_out}")


if __name__ == "__main__":
    main()
