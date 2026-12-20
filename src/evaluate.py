"""Score a run with BFCL v3's own checker.  [scoring environment]

This script:
1. registers one handler in BFCL's model table, in memory:
     --mode stock    BFCL's default prompting decoder (main table)
     --mode extract  our fixed extraction rule, then the same decoder (second table)
2. copies the run's result files into BFCL's result folder,
3. restricts BFCL's prompt and answer files to the items we ran
   (BFCL v3 has no partial evaluation: it asserts full category length),
4. calls BFCL's evaluation entry point.

Score files land in <work>/<name>/score/<name>/, with per-item error types.

Usage:
  python src/evaluate.py --run results/llada-bracket --template bracket --mode stock
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="folder with BFCL_v3_*_result.json files")
    ap.add_argument("--template", required=True, choices=["none", "bracket", "label", "cot"])
    ap.add_argument("--mode", required=True, choices=["stock", "extract"])
    ap.add_argument("--work", default=str(REPO / "work/bfcl"))
    args = ap.parse_args()

    # BFCL turns "_" in folder names into "/", so names use "-" only.
    name = f"{Path(args.run).name}-{args.mode}".replace("_", "-")

    # One BFCL project folder per scored run, so BFCL's leaderboard step only
    # ever sees this run (it fails on folders of models it does not know).
    project = Path(args.work).resolve() / name
    if project.exists():
        shutil.rmtree(project)
    os.environ["BFCL_PROJECT_ROOT"] = str(project)
    for key in list(os.environ):  # scoring needs no API access
        if key.endswith("_API_KEY"):
            del os.environ[key]

    sys.path.insert(0, str(REPO / "src"))
    from extract import extract_function_call
    from templates import CALL_SLOT_MARKER
    from bfcl_eval.constants.eval_config import RESULT_PATH
    from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING, ModelConfig
    from bfcl_eval.eval_checker import eval_runner
    from bfcl_eval.model_handler.base_handler import BaseHandler
    from bfcl_eval.model_handler.utils import (default_decode_ast_prompting,
                                               default_decode_execute_prompting)

    marker = CALL_SLOT_MARKER[args.template]
    use_extract = args.mode == "extract"

    class Handler(BaseHandler):
        def decode_ast(self, result: str, language: str = "Python") -> list[dict[str, Any]]:
            if use_extract:
                result = extract_function_call(result, marker)
            return default_decode_ast_prompting(result, language)

        def decode_execute(self, result: str) -> list[str]:
            if use_extract:
                result = extract_function_call(result, marker)
            return default_decode_execute_prompting(result)

    MODEL_CONFIG_MAPPING[name] = ModelConfig(
        model_name=name, display_name=name, url="", org="", license="",
        model_handler=Handler, is_fc_model=False)

    dest = RESULT_PATH / name
    dest.mkdir(parents=True)
    ran_ids, categories = set(), []
    for f in sorted(Path(args.run).glob("BFCL_v3_*_result.json")):
        rows = {}
        for line in open(f):
            r = json.loads(line)
            rows[r["id"]] = r  # last write wins if an item was re-run
        ran_ids |= set(rows)
        categories.append(f.name[len("BFCL_v3_"):-len("_result.json")])
        with open(dest / f.name, "w") as out:
            for r in rows.values():
                out.write(json.dumps(r) + "\n")
    if not categories:
        raise SystemExit(f"no result files in {args.run}")

    original_load_file = eval_runner.load_file

    def load_file_subset(path: Path, sort_by_id: bool = False) -> list[dict[str, Any]]:
        rows = original_load_file(path, sort_by_id=sort_by_id)
        return [r for r in rows if r.get("id") in ran_ids]

    eval_runner.load_file = load_file_subset
    eval_runner.main([name], categories, None, None)
    print(f"scores: {project / 'score' / name}")
    print_paper_columns(project / "score")


def read_row(path):
    import csv
    with open(path) as f:
        return next(csv.DictReader(f))


def pct(value):
    return None if value in ("N/A", "", None) else float(value.rstrip("%"))


def print_paper_columns(score_root):
    """Bitter Lesson Table 2 columns from BFCL's own summary CSVs.

    Only "Live Avg." is computed here (the paper uses a plain mean of the four
    live columns; BFCL weights by item count). Multi-turn counts as 0 in Overall.
    """
    overall = read_row(score_root / "data_overall.csv")
    live_cols = [pct(overall[c]) for c in ("Live Simple AST", "Live Multiple AST",
                                           "Live Parallel AST", "Live Parallel Multiple AST")]
    non_live_overall = pct(read_row(score_root / "data_non_live.csv")["Non_Live Overall Acc"])
    live_overall = pct(read_row(score_root / "data_live.csv")["Live Overall Acc"])
    columns = {
        "Non-Live Avg.": pct(overall["Non-Live AST Acc"]),
        "Live S.": live_cols[0], "Live M.": live_cols[1],
        "Live P.": live_cols[2], "Live PM.": live_cols[3],
        "Live Avg.": None if None in live_cols else sum(live_cols) / 4,
        "Rel.": pct(overall["Relevance Detection"]),
        "Irrel.": pct(overall["Irrelevance Detection"]),
        "Single-turn overall": (None if None in (non_live_overall, live_overall)
                                else (non_live_overall + live_overall) / 2),
        "Overall (multi-turn = 0)": pct(overall["Overall Acc"]),
    }
    print("\nPaper Table 2 columns (%):")
    for key, value in columns.items():
        print(f"  {key:26s} {'N/A' if value is None else f'{value:.1f}'}")

if __name__ == "__main__":
    main()
