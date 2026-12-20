"""Accuracy, error taxonomy and bootstrap CIs from BFCL score files.  [stdlib only]

For each run, give the BFCL score folder (from evaluate.py) and the results
folder (from run.py), as LABEL=SCORE_DIR,RESULTS_DIR.

Usage:
  python analysis/errors.py \
      A=work/bfcl/llada-A-stock,results/llada-A \
      B=work/bfcl/llada-B-extract,results/llada-B \
      --compare A B --out work/tables
"""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

GROUPS = [  # (group, test on BFCL error_type), first match wins
    ("unparseable", lambda t: t.startswith("ast_decoder:")),
    ("missed_call", lambda t: t == "relevance_error:decoder_failed"),
    ("false_call", lambda t: t.endswith("irrelevance_error:decoder_success")),
    ("wrong_function", lambda t: t.endswith("wrong_func_name")),
    ("wrong_count_or_set", lambda t: t.endswith("wrong_count") or t.endswith("cannot_find_match")),
    ("wrong_params", lambda t: t.split(":")[0] in {"type_error", "value_error", "dict_checker",
                                                  "list_dict_checker", "simple_function_checker"}),
]


def group_of(error_type, result_row):
    if result_row.get("error"):
        return "inference_error"
    for name, test in GROUPS:
        if test(error_type):
            if name == "unparseable" and result_row.get("hit_budget"):
                return "truncated"
            return name
    return "other"


def load_run(score_dir, results_dir):
    """Returns {id: (category, correct, group or None, error_type or None)}."""
    results = {}
    for f in Path(results_dir).glob("BFCL_v3_*_result.json"):
        cat = f.name[len("BFCL_v3_"):-len("_result.json")]
        for line in open(f):
            r = json.loads(line)
            results[r["id"]] = (cat, r)
    score_files = sorted(Path(score_dir).rglob("BFCL_v3_*_score.json"))
    if not results:
        raise SystemExit(f"no result files in {results_dir}")
    if not score_files:
        raise SystemExit(f"no BFCL score files under {score_dir} (wrong path? evaluate.py "
                         f"prints the score folder at the end)")
    scored = {f.name[len("BFCL_v3_"):-len("_score.json")] for f in score_files}
    missing = sorted({cat for cat, _ in results.values()} - scored)
    if missing:
        raise SystemExit(f"{score_dir}: no score file for {missing}")
    failures = {}
    for f in score_files:
        lines = open(f).read().splitlines()
        for line in lines[1:]:  # line 0 is the accuracy header
            e = json.loads(line)
            failures[e["id"]] = e.get("error_type", "unknown")
    items = {}
    for item_id, (cat, r) in results.items():
        if item_id in failures:
            items[item_id] = (cat, False, group_of(failures[item_id], r), failures[item_id])
        else:
            items[item_id] = (cat, not r.get("error"), "inference_error" if r.get("error") else None, None)
    return items


def paper_row(acc):
    """Bitter Lesson Table 2 columns from per-category accuracy (in %).

    Matches BFCL v3's own aggregation (eval_runner_helper.generate_leaderboard_csv),
    checked against the paper's numbers: Non-Live Avg. = unweighted mean of
    simple (= mean of python simple, java, javascript), multiple, parallel,
    parallel_multiple; Live Avg. = unweighted mean of the four live columns
    (the paper's own average; BFCL weights it); Irrel. = mean of irrelevance
    and live_irrelevance; Overall = mean of BFCL's live, non-live and multi-turn
    overalls. We do not run multi-turn, so we report the single-turn part.
    """
    mean = lambda xs: sum(xs) / len(xs)
    simple = mean([acc["simple"], acc["java"], acc["javascript"]])
    non_live = mean([simple, acc["multiple"], acc["parallel"], acc["parallel_multiple"]])
    live_cols = [acc["live_simple"], acc["live_multiple"], acc["live_parallel"], acc["live_parallel_multiple"]]
    irrel = mean([acc["irrelevance"], acc["live_irrelevance"]])
    # BFCL's overalls: non-live unweighted incl. irrelevance; live weighted by item count.
    non_live_overall = mean([simple, acc["multiple"], acc["parallel"], acc["parallel_multiple"], acc["irrelevance"]])
    live_cats = ["live_simple", "live_multiple", "live_parallel", "live_parallel_multiple",
                 "live_irrelevance", "live_relevance"]
    live_overall = sum(acc[c] * acc["_n"][c] for c in live_cats) / sum(acc["_n"][c] for c in live_cats)
    return {
        "Non-Live Avg.": non_live,
        "Live S.": live_cols[0], "Live M.": live_cols[1], "Live P.": live_cols[2], "Live PM.": live_cols[3],
        "Live Avg.": mean(live_cols),
        "Rel.": acc["live_relevance"],
        "Irrel.": irrel,
        "Single-turn overall": mean([non_live_overall, live_overall]),
        "Overall (multi-turn = 0)": (non_live_overall + live_overall + 0) / 3,
    }


def bootstrap_ci(values, n=10000, seed=0):
    rng = random.Random(seed)
    k = len(values)
    means = sorted(sum(rng.choice(values) for _ in range(k)) / k for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="LABEL=SCORE_DIR,RESULTS_DIR")
    ap.add_argument("--compare", nargs=2, metavar=("BASE", "NEW"), help="paired bootstrap NEW - BASE")
    ap.add_argument("--out", default=None, help="folder for CSV tables")
    args = ap.parse_args()

    runs = {}
    for spec in args.runs:
        label, dirs = spec.split("=", 1)
        score_dir, results_dir = dirs.split(",", 1)
        runs[label] = load_run(score_dir, results_dir)

    acc_rows, err_rows, paper_rows, paper_header = [], [], [], []
    for label, items in runs.items():
        by_cat = defaultdict(list)
        for cat, ok, _, _ in items.values():
            by_cat[cat].append(1 if ok else 0)
        allv = [v for vs in by_cat.values() for v in vs]
        lo, hi = bootstrap_ci(allv)
        print(f"\n== {label}: {sum(allv)}/{len(allv)} = {100*sum(allv)/len(allv):.1f}%  (95% CI {100*lo:.1f}-{100*hi:.1f})")
        for cat in sorted(by_cat):
            vs = by_cat[cat]
            print(f"   {cat:24s} {100*sum(vs)/len(vs):5.1f}%  (n={len(vs)})")
            acc_rows.append([label, cat, len(vs), sum(vs), round(100 * sum(vs) / len(vs), 1)])
        acc_rows.append([label, "ALL", len(allv), sum(allv), round(100 * sum(allv) / len(allv), 1)])
        acc = {c: 100 * sum(v) / len(v) for c, v in by_cat.items()}
        acc["_n"] = {c: len(v) for c, v in by_cat.items()}
        try:
            row = paper_row(acc)
            print("   paper layout: " + " | ".join(f"{k} {v:.1f}" for k, v in row.items()))
            paper_rows.append([label] + [round(v, 1) for v in row.values()])
            paper_header = list(row)
        except KeyError as e:
            print(f"   paper layout: skipped, category {e} not in this run")
        groups = Counter(g for _, ok, g, _ in items.values() if not ok)
        fails = sum(groups.values()) or 1
        print("   errors:", ", ".join(f"{g} {100*c/fails:.0f}%" for g, c in groups.most_common()))
        for g, c in groups.most_common():
            err_rows.append([label, g, c, round(100 * c / fails, 1)])
        fine = Counter(t for _, ok, _, t in items.values() if not ok and t)
        for t, c in fine.most_common():
            err_rows.append([label, "type:" + t, c, round(100 * c / fails, 1)])

    if args.compare:
        a, b = (runs[x] for x in args.compare)
        shared = sorted(set(a) & set(b))
        diffs = [(1 if b[i][1] else 0) - (1 if a[i][1] else 0) for i in shared]
        lo, hi = bootstrap_ci(diffs)
        mean = sum(diffs) / len(diffs)
        print(f"\n== {args.compare[1]} - {args.compare[0]} on {len(shared)} shared items: "
              f"{100*mean:+.1f} points (95% CI {100*lo:+.1f} to {100*hi:+.1f})")

    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "accuracy.csv", "w", newline="") as f:
            csv.writer(f).writerows([["run", "category", "n", "correct", "accuracy"]] + acc_rows)
        with open(out / "errors.csv", "w", newline="") as f:
            csv.writer(f).writerows([["run", "error", "count", "share_of_failures"]] + err_rows)
        if paper_rows:
            with open(out / "paper_table.csv", "w", newline="") as f:
                csv.writer(f).writerows([["run"] + paper_header] + paper_rows)
        print(f"\nwrote {out/'accuracy.csv'}, {out/'errors.csv'} and {out/'paper_table.csv'}")


if __name__ == "__main__":
    main()