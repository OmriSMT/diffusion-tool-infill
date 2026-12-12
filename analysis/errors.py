"""Accuracy, error taxonomy and bootstrap CIs from BFCL score files.  [either environment, stdlib only]

For each run, give the BFCL score folder (from evaluate.py) and the results
folder (from run.py), as LABEL=SCORE_DIR,RESULTS_DIR.

Usage:
  python analysis/errors.py \
      bracket=work/bfcl/score/llada-bracket-stock,results/llada-bracket \
      label=work/bfcl/score/llada-label-extract,results/llada-label \
      --compare bracket label --out work/tables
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
    failures = {}
    for f in Path(score_dir).glob("BFCL_v3_*_score.json"):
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

    acc_rows, err_rows = [], []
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
        print(f"\nwrote {out/'accuracy.csv'} and {out/'errors.csv'}")


if __name__ == "__main__":
    main()
