"""Write fake run folders (no model needed) to test scoring and analysis."""
import json, sys
from pathlib import Path
from bfcl_eval.constants.eval_config import POSSIBLE_ANSWER_PATH
from bfcl_eval.utils import load_file

out = Path(sys.argv[1])
prompts = [json.loads(l) for l in open(sys.argv[2])]
answers = {}
for cat in ["simple", "multiple"]:
    for a in load_file(POSSIBLE_ANSWER_PATH / f"BFCL_v3_{cat}.json"):
        answers[a["id"]] = a["ground_truth"]

def call(gt):
    parts = []
    for c in gt:
        (fn, params), = c.items()
        args = ", ".join(f"{k}={v[0]!r}" for k, v in params.items() if v and v[0] != "")
        parts.append(f"{fn}({args})")
    return ", ".join(parts)

for template in ["bracket", "label"]:
    d = out / f"fake-{template}"; d.mkdir(parents=True, exist_ok=True)
    for f in d.glob("*.json"): f.unlink()
    for i, p in enumerate(r for r in prompts if r["category"] in ("simple", "multiple", "irrelevance")):
        cat = p["category"]
        if cat == "irrelevance":
            body = ["]", "none]", "get_weather(city='Paris')]", "]"][i % 4]
        else:
            body = call(answers[p["id"]]) + "]" if i % 3 else "garbled ((("
        prefix = "[" if template == "bracket" else "Function calls: ["
        rec = {"id": p["id"], "result": prefix + body, "hit_budget": (i % 3 == 0 and cat != "irrelevance")}
        with open(d / f"BFCL_v3_{cat}_result.json", "a") as fh:
            fh.write(json.dumps(rec) + "\n")
print("ok")
