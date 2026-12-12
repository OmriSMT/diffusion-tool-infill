"""Generate BFCL responses with a dLLM and an answer template.  [model environment]

Reads the prompts JSONL from export_prompts.py, decodes each item, and writes
BFCL v3 result files: <out>/BFCL_v3_<category>_result.json, one JSON line per
item with at least {"id", "result"}. Resumes: items already in the output are
skipped.

Usage:
  python src/run.py --model llada --template bracket --prompts work/prompts_test.jsonl --out results/llada-bracket
"""
import argparse
import json
import time
import traceback
from pathlib import Path

import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

from postprocess import end_token_ids, postprocess
from templates import TEMPLATES, build_layout

MODELS = {
    "llada": "GSAI-ML/LLaDA-8B-Instruct",
    "dream": "Dream-org/Dream-v0-Instruct-7B",
    "fastdllm_v2": "Efficient-Large-Model/Fast_dLLM_v2_7B",
}


def load(model_key, revision=None):
    path = MODELS[model_key]
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True, revision=revision)
    cls = AutoModelForCausalLM if model_key == "fastdllm_v2" else AutoModel
    model = cls.from_pretrained(path, trust_remote_code=True, torch_dtype=torch.bfloat16,
                                revision=revision).to("cuda").eval()
    return model, tok


def decode(args, model, tok, messages, layout):
    prompt_text = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    enc = tok(prompt_text, return_tensors="pt", add_special_tokens=False).to("cuda")
    prompt_ids = enc["input_ids"]
    if prompt_ids.shape[1] + args.gen_length > args.max_context:
        raise ValueError(f"prompt too long: {prompt_ids.shape[1]} + {args.gen_length} > {args.max_context}")
    if args.model == "llada":
        import decode_llada
        return decode_llada.generate(model, prompt_ids, layout, args.gen_length, args.steps,
                                     args.block_length)
    if args.model == "dream":
        import decode_dream
        return decode_dream.generate(model, prompt_ids, enc["attention_mask"], layout,
                                     args.gen_length, args.steps)
    import decode_fastdllm_v2
    slot_start = layout[-1][0] + len(layout[-1][1]) if layout else 0
    return decode_fastdllm_v2.generate(model, prompt_ids, layout, slot_start, args.gen_length,
                                       block_size=args.block_length or 32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--template", choices=list(TEMPLATES), required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gen-length", type=int, default=256)
    ap.add_argument("--steps", type=int, default=256)
    ap.add_argument("--block-length", type=int, default=None,
                    help="LLaDA: default = gen-length (all at once, as in TI). Fast-dLLM v2: default 32.")
    ap.add_argument("--slot-len", type=int, default=24, help="size of each non-call slot (template cot)")
    ap.add_argument("--max-context", type=int, default=4096)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--limit", type=int, default=None, help="only the first N items (smoke tests)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(args.prompts)][: args.limit]

    done = set()
    for f in out.glob("BFCL_v3_*_result.json"):
        done |= {json.loads(l)["id"] for l in open(f)}
    todo = [r for r in rows if r["id"] not in done]
    print(f"{len(todo)} to do, {len(done)} already done")

    model, tok = load(args.model, args.revision)
    layout = build_layout(tok, args.template, args.gen_length, args.slot_len)
    end_ids = end_token_ids(tok)
    (out / "config.json").write_text(json.dumps(vars(args) | {"layout": layout}, indent=1))

    for r in todo:
        t0 = time.time()
        rec = {"id": r["id"]}
        try:
            resp = decode(args, model, tok, r["messages"], layout)
            text, hit_budget = postprocess(tok, resp, layout, end_ids)
            rec.update(result=text, hit_budget=hit_budget,
                       raw=tok.decode(resp.tolist(), skip_special_tokens=False))
        except Exception as e:  # logged and reported separately by analysis/errors.py
            rec.update(result=f"Error during inference: {e}", error=True,
                       traceback=traceback.format_exc())
        rec["latency"] = round(time.time() - t0, 2)
        with open(out / f"BFCL_v3_{r['category']}_result.json", "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(r["id"], f"{rec['latency']}s", rec["result"][:120].replace("\n", " "))


if __name__ == "__main__":
    main()
