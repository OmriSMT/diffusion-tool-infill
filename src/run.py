"""Generate BFCL responses with a dLLM and an answer template.  [model environment]

Reads the prompts JSONL from export_prompts.py, decodes each item, and writes
BFCL v3 result files: <out>/BFCL_v3_<category>_result.json, one JSON line per
item with at least {"id", "result"}.
Resumes: items already in the output are skipped.

Usage:
  python src/run.py --model llada --template bracket --prompts work/prompts_test.jsonl --out results/llada-bracket
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path
from tqdm import tqdm
import torch
from transformers import (AutoModel, AutoModelForCausalLM, AutoTokenizer, PreTrainedModel,
                          PreTrainedTokenizerBase)

from src.postprocess import end_token_ids, postprocess
from src.templates import TEMPLATES, AnchorPositions, place_anchors_in_prompt

MODELS = {
    "llada": "GSAI-ML/LLaDA-8B-Instruct",
    "dream": "Dream-org/Dream-v0-Instruct-7B",
    "fastdllm_v2": "Efficient-Large-Model/Fast_dLLM_v2_7B",
}


def load_model(model_key: str, decoder: str, revision: str | None = None) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    path = MODELS[model_key]
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True, revision=revision)
    if decoder == "fastdllm":
        import src.decode_fast_dllm as decode_fast_dllm
        return decode_fast_dllm.load(model_key, path, revision), tokenizer
    model_cls = AutoModelForCausalLM if model_key == "fastdllm_v2" else AutoModel
    model = model_cls.from_pretrained(path, trust_remote_code=True, torch_dtype=torch.bfloat16,
                                revision=revision).to("cuda").eval()
    return model, tokenizer


def decode(args: argparse.Namespace, model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase,
           messages: list[dict[str, str]], anchor_positions: AnchorPositions) -> torch.Tensor:
    prompt_text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    encoded_text = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).to("cuda")
    prompt_ids = encoded_text["input_ids"]
    if prompt_ids.shape[1] + args.gen_length > args.max_context:
        raise ValueError(f"prompt too long: {prompt_ids.shape[1]} + {args.gen_length} > {args.max_context}")

    if args.decoder == "fastdllm":
        import src.decode_fast_dllm as decode_fast_dllm
        return decode_fast_dllm.generate(args.model, model, prompt_ids, encoded_text["attention_mask"], anchor_positions,
                                        args.gen_length, args.steps, args.block_length or 32,
                                        args.threshold, args.cache)
    if args.model == "llada":
        import src.decode_llada as decode_llada
        return decode_llada.generate(model, prompt_ids, anchor_positions, args.gen_length, args.steps,
                                     args.block_length)
    if args.model == "dream":
        import src.decode_dream as decode_dream
        return decode_dream.generate(model, prompt_ids, encoded_text["attention_mask"], anchor_positions,
                                     args.gen_length, args.steps)

    import src.decode_fastdllm_v2 as decode_fastdllm_v2
    slot_start = anchor_positions[-1][0] + len(anchor_positions[-1][1]) if anchor_positions else 0
    return decode_fastdllm_v2.generate(model, prompt_ids, anchor_positions, slot_start, args.gen_length,
                                       block_size=args.block_length or 32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True, help="which dLLM to load")
    ap.add_argument("--template", choices=list(TEMPLATES), required=True, help="answer template pre-filled in the response (see templates.py)")
    ap.add_argument("--prompts", required=True, help="JSONL from export_prompts.py: one BFCL test entry per line (id, category, chat messages)")
    ap.add_argument("--out", required=True, help="folder for BFCL result files; entries already there are skipped")
    ap.add_argument("--gen-length", type=int, default=256, help="response length in tokens, template anchors included")
    ap.add_argument("--steps", type=int, default=256, help="number of denoising steps")
    ap.add_argument("--block-length", type=int, default=None, help="LLaDA: default = gen-length (all at once, as in TI). Fast-dLLM v2: default 32.")
    ap.add_argument("--slot-len", type=int, default=24, help="tokens in each non-call slot (cot template only)")
    ap.add_argument("--max-context", type=int, default=4096, help="max prompt + response tokens; longer entries are logged as errors")
    ap.add_argument("--revision", default=None, help="model repo commit to pin (use for final runs)")
    ap.add_argument("--decoder", choices=["ti", "fastdllm"], default="fastdllm")
    ap.add_argument("--threshold", type=float, default=0.9)
    ap.add_argument("--cache", choices=["default", "prefix", "dual", "none"], default="default")
    ap.add_argument("--limit", type=int, default=None, help="only the first N test entries (smoke tests)")
    args = ap.parse_args()

    results_folder = Path(args.out)
    results_folder.mkdir(parents=True, exist_ok=True)
    bfcl_test_entries = [json.loads(l) for l in open(args.prompts)][: args.limit]

    done = set()
    for f in results_folder.glob("BFCL_v3_*_result.json"):
        done |= {json.loads(l)["id"] for l in open(f)}
    pending_bfcl_entries = [e for e in bfcl_test_entries if e["id"] not in done]
    print(f"{len(pending_bfcl_entries)} to do, {len(done)} already done")

    model, tokenizer = load_model(model_key=args.model, revision=args.revision, decoder=args.decoder)
    anchor_positions = place_anchors_in_prompt(tokenizer, args.template, args.gen_length, args.slot_len)
    end_ids = end_token_ids(tokenizer)
    (results_folder / "config.json").write_text(json.dumps(vars(args) | {"anchor_positions": anchor_positions}, indent=1))

    for test_entry in tqdm(pending_bfcl_entries, total=len(pending_bfcl_entries)):

        t0 = time.time()
        result_record = {"id": test_entry["id"]}
        try:
            model_response = decode(args, model, tokenizer, test_entry["messages"], anchor_positions)
            text, hit_budget = postprocess(tokenizer, model_response, anchor_positions, end_ids)
            result_record.update(
                result=text,
                hit_budget=hit_budget,
                raw=tokenizer.decode(model_response.tolist(), skip_special_tokens=False),
            )
        except Exception as e:  # logged and reported separately by analysis/errors.py
            result_record.update(result=f"Error during inference: {e}", error=True,
                       traceback=traceback.format_exc())
            raise e from e

        result_record["latency"] = round(time.time() - t0, 2)
        with open(results_folder / f"BFCL_v3_{test_entry['category']}_result.json", "a") as f:
            f.write(json.dumps(result_record) + "\n")

        print(test_entry["id"], f"{result_record['latency']}s", result_record["result"][:120].replace("\n", " "))


if __name__ == "__main__":
    main()
