# Design decisions

Read this before changing anything. It records what was decided and why.

## Question

Does Template Infilling (TI) improve function calling of diffusion LMs on
BFCL, including correctly declining to call (irrelevance items), without
unfair advantages?

## Benchmark and subset

- BFCL **v3**, pinned at gorilla commit `cd9429ccf3d4d04156affe883c495b3b047e6b64`
  (2025-08-07). The next commit on main, `58f57e9` (2025-08-25), is the v4 release.
- `data/subset_ids_v3.json`: the exact 758 item IDs of the Bitter Lesson
  paper (at most 50 per category), from DiffuAgent's `test_case_ids_to_generate_v3.json`.
- We run the **558 single-turn** items (13 categories). Multi-turn (200 items)
  is out: it needs a stateful loop, prompts are long, and the paper reports
  0 successes for every dLLM. Optional extension later.
- Dev split for template pilots: 54 items NOT in the test subset
  (`export_prompts.py --dev-out`, seed 0). Choose wording on dev, then freeze.

## Prompt

- BFCL's official system prompt and function docs, unchanged, built with
  BFCL's own `func_doc_language_specific_pre_processing` and
  `system_prompt_pre_processing_chat_model` (exactly as its prompting handlers do).
- Then the model's own chat template (`apply_chat_template`). TI's code feeds
  raw text, but our models are instruct models.

## Templates (anchors in the response)

| Template | Anchors | Role |
|---|---|---|
| none | nothing | the paper's baseline; reproduction check |
| bracket | `[` | bracket only; needs no extraction |
| label | `Function calls: [` | labelled call slot |
| cot | first-person step-by-step reasoning, 4 anchors, call slot last | TI style, model's own voice |

- No function or parameter names are ever pre-filled (that would be an oracle).
- The call slot is always last and takes all leftover tokens of the budget.
  Unused positions become end-of-text padding. No closing `]` anchor: BFCL's
  decoder adds a missing `]`. (Pilot question: does a closing anchor help?)
- Earlier slots in cot are `--slot-len` tokens (default 24). End tokens there are
  dropped, not treated as the end of the answer (`postprocess.py`).
- Same total length (default 256, template tokens included) and steps
  (default 256) for every template. 256 matches DiffuAgent's cap.

## Decoding (plain `transformers`, greedy)

- LLaDA: own ~60-line TI loop (`decode_llada.py`): standard low-confidence
  remasking, anchors fixed. `block_length = gen_length` by default (all at
  once, as in TI). DSA off.
- Dream: Dream's `diffusion_generate` with `generation_tokens_hook_func`
  re-writing the anchors every step; `alg="entropy"`.
- Fast-dLLM v2: adapted from NVIDIA's `batch_sample` (Apache 2.0). Block-causal,
  so anchors in later blocks are invisible while an earlier block is decoded:
  TI should matter less here. Stops only on an end token inside the call slot.
- The Bitter Lesson paper ran LLaDA/Dream through Fast-dLLM's server
  (block 32, threshold 0.9, steps = gen length, max 256 new tokens, LLaDA
  context capped at 4000). Our plain decoder differs, so expect a gap in the
  reproduction check. `--block-length 32` gets closer.

## Scoring (no BFCL edits)

- `evaluate.py` registers a handler in BFCL's `MODEL_CONFIG_MAPPING` in memory,
  restricts BFCL's data files to the items we ran (v3 has no partial
  evaluation), and calls BFCL's `eval_runner.main`. One BFCL project folder
  per scored run.
- How BFCL scores "no call": the raw output is parsed as Python calls. On
  irrelevance items, parse failure or an empty list (`[]`, `[none]`, plain text)
  passes. On relevance items, only a parseable call passes.
- **Main table**: stock BFCL decoder (`--mode stock`). Only `none` and `bracket` are
  meaningful there: `label` and `cot` fail relevance items by design (text before `[`).
- **Second table**: one fixed extraction rule for every template (`--mode extract`,
  `extract.py`): text after the call-slot marker, then the first balanced
  `[...]`. Written before any run; never tuned.
- **Confound check**: `label` and `cot` must beat `bracket` and `none` under the same extraction,
  so a gain cannot come from the extraction alone.
- Reproduction check: `none` + stock parsing vs the paper's Table 2. Explain a
  big gap (version, decoder, budget) before going further.

## Error analysis (`analysis/errors.py`)

Each failure gets BFCL's own `error_type`, grouped as: unparseable,
truncated (unparseable and no end token in the call slot), wrong function,
wrong parameters (missing/extra/type/value), wrong count or call set, false
call (irrelevance), missed call (relevance), inference error. Report shares per
template; read a sample of failures by hand. Accuracy with bootstrap 95% CIs;
paired bootstrap for template differences.

## Known traps

- An inference error is stored as text ("Error during inference: ..."). BFCL
  counts it as "no call", so it PASSES irrelevance items. `errors.py` counts
  these separately; report them, and re-run or exclude them consistently.
- Weak models score high on irrelevance just by producing broken output
  (paper: FdLLM 99% irrelevance, 5.6% relevance). Always report relevance and
  irrelevance together.
- BFCL turns `_` in model folder names into `/`; run names use `-`.
- `trust_remote_code` downloads model code: pin `--revision` for the final runs.

## Open checks (need a GPU)

1. LLaDA/Dream chat templates load and prompts fit the context (LLaDA 4096).
2. Dream hook writes anchors as expected (inspect `raw` in result files).
3. Time per item; total runtime for 558 items x 4 templates x 3 models.
4. Does the model fill the call-slot tail with end tokens? (`hit_budget` rate.)
5. Does Fast-dLLM v2 run with transformers 4.49, or do LLaDA/Dream run with 4.53.1? (Then one env serves all three.)
