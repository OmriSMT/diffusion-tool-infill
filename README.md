# dllm-ti-bfcl

Does Template Infilling (fixed anchors in the response, masked slots between
them) help diffusion language models call functions on BFCL v3?

Models: LLaDA-8B-Instruct, Dream-7B-Instruct, Fast-dLLM v2 (7B).
Templates: `none` (empty response, the paper baseline), `bracket` (`[`),
`label` (`Function calls: [`), `cot` (first-person step-by-step reasoning). See `DESIGN.md` for
every decision and why.

## Layout

```
data/subset_ids_v3.json     the 758 BFCL v3 item IDs used by the Bitter Lesson paper
src/templates.py            answer templates and their token layout
src/export_prompts.py       official BFCL prompts -> JSONL          [scoring env]
src/run.py                  decode with a model + template -> BFCL result files  [model env]
src/decode_llada.py         TI decoder for LLaDA
src/decode_dream.py         TI decoder for Dream (anchor hook)
src/decode_fastdllm_v2.py   TI decoder for Fast-dLLM v2 (adapted, Apache 2.0)
src/postprocess.py          cut the answer at the end token in the call slot
src/extract.py              the one extraction rule (second table only)
src/evaluate.py             score with BFCL's own checker, no BFCL edits  [scoring env]
analysis/errors.py          accuracy, error taxonomy, bootstrap CIs
tests/                      CPU tests (no model needed)
```

## Setup: two environments

The model code needs old `torch`/`transformers`; BFCL pulls in new ones. They
only share files, so keep them apart.

```bash
# Scoring environment (no GPU)
python3.11 -m venv .venv-score && source .venv-score/bin/activate
pip install -r requirements-score.txt

# Model environment (GPU)
python3.11 -m venv .venv-gen && source .venv-gen/bin/activate
pip install -r requirements-gen.txt            # LLaDA, Dream
# Fast-dLLM v2: requirements-gen-fastdllm.txt (transformers 4.53.1), separate env if needed
```

## Run

```bash
# 1. Prompts  [scoring env]
python src/export_prompts.py --out work/prompts_test.jsonl --dev-out work/prompts_dev.jsonl

# 2. Smoke test, then time one item  [model env]
python src/run.py --model llada --template none --prompts work/prompts_test.jsonl --out results/smoke --limit 5

# 3. Generate  [model env]  (resumes if interrupted)
bash scripts/generate_all.sh llada            # templates none, bracket, label, cot
# pilot on the dev split first:
python src/run.py --model llada --template cot --prompts work/prompts_dev.jsonl --out results/dev-llada-cot

# 4. Score  [scoring env]
bash scripts/score_all.sh llada
# or one run:  python src/evaluate.py --run results/llada-bracket --template bracket --mode stock

# 5. Tables
python analysis/errors.py \
  bracket=work/bfcl/llada-bracket-stock/score/llada-bracket-stock,results/llada-bracket \
  label=work/bfcl/llada-label-extract/score/llada-label-extract,results/llada-label \
  --compare bracket label --out work/tables
```

## Tests (CPU)

```bash
python tests/test_cpu.py               # templates, post-processing, extraction
python tests/test_decoders_fake.py     # decoder loops with a fake model (needs torch)
```

## References

- Template Infilling: Lee, Kim, Kwak, ACL 2026. Code: github.com/JunHoo-Lee/Template-Infilling (reference only; no license, nothing copied).
- Bitter Lesson of dLLMs for Agentic Workflows: Lu et al., ACL 2026. Item IDs from github.com/Coldmist-Lu/DiffuAgent.
- BFCL: Patil et al., ICML 2025. Pinned at commit `cd9429c` (v3).
- Fast-dLLM v2: NVlabs/Fast-dLLM (Apache 2.0); `decode_fastdllm_v2.py` is adapted from it.
