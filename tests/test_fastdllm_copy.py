"""Check that our copies of Fast-dLLM's decoders differ ONLY in the "# TI" lines.

Needs the pinned clone at third_party/Fast-dLLM (see src/decode_fastdllm.py).
Run:  python tests/test_fastdllm_copy.py
"""
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FAST = REPO / "third_party/Fast-dLLM/v1"
# Original lines that a "# TI" line replaces (the rest of the TI lines are additions).
REPLACED = {
    "remasking='low_confidence', mask_id=126336, threshold=None, factor=None):",
    "x[:, current_block_start] = x0[:, current_block_start]",
}


def function_lines(lines, start, dedent=0):
    """Lines of the function starting with `start`, up to the next top-level item."""
    i = next(k for k, l in enumerate(lines) if l.lstrip().startswith(start))
    indent = len(lines[i]) - len(lines[i].lstrip())
    out = [lines[i]]
    for l in lines[i + 1:]:
        if l.strip() and len(l) - len(l.lstrip()) <= indent and not l.lstrip().startswith(")"):
            break
        out.append(l)
    return [l[dedent:] if l.startswith(" " * dedent) else l for l in out]


def compare(ours_file, orig_file, start, orig_dedent=0):
    ours = function_lines((REPO / "src" / ours_file).read_text().splitlines(), start)
    orig = function_lines((FAST / orig_file).read_text().splitlines(), start, orig_dedent)
    ours = [l.rstrip() for l in ours if "# TI" not in l and l.strip()]
    orig = [l.rstrip() for l in orig if l.strip() not in REPLACED and l.strip()]
    assert ours == orig, f"{ours_file}:{start} differs from Fast-dLLM beyond the # TI lines"
    print("ok", ours_file, start)


if __name__ == "__main__":
    if not FAST.is_dir():
        raise SystemExit(f"clone Fast-dLLM to {FAST.parent} first")
    compare("../src/fastdllm_llada_ti.py", "llada/generate.py", "def generate(")
    compare("../src/fastdllm_llada_ti.py", "llada/generate.py", "def generate_with_prefix_cache(")
    compare("../src/fastdllm_dream_ti.py", "dream/model/generation_utils_block.py", "def _sample(", orig_dedent=4)
