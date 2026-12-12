"""Smoke test the LLaDA and Fast-dLLM v2 decoder loops with a fake model on CPU.

Checks shapes, that every mask gets filled, and that anchors are never
overwritten. It says nothing about quality.  Run:  python tests/test_decoders_fake.py
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import decode_fastdllm_v2
import decode_llada

VOCAB, MASK, STOP = 60, 59, 58


class FakeModel:
    device = torch.device("cpu")

    def __init__(self, seed=0):
        self.g = torch.Generator().manual_seed(seed)

    def _logits(self, x):
        logits = torch.randn(x.shape[0], x.shape[1], VOCAB, generator=self.g)
        logits[..., MASK] = -1e9  # never predict the mask token
        return logits

    def __call__(self, x):
        return SimpleNamespace(logits=self._logits(x))

    def forward(self, input_ids, **kw):
        return SimpleNamespace(logits=self._logits(input_ids), past_key_values=None)


def check(resp, layout, gen_length):
    assert resp.shape[0] <= gen_length
    assert (resp != MASK).all(), "masks left in the output"
    for pos, ids in layout:
        if pos + len(ids) <= resp.shape[0]:
            assert resp[pos : pos + len(ids)].tolist() == ids, "anchor overwritten"


def main():
    prompt = torch.randint(0, 50, (1, 37))
    layout = [(0, [1, 2, 3]), (20, [4, 5]), (40, [6, 7, 8])]
    for block in (None, 16):
        resp = decode_llada.generate(FakeModel(), prompt, layout, gen_length=64, steps=64,
                                     block_length=block, mask_id=MASK)
        check(resp, layout, 64)
        print("ok llada, block_length =", block)
    slot = 43
    resp = decode_fastdllm_v2.generate(FakeModel(), prompt, layout, slot, gen_length=64,
                                       block_size=16, small_block_size=8, threshold=0.9,
                                       mask_id=MASK, stop_token=STOP)
    check(resp, layout, 64)
    print("ok fastdllm_v2, response length", resp.shape[0])


if __name__ == "__main__":
    main()
