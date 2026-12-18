"""Template Infilling decoder for Fast-dLLM v2.  [model environment]

Adapted from NVlabs/Fast-dLLM v2/generation_functions.py (`batch_sample`),
Apache License 2.0, Copyright NVIDIA. Changes: batch size 1, no sub-block
cache, anchors written into each block as it is created, and an end token
only stops generation once it falls inside the call slot.

Note: Fast-dLLM v2 decodes block by block with block-causal attention, so
while a block is decoded, anchors in LATER blocks are not visible. TI's
effect is expected to be weaker here than for LLaDA and Dream.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from transformers import PreTrainedModel

    from src.templates import AnchorPositions

FAST_DLLM_MASK_ID = 151665
FAST_DLLM_STOP_TOKEN = 151645


@torch.no_grad()
def generate(model: PreTrainedModel, prompt_ids: torch.Tensor, layout: AnchorPositions,
             call_slot_start: int, gen_length: int = 256, block_size: int = 32,
             small_block_size: int = 8, threshold: float = 0.9, mask_id: int = FAST_DLLM_MASK_ID,
             stop_token: int = FAST_DLLM_STOP_TOKEN) -> torch.Tensor:
    """call_slot_start: response position where the call slot begins.

    Returns the response token ids (length <= gen_length).
    """
    device = model.device
    L = prompt_ids.shape[1]
    limit = L + gen_length
    anchors = [(L + pos, torch.tensor(ids, device=device)) for pos, ids in layout]
    slot_abs = L + call_slot_start

    def write_anchors(x: torch.Tensor) -> torch.Tensor:
        n = x.shape[1]
        for start, ids in anchors:
            if start < n:
                stop = min(start + len(ids), n)
                x[0, start:stop] = ids[: stop - start]
        return x

    x = prompt_ids.clone()
    past = None
    if L >= block_size:
        out = model.forward(input_ids=x[:, : (L // block_size) * block_size], use_cache=True,
                            update_past_key_values=True, block_size=block_size)
        past = out.past_key_values
        if L % block_size == 0:
            x = torch.cat([x, out.logits[:, -1:, :].argmax(dim=-1)], dim=1)
            x = write_anchors(x)

    finished = False
    while not finished and x.shape[1] < limit:
        pad = block_size - x.shape[1] % block_size
        x = torch.cat([x, torch.full((1, pad), mask_id, dtype=torch.long, device=device)], dim=1)
        x = write_anchors(x)
        for sb in range(block_size // small_block_size):
            s = -block_size + sb * small_block_size
            e = None if sb == block_size // small_block_size - 1 else s + small_block_size
            while True:
                mask = x[:, -block_size:] == mask_id
                if mask[:, s:e].sum() == 0:
                    break
                logits = model.forward(input_ids=x[:, -block_size:], use_cache=True,
                                       past_key_values=past, update_past_key_values=False).logits
                logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)[:, s:e]
                probs = torch.softmax(logits.float(), dim=-1)
                x1 = probs.argmax(dim=-1)
                p1 = torch.gather(probs, -1, x1.unsqueeze(-1)).squeeze(-1)
                p1 = torch.where(mask[:, s:e], p1, torch.tensor(-float("inf"), device=device))
                unmask = p1 > threshold
                unmask[0, p1.argmax(dim=-1)] = True
                unmask &= mask[:, s:e]
                x[:, -block_size:][:, s:e][unmask] = x1[unmask]
                # Stop only on an end token inside the call slot.
                offset = x.shape[1] + s  # absolute position of this sub-block's first token
                hits = ((x1 == stop_token) & unmask).nonzero()
                for _, j in hits.tolist():
                    if offset + j >= slot_abs:
                        finished = True
        if finished or x.shape[1] >= limit:
            break
        out = model.forward(input_ids=x[:, -block_size:], use_cache=True, past_key_values=past,
                            update_past_key_values=True, block_size=block_size)
        past = out.past_key_values
        x = torch.cat([x, out.logits[:, -1:, :].argmax(dim=-1)], dim=1)
        x = write_anchors(x)
    return x[0, L:limit]
