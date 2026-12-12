"""Template Infilling decoder for LLaDA.  [model environment]

Standard LLaDA low-confidence remasking (Nie et al., 2025), with template
anchors written into the response before decoding. Anchor positions are not
masked, so they are never re-predicted. Greedy (temperature 0), no CFG,
no Dynamic Segment Allocation.

block_length == gen_length (default) fills the whole response at once, as TI
does. A smaller block_length gives semi-autoregressive block decoding.
"""
from __future__ import annotations
import torch
import torch.nn.functional as F
from transformers import PreTrainedModel

from templates import AnchorPositions


LLADA_MASK_ID = 126336


def _num_transfer_tokens(mask_index: torch.Tensor, steps: int) -> torch.Tensor:
    mask_num = mask_index.sum(dim=1, keepdim=True)
    base = mask_num // steps
    remainder = mask_num % steps
    out = torch.zeros(mask_num.size(0), steps, device=mask_index.device, dtype=torch.int64) + base
    for i in range(mask_num.size(0)):
        out[i, : remainder[i]] += 1
    return out


@torch.no_grad()
def generate(model: PreTrainedModel, prompt_ids: torch.Tensor, anchor_positions: AnchorPositions,
             gen_length: int = 256, steps: int = 256, block_length: int | None = None,
             mask_id: int = LLADA_MASK_ID) -> torch.Tensor:
    """prompt_ids: (1, L) tensor. anchor_positions: [(pos, token_ids)] from templates.place_anchors_in_prompt.

    Returns the response token ids, shape (gen_length,).
    """
    block_length = block_length or gen_length
    assert gen_length % block_length == 0, "gen_length must be a multiple of block_length"
    num_blocks = gen_length // block_length
    assert steps % num_blocks == 0, "steps must be a multiple of the number of blocks"
    steps_per_block = steps // num_blocks

    L = prompt_ids.shape[1]
    x = torch.full((1, L + gen_length), mask_id, dtype=torch.long, device=model.device)
    x[:, :L] = prompt_ids
    for pos, ids in anchor_positions:
        x[0, L + pos : L + pos + len(ids)] = torch.tensor(ids, device=model.device)

    for b in range(num_blocks):
        start, end = L + b * block_length, L + (b + 1) * block_length
        block_mask = x[:, start:end] == mask_id
        if block_mask.sum() == 0:
            continue
        schedule = _num_transfer_tokens(block_mask, steps_per_block)
        for s in range(steps_per_block):
            mask_index = x == mask_id
            if mask_index.sum() == 0:
                break
            logits = model(x).logits
            x0 = torch.argmax(logits, dim=-1)
            p = F.softmax(logits.to(torch.float64), dim=-1)
            conf = torch.gather(p, -1, x0.unsqueeze(-1)).squeeze(-1)
            conf[:, end:] = -float("inf")  # only the current block may be unmasked
            x0 = torch.where(mask_index, x0, x)
            conf = torch.where(mask_index, conf, torch.tensor(-float("inf"), device=x.device, dtype=conf.dtype))
            k = int(min(schedule[0, s].item(), mask_index[0, :end].sum().item()))
            if k > 0:
                _, idx = torch.topk(conf[0], k=k)
                x[0, idx] = x0[0, idx]
    return x[0, L:]
