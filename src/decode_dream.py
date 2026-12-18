"""Template Infilling decoder for Dream.  [model environment]

Uses Dream's own `diffusion_generate` and its `generation_tokens_hook_func`,
which runs before decoding and after every step. The hook writes the anchors
back in, so they are fixed from the start and never re-predicted.
See Dream's demo_token_control.py for the hook API.
"""
from __future__ import annotations
import torch
from transformers import PreTrainedModel

from src.templates import AnchorPositions


@torch.no_grad()
def generate(model: PreTrainedModel, prompt_ids: torch.Tensor, attention_mask: torch.Tensor,
             anchor_positions: AnchorPositions, gen_length: int = 256, steps: int = 256,
             alg: str = "entropy") -> torch.Tensor:
    """Returns the response token ids, shape (gen_length,)."""
    L = prompt_ids.shape[1]
    fixed = [(L + pos, torch.tensor(ids, device=prompt_ids.device)) for pos, ids in anchor_positions]

    def hook(step: int | None, x: torch.Tensor, logits: torch.Tensor | None) -> torch.Tensor:
        for start, ids in fixed:
            x[0, start : start + len(ids)] = ids
        return x

    out = model.diffusion_generate(
        prompt_ids,
        attention_mask=attention_mask,
        max_new_tokens=gen_length,
        steps=steps,
        temperature=0.0,
        alg=alg,
        alg_temp=0.0,
        output_history=False,
        return_dict_in_generate=True,
        generation_tokens_hook_func=hook,
    )
    return out.sequences[0, L:]
