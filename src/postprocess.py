"""Turn decoded response tokens into the answer text (no torch needed)."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    from transformers import PreTrainedTokenizerBase

    from templates import AnchorPositions

END_TOKEN_NAMES = ["<|eot_id|>", "<|im_end|>", "<|endoftext|>"]


def end_token_ids(tok: PreTrainedTokenizerBase) -> set[int]:
    ids = {tok.eos_token_id, tok.pad_token_id}
    for name in END_TOKEN_NAMES:
        i = tok.convert_tokens_to_ids(name)
        if isinstance(i, int) and i != tok.unk_token_id:
            ids.add(i)
    ids.discard(None)
    return ids


def postprocess(tok: PreTrainedTokenizerBase, response_ids: torch.Tensor | list[int],
                anchor_positions: AnchorPositions, end_ids: set[int]) -> tuple[str, bool]:
    """Cut at the first end token INSIDE the call slot, drop special tokens.

    End tokens in earlier slots (template cot) are dropped, not treated as the
    end of the answer. Returns (text, hit_budget).
    """
    resp_ids = response_ids.tolist() if hasattr(response_ids, "tolist") else list(response_ids)
    # function slot is always the last anchor (hence -1). len gets us the number of tokens in that anchor.
    function_slot_start = anchor_positions[-1][0] + len(anchor_positions[-1][1]) if anchor_positions else 0
    cut = len(resp_ids)
    for j in range(function_slot_start, len(resp_ids)):
        if resp_ids[j] in end_ids:
            cut = j
            break
    hit_budget = cut == len(resp_ids)
    text = tok.decode(resp_ids[:cut], skip_special_tokens=True)
    return text.strip(), hit_budget
