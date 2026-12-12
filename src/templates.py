"""Answer templates and their token layout.

A template is a list of fixed anchor strings with masked slots between them.
Anchors are written into the response area before decoding and are never
re-masked (Template Infilling, Lee et al., ACL 2026).

The function-call slot is always LAST and gets every token left in the budget,
so a short call leaves a tail that the model fills with end-of-text tokens.
There is no closing "]" anchor: BFCL's decoder adds a missing "]" itself.
"""

# Each template: list of anchor strings. Between anchor i and anchor i+1 there is a
# slot of `slot_len` masked tokens; after the last anchor, the call slot takes
# the rest of the budget.
TEMPLATES = {
    # Official empty-response baseline: nothing is pre-filled.
    "none": [],
    # bracket: bracket only.
    "bracket": ["["],
    # label: labelled call slot.
    "label": ["Function calls: ["],
    # cot: first-person step-by-step reasoning in the model's own voice (TI style).
    # No function or parameter names are given.
    "cot": [
        "Let me check the request against the listed functions.\nThe request asks me to do:",
        "\nThe listed functions that fit are:",
        "\nThe values the request gives me are:",
        "\nSo the function calls are: [",
    ],
}

# Text that marks the start of the call slot, used by the extraction rule.
# None means "the call slot starts at the beginning of the response".
CALL_SLOT_MARKER = {
    "none": None,
    "bracket": None,
    "label": "Function calls:",
    "cot": "So the function calls are:",
}


def build_layout(tokenizer, template, gen_length, slot_len=24):
    """Return [(position, token_ids)] for the anchors of `template`.

    Positions count tokens from the start of the response. Anchors are packed
    left to right: anchor, `slot_len` masks, anchor, ..., last anchor, then the
    call slot runs to `gen_length`.
    """
    anchors = TEMPLATES[template]
    layout = []
    pos = 0
    for i, text in enumerate(anchors):
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        layout.append((pos, list(ids)))
        pos += len(ids)
        if i < len(anchors) - 1:
            pos += slot_len
    if pos >= gen_length:
        raise ValueError(
            f"Template {template!r} needs {pos} tokens before the call slot, "
            f"but gen_length is {gen_length}."
        )
    return layout


def call_slot_tokens(tokenizer, template, gen_length, slot_len=24):
    """How many tokens the call slot gets under this layout."""
    layout = build_layout(tokenizer, template, gen_length, slot_len)
    if not layout:
        return gen_length
    last_pos, last_ids = layout[-1]
    return gen_length - (last_pos + len(last_ids))
