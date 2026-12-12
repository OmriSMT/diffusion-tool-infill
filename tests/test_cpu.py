"""CPU-only checks: template layout, post-processing, extraction.

Run:  python tests/test_cpu.py   (no torch, no model, no BFCL needed)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from extract import extract_call
from postprocess import postprocess
from templates import TEMPLATES, CALL_SLOT_MARKER, place_anchors_in_prompt, function_call_slot_tokens

EOS = 0


class CharTokenizer:
    """One token per character; id 0 is the end token."""
    eos_token_id = EOS
    pad_token_id = EOS
    unk_token_id = -1

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids if not (skip_special_tokens and i == EOS))


tok = CharTokenizer()


def test_layout():
    assert place_anchors_in_prompt(tok, "none", 256) == []
    assert place_anchors_in_prompt(tok, "bracket", 256) == [(0, [ord("[")])]
    lay = place_anchors_in_prompt(tok, "cot", 256, slot_len=10)
    # anchors are packed: anchor, 10 masks, anchor, ...
    pos = 0
    for (p, ids), text in zip(lay, TEMPLATES["cot"]):
        assert p == pos and len(ids) == len(text)
        pos += len(ids) + 10
    assert function_call_slot_tokens(tok, "cot", 256, 10) == 256 - (lay[-1][0] + len(lay[-1][1]))
    try:
        place_anchors_in_prompt(tok, "cot", 50, slot_len=10)
        raise AssertionError("should not fit")
    except ValueError:
        pass


def test_postprocess():
    lay = place_anchors_in_prompt(tok, "label", 40)
    slot = len(TEMPLATES["label"][0])
    ids = tok(TEMPLATES["label"][0])["input_ids"] + tok("f(a=1)]")["input_ids"]
    ids += [EOS] * (40 - len(ids))
    text, hit = postprocess(tok, ids, lay, {EOS})
    assert text == "Function calls: [f(a=1)]" and not hit
    # no end token in the call slot -> hit_budget
    full = tok(TEMPLATES["label"][0])["input_ids"] + [ord("x")] * (40 - slot)
    assert postprocess(tok, full, lay, {EOS})[1]
    # end token in an EARLIER slot of cot is dropped, not treated as the end
    lay_c = place_anchors_in_prompt(tok, "cot", 300, slot_len=5)
    ids = []
    for i, (p, a) in enumerate(lay_c):
        ids = ids + [EOS] * (p - len(ids)) + a
    ids += tok("g()]")["input_ids"]
    ids += [EOS] * (300 - len(ids))
    text, hit = postprocess(tok, ids, lay_c, {EOS})
    assert text.endswith("So the function calls are: [g()]") and not hit


def test_extract():
    assert extract_call("[f(a=1)]") == "[f(a=1)]"
    assert extract_call("junk [f(a=[1,2]), g(b='x]')] tail") == "[f(a=[1,2]), g(b='x]')]"
    assert extract_call("[f(a=1") == "[f(a=1"
    assert extract_call("No function fits.") == "No function fits."
    m = CALL_SLOT_MARKER["cot"]
    c = ("Let me check ... do: get weather [maybe]\nThe listed functions that fit are: none\n"
         "The values the request gives me are: none\nSo the function calls are: []")
    assert extract_call(c, m) == "[]"  # the earlier "[maybe]" is never picked
    assert extract_call("Function calls: [h()]", CALL_SLOT_MARKER["label"]) == "[h()]"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
