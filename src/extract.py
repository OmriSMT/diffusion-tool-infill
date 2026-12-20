"""The one fixed extraction rule, applied the same way to every template.

Used only for the SECOND results table. The main table uses BFCL's stock
decoder on the raw response, with no extraction.

Rule:
1. If the template has a call-slot marker and it appears in the text, keep only the
   text after its last occurrence. (Read the slot by position, never search
   the explanation text of earlier slots.)
2. Find the first "[" in what is left. If there is none, return the text
   unchanged (BFCL will fail to parse it, which counts as "no call").
3. Return from that "[" to its matching "]", counting nesting and ignoring
   brackets inside quotes. If it never closes, return to the end of the text
   (BFCL adds the missing "]").
"""
from __future__ import annotations


def extract_function_call(text: str, marker: str | None = None) -> str:
    if marker and marker in text:
        text = text.rsplit(marker, 1)[1]
    start = text.find("[")
    if start == -1:
        return text.strip()
    depth = 0
    quote = None
    i = start
    while i < len(text):
        ch = text[i]
        if quote:
            if ch == "\\":
                i += 2
                continue
            if ch == quote:
                quote = None
        elif ch in ("'", '"'):
            quote = ch
        elif ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
        i += 1
    return text[start:].strip()
