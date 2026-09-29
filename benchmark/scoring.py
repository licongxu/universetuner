"""Answer extraction for multiple-choice replies."""

import re

_ANSWER_LINE = re.compile(r"Answer:\s*([ABCD])\b", re.IGNORECASE)
_TRAILING_LETTER = re.compile(r"\b([ABCD])\b", re.IGNORECASE)


def extract_letter(text: str | None) -> str | None:
    """Return the last explicit `Answer: X`, otherwise the last A–D near the end."""
    matches = _ANSWER_LINE.findall(text or "")
    if matches:
        return matches[-1].upper()
    tail = _TRAILING_LETTER.findall((text or "")[-200:])
    if tail:
        return tail[-1].upper()
    return None
