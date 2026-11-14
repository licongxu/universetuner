"""Map one paper-paragraph row onto the MaxText SFT messages.

The user turn carries the notes and the previous paragraph.
The assistant turn is the human paragraph. The slop paragraph and the
thinking trace are not part of either turn.

`format_paper_paragraph_carry` keeps that paragraph and leads it with the
measurement numbers and citation strings from the notes. Some human
paragraphs drop a number that the notes still state.
"""

from __future__ import annotations

import json
import re

_NOTE_FIELDS = (
    ("task_instruction", "Task"),
    ("purpose", "Purpose"),
    ("core_claims", "Claims"),
    ("facts_and_numbers", "Numbers"),
    ("conditions_and_limitations", "Limits"),
    ("equations", "Equations"),
    ("citations", "Citations"),
)


def format_paper_paragraph(example: dict) -> dict:
    """Return the conversational column MaxText tokenizes."""
    notes = example.get("structured_notes") or {}
    if isinstance(notes, str):
        notes = json.loads(notes)
    if not isinstance(notes, dict):
        raise TypeError(f"structured_notes must be an object, got {type(notes).__name__}.")
    paragraph = example.get("paragraph")
    if not isinstance(paragraph, str) or not paragraph.strip():
        raise ValueError("Row has no paragraph to learn.")
    messages = [
        {"role": "user", "content": _user_prompt(example, notes)},
        {"role": "assistant", "content": paragraph},
    ]
    return {"messages": messages}


def _user_prompt(example: dict, notes: dict) -> str:
    lines = [
        f"Section: {_plain(example.get('section'))}",
        f"Style: {_plain(example.get('input_style'))}",
        "",
    ]
    for key, label in _NOTE_FIELDS:
        text = _plain(notes.get(key))
        if text:
            lines.append(f"{label}: {text}")
    previous = _plain(example.get("prev_context"))
    if previous:
        lines.extend(["", "Previous paragraph:", previous])
    lines.extend(["", "Write the next paragraph."])
    return "\n".join(lines)


# Same system string InferenceClient sends. Training and the held-out
# request then share the system turn.
_SYSTEM = "You are a helpful assistant."

_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_BARE_YEAR = re.compile(r"^(?:19|20)\d{2}$")
_UNIT_RE = re.compile(r"\s*(?:%|km|ka|Mpc|CL|GHz|m/s|kpc|pc|Hz|GeV|MeV|K|s−1|s-1)")


def format_paper_paragraph_carry(example: dict) -> dict:
    """Human paragraph, led by every note number and citation string."""
    formatted = format_paper_paragraph(example)
    user = formatted["messages"][0]["content"]
    paragraph = formatted["messages"][1]["content"]
    notes = example.get("structured_notes") or {}
    if isinstance(notes, str):
        notes = json.loads(notes)
    if not isinstance(notes, dict):
        raise TypeError(f"structured_notes must be an object, got {type(notes).__name__}.")
    numbers = _distinctive_numbers(notes.get("facts_and_numbers"))
    citations = _citation_strings(notes.get("citations"))
    lead = ["Carry notes:", *numbers, *citations]
    assistant = "\n".join([*lead, "", paragraph])
    return {
        "messages": [
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
    }


def _note_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(_note_text(item) for item in value)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _distinctive_numbers(facts: object) -> list[str]:
    text = _note_text(facts)
    found: list[str] = []
    for match in _NUMBER_RE.finditer(text):
        raw = match.group(0)
        after = text[match.end() : match.end() + 8]
        keep = ("." in raw) or (len(raw) >= 3) or bool(_UNIT_RE.match(after))
        if keep and not _BARE_YEAR.match(raw) and raw not in found:
            found.append(raw)
    return found


def _citation_strings(citations: object) -> list[str]:
    items = citations if isinstance(citations, list) else [citations]
    found: list[str] = []

    def add(text: str) -> None:
        cleaned = " ".join(text.split())
        if len(cleaned) >= 6 and cleaned not in found:
            found.append(cleaned)

    for item in items:
        if isinstance(item, dict):
            marker = str(item.get("marker") or "").strip()
            quote = str(item.get("source_quote") or "").strip()
        else:
            marker, quote = str(item).strip(), ""
        if marker:
            add(marker)
        for year in _YEAR_RE.findall(f"{marker} {quote}"):
            add(year)
    return found


def _plain(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        stripped = value.strip()
        if stripped == "None":
            return ""
        return stripped
    if isinstance(value, list):
        parts = [_plain(item) for item in value]
        return "\n".join(part for part in parts if part)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    return str(value).strip()
