"""Map an OpenThoughts-114k row onto MaxText SFT messages.

The default split stores a system string plus a ShareGPT conversation
(`from` / `value`). MaxText trains on a `messages` list of `role` / `content`.
"""

_ROLES = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "system": "system",
}


def format_openthoughts(example: dict) -> dict:
    """Return only the conversational column MaxText tokenizes."""
    messages = []
    system = example.get("system")
    if isinstance(system, str) and system.strip():
        messages.append({"role": "system", "content": system})

    conversations = example.get("conversations") or []
    if not isinstance(conversations, list):
        raise TypeError(
            f"Expected 'conversations' to be a list, got {type(conversations).__name__}."
        )
    for turn in conversations:
        if not isinstance(turn, dict):
            continue
        role = _ROLES.get(turn.get("from"), "user")
        value = turn.get("value") or ""
        messages.append({"role": role, "content": value})
    if not messages:
        raise ValueError("OpenThoughts row produced no messages.")
    return {"messages": messages}
