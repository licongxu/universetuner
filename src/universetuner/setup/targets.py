"""Choose which parameters any MaxText model trains."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

from universetuner.setup.paths import StorageError

Part = Literal["attention", "ffn", "block", "embedding", "norm"]
Mode = Literal["full", "lora"]

_PARTS: tuple[Part, ...] = ("attention", "ffn", "block", "embedding", "norm")
_LORA_PARTS: tuple[Part, ...] = ("attention", "ffn", "block")
_EMBEDDING = r"(token_embedder|embedder|logits_dense)"
_NORM = r"(?:rms_norm|layer_norm|pre_self_attention_norm|post_self_attention_norm|pre_ffw_norm|post_ffw_norm)"

# Kept for the Gemma tests. The value is the gemma4 line of MaxText's LoRA table.
GEMMA4_LORA_ALL = (
    "decoder/((scanned_blocks|layers_remainder)/)?layers.*/.*"
    "(self_attention/(query|key|value|out)|mlp/.*(wi_0|wi_1|wo))"
)


@dataclass(frozen=True)
class ParameterScope:
    """Full-parameter training, or LoRA on named parts or a custom module regex."""

    mode: Mode = "full"
    parts: tuple[Part, ...] = ()
    pattern: str | None = None
    lora_rank: int = 8
    lora_alpha: float = 16.0


@dataclass(frozen=True)
class ScopeSpec:
    """Regexes written into the MaxText config."""

    lora_module_path: str | None
    trainable_parameters_mask: tuple[str, ...]


def default_maxtext_root() -> Path:
    """Return the MaxText checkout this machine trains with."""
    return Path(os.path.expanduser("~/software/maxtext")).resolve()


def supported_model_names(maxtext_root: Path | None = None) -> frozenset[str]:
    """Return every model name MaxText's config schema accepts."""
    root = (maxtext_root or default_maxtext_root()).resolve()
    return _model_names(str(root / "src" / "maxtext" / "configs" / "types.py"))


def resolve_scope(
    model_name: str,
    scope: ParameterScope,
    maxtext_root: Path | None = None,
) -> ScopeSpec:
    """Turn a scope into a LoRA module regex and a full-parameter mask.

    The LoRA regex comes from MaxText's per-architecture table, so Llama,
    Qwen, Mistral, DeepSeek, Gemma, OLMo, and GPT use their own module names.
    """
    if scope.mode not in ("full", "lora"):
        raise StorageError(f"Unknown parameterization: {scope.mode}")
    parts = _checked_parts(scope.parts)
    custom = _checked_pattern(scope.pattern)
    official = _official_lora(model_name, maxtext_root)
    attention, ffn, layer = _split_official(official)
    if scope.mode == "lora":
        if scope.lora_rank < 1:
            raise StorageError("LoRA rank must be at least 1.")
        blocked = [part for part in parts if part not in _LORA_PARTS]
        if blocked and custom is None:
            raise StorageError(
                f"LoRA targets linear modules. {', '.join(blocked)} needs mode='full' "
                "or an explicit pattern= regex."
            )
        lora_patterns = {"attention": attention, "ffn": ffn, "block": official}
        patterns = [lora_patterns[part] for part in parts if part in _LORA_PARTS]
        if custom is not None:
            patterns.append(custom)
        if not patterns:
            patterns.append(official)
        return ScopeSpec(lora_module_path=_combine(patterns), trainable_parameters_mask=())
    full_patterns: dict[Part, str] = {
        "attention": attention,
        "ffn": ffn,
        "block": layer,
        "norm": f"{layer}{_NORM}",
        "embedding": _EMBEDDING,
    }
    patterns = [full_patterns[part] for part in parts]
    if custom is not None:
        patterns.append(custom)
    return ScopeSpec(lora_module_path=None, trainable_parameters_mask=tuple(patterns))


def matches(pattern: str, parameter_path: str) -> bool:
    """Return whether a parameter path is included by a scope regex."""
    return re.search(pattern, parameter_path) is not None


def _official_lora(model_name: str, maxtext_root: Path | None) -> str:
    root = (maxtext_root or default_maxtext_root()).resolve()
    table = _lora_table(str(root / "src" / "maxtext" / "configs" / "post_train" / "lora_module_path.yml"))
    return table[_family_key(model_name, table)]


def _family_key(model_name: str, table: dict[str, str]) -> str:
    keys = [key for key in table if key != "default" and _prefix_matches(model_name, key)]
    if not keys:
        return "default"
    return max(keys, key=len)


def _prefix_matches(model_name: str, key: str) -> bool:
    return model_name == key or model_name.startswith(key + "-") or model_name.startswith(key + ".")


def _split_official(pattern: str) -> tuple[str, str, str]:
    """Split one architecture regex into attention, FFN, and the whole layer."""
    top = _split_top(pattern, "|")
    attention = [piece for piece in top if _kind(piece) == "attention"]
    ffn = [piece for piece in top if _kind(piece) == "ffn"]
    if attention and ffn and len(attention) + len(ffn) == len(top):
        prefix = os.path.commonprefix(top)
        return "|".join(attention), "|".join(ffn), prefix if prefix else pattern
    for group in sorted(_groups(pattern), key=len, reverse=True):
        alternatives = _split_top(group, "|")
        attention = [piece for piece in alternatives if _kind(piece) == "attention"]
        ffn = [piece for piece in alternatives if _kind(piece) == "ffn"]
        if not attention or not ffn or len(attention) + len(ffn) != len(alternatives):
            continue
        grouped = "(" + group + ")"
        attention_pattern = pattern.replace(grouped, "(?:" + "|".join(attention) + ")", 1)
        ffn_pattern = pattern.replace(grouped, "(?:" + "|".join(ffn) + ")", 1)
        layer = pattern[: pattern.find(grouped)]
        return attention_pattern, ffn_pattern, layer if layer else pattern
    raise StorageError(f"Cannot split LoRA module regex into attention and FFN: {pattern}")


def _kind(text: str) -> str | None:
    has_attention = re.search(r"attention|Attention", text) is not None
    has_ffn = re.search(r"mlp|Mlp|shared_experts", text) is not None
    if has_attention and not has_ffn:
        return "attention"
    if has_ffn and not has_attention:
        return "ffn"
    return None


def _split_top(pattern: str, separator: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    for index, char in enumerate(pattern):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == separator and depth == 0:
            parts.append(pattern[start:index])
            start = index + 1
    parts.append(pattern[start:])
    return parts


def _groups(pattern: str) -> list[str]:
    groups: list[str] = []
    depth = 0
    start: int | None = None
    for index, char in enumerate(pattern):
        if char == "(":
            if depth == 0:
                start = index + 1
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0 and start is not None:
                groups.append(pattern[start:index])
                start = None
    return groups


def _checked_parts(parts: tuple[str, ...]) -> tuple[Part, ...]:
    chosen: list[Part] = []
    for part in parts:
        if part not in _PARTS:
            raise StorageError(
                f"Unknown transformer part {part!r}. "
                f"Use one of {', '.join(_PARTS)}, or pass pattern= for another module."
            )
        if part not in chosen:
            chosen.append(part)
    return tuple(chosen)


def _checked_pattern(pattern: str | None) -> str | None:
    if pattern is None:
        return None
    stripped = pattern.strip()
    if not stripped:
        raise StorageError("pattern is empty.")
    try:
        re.compile(stripped)
    except re.error as error:
        raise StorageError(f"pattern is not a regular expression: {error}") from error
    return stripped


def _combine(patterns: list[str]) -> str:
    if len(patterns) == 1:
        return patterns[0]
    return "|".join(f"(?:{pattern})" for pattern in patterns)


@lru_cache(maxsize=4)
def _lora_table(path: str) -> dict[str, str]:
    file = Path(path)
    if not file.is_file():
        raise StorageError(f"MaxText LoRA table is missing: {file}")
    table: dict[str, str] = {}
    for raw in file.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, value = line.split(":", 1)
        table[key.strip()] = value.strip().strip('"')
    if "default" not in table:
        raise StorageError(f"MaxText LoRA table has no default entry: {file}")
    return table


@lru_cache(maxsize=4)
def _model_names(path: str) -> frozenset[str]:
    file = Path(path)
    if not file.is_file():
        raise StorageError(f"MaxText model list is missing: {file}")
    text = file.read_text(encoding="utf-8")
    match = re.search(r"ModelName = Literal\[(.*?)\n\]", text, re.S)
    if match is None:
        raise StorageError(f"Cannot read ModelName from {file}")
    names = frozenset(re.findall(r'"([^"]+)"', match.group(1)))
    if not names:
        raise StorageError(f"ModelName in {file} is empty")
    return names
