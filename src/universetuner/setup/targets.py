"""Choose which transformer parameters a Gemma or other MaxText model trains."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from universetuner.setup.paths import StorageError

Part = Literal["attention", "ffn", "block", "embedding", "norm"]
Mode = Literal["full", "lora"]

_PARTS: tuple[Part, ...] = ("attention", "ffn", "block", "embedding", "norm")
_LORA_PARTS: tuple[Part, ...] = ("attention", "ffn", "block")

# MaxText's tested Gemma 4 LoRA regex. Gemma 4 E2B uses the same module names.
GEMMA4_LORA_ALL = (
    "decoder/((scanned_blocks|layers_remainder)/)?layers.*/.*"
    "(self_attention/(query|key|value|out)|mlp/.*(wi_0|wi_1|wo))"
)
_LAYER = r"decoder/((?:scanned_blocks|layers_remainder)/)?layers.*"
_ATTENTION = _LAYER + r"/.*self_attention/(query|key|value|out)"
_FFN = _LAYER + r"/.*mlp/.*(wi_0|wi_1|wo)"
_NORM = _LAYER + r"/.*(pre_self_attention_norm|post_self_attention_norm|pre_ffw_norm|post_ffw_norm)"
_EMBEDDING = r"(token_embedder|logits_dense)"

_FULL_PARTS: dict[Part, str] = {
    "attention": _ATTENTION,
    "ffn": _FFN,
    "block": _LAYER,
    "norm": _NORM,
    "embedding": _EMBEDDING,
}
_LORA_PART_PATTERNS: dict[Part, str] = {
    "attention": _ATTENTION,
    "ffn": _FFN,
    "block": GEMMA4_LORA_ALL,
}

_FAMILY_LORA_ALL = {
    "gemma4": GEMMA4_LORA_ALL,
    "gemma3": (
        "decoder/(scanned_blocks|layers_remainder|layers)/.*"
        "(self_attention/(query|key|value|out)|mlp/(wi_0|wi_1|wo|gate|up|down))"
    ),
    "gemma2": (
        "decoder/(scanned_blocks|layers_remainder|layers)/(self_attention_local|self_attention_global)/(query|key|value|out)"
        "|decoder/(scanned_blocks|layers_remainder|layers)/(mlp_local|mlp_global)/(wi_0|wi_1|wo)"
    ),
    "default": "decoder/layers/.*(self_attention/(query|key|value|out)|mlp/(wi_0|wi_1|wo))",
}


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


def family_name(model_name: str) -> str:
    """Map a MaxText model name onto a LoRA module-path family."""
    if model_name.startswith("gemma4"):
        return "gemma4"
    if model_name.startswith("gemma3"):
        return "gemma3"
    if model_name.startswith("gemma2"):
        return "gemma2"
    return "default"


def resolve_scope(model_name: str, scope: ParameterScope) -> ScopeSpec:
    """Turn a scope into a LoRA module regex and a full-parameter mask."""
    if scope.mode not in ("full", "lora"):
        raise StorageError(f"Unknown parameterization: {scope.mode}")
    parts = _checked_parts(scope.parts)
    custom = _checked_pattern(scope.pattern)
    if scope.mode == "lora":
        if scope.lora_rank < 1:
            raise StorageError("LoRA rank must be at least 1.")
        blocked = [part for part in parts if part not in _LORA_PARTS]
        if blocked and custom is None:
            raise StorageError(
                f"LoRA targets linear modules. {', '.join(blocked)} needs mode='full' "
                "or an explicit pattern= regex."
            )
        patterns = [_LORA_PART_PATTERNS[part] for part in parts if part in _LORA_PART_PATTERNS]
        if custom is not None:
            patterns.append(custom)
        if not patterns:
            patterns.append(_FAMILY_LORA_ALL[family_name(model_name)])
        return ScopeSpec(lora_module_path=_combine(patterns), trainable_parameters_mask=())
    patterns = [_FULL_PARTS[part] for part in parts]
    if custom is not None:
        patterns.append(custom)
    return ScopeSpec(lora_module_path=None, trainable_parameters_mask=tuple(patterns))


def matches(pattern: str, parameter_path: str) -> bool:
    """Return whether a parameter path is included by a scope regex."""
    return re.search(pattern, parameter_path) is not None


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
