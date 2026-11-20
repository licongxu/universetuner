"""Prepare Qwen3.5-4B-Base for the patched MaxText checkout and for vLLM."""

from collections import defaultdict
import json
from pathlib import Path
import pprint
import shutil
import subprocess

import yaml

MODEL_NAME = "qwen3.5-4b-base"
HF_ID = "Qwen/Qwen3.5-4B-Base"
TEXT_ARCHITECTURE = "Qwen3_5ForCausalLM"
DENSE_PATCH = Path(__file__).resolve().parents[3] / "finetune/patches/maxtext-dense-qwen35.patch"
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")
_REGISTRIES = (
    "configs/types.py",
    "checkpoint_conversion/utils/hf_shape.py",
    "checkpoint_conversion/utils/param_mapping.py",
    "checkpoint_conversion/utils/hf_model_configs.py",
    "utils/globals.py",
)


def prepare_maxtext(source: Path, model: Path, target: Path) -> None:
    """Add a dense 4B profile to an isolated copy of the existing patched source."""
    config = json.loads((model / "config.json").read_text())
    text = config["text_config"]
    seed_name = "qwen3.5-9b"
    source_src = source / "src"
    if not text["tie_word_embeddings"] or text["hidden_size"] != 2560:
        raise ValueError("Expected the tied Qwen3.5-4B-Base checkpoint")
    temporary = target.with_name(f"{target.name}.preparing")
    if target.exists() or temporary.exists():
        raise FileExistsError(f"MaxText target or preparation directory already exists: {target}")
    shutil.copytree(source_src, temporary / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    maxtext = temporary / "src/maxtext"
    seed_profile = maxtext / "configs/models" / f"{seed_name}.yml"
    if not seed_profile.is_file():
        subprocess.run(
            ["git", "apply", "--whitespace=nowarn", str(DENSE_PATCH)],
            cwd=temporary, check=True,
        )
    profile = yaml.safe_load(seed_profile.read_text())
    profile.update(
        base_emb_dim=text["hidden_size"], base_mlp_dim=text["intermediate_size"],
        base_num_decoder_layers=text["num_hidden_layers"], vocab_size=text["vocab_size"],
        base_num_query_heads=text["num_attention_heads"], base_num_kv_heads=text["num_key_value_heads"],
        logits_via_embedding=True, normalize_embedding_logits=False,
    )
    for relative in _REGISTRIES:
        file = maxtext / relative
        lines = file.read_text().splitlines(keepends=True)
        entries = []
        for line in lines:
            if f'"{seed_name}"' in line:
                entries.append(
                    line.replace(f'"{seed_name}"', f'"{MODEL_NAME}"')
                    .replace('"local/ornith-1.5-9b"', f'"{HF_ID}"')
                    .replace("qwen3_5_9b_config", "qwen3_5_4b_base_config")
                )
            entries.append(line)
        if len(lines) == len(entries):
            raise ValueError(f"Dense Qwen registration not found in {relative}")
        result = "".join(entries)
        if relative.endswith("/hf_model_configs.py"):
            marker = "qwen3_5_9b_config = _DictConfig(_ornith_9b_payload())\n"
            if result.count(marker) != 1:
                raise ValueError("Unsupported MaxText HF config registry")
            result = result.replace(
                marker, marker + f"qwen3_5_4b_base_config = _DictConfig({pprint.pformat(config)})\n",
            )
        file.write_text(result)
    (maxtext / "configs/models" / f"{MODEL_NAME}.yml").write_text(yaml.safe_dump(profile))
    temporary.replace(target)


def make_text_model(model: Path, output: Path) -> None:
    """Keep the original language tensors and save a vLLM causal-LM snapshot."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    index_name = "model.safetensors.index.json"
    index = json.loads((model / index_name).read_text())["weight_map"]
    text_weights = {key: shard for key, shard in index.items() if key.startswith("model.language_model.")}
    if not text_weights:
        raise ValueError("Expected Qwen3.5 language weights")
    temporary = output.with_name(f"{output.name}.preparing")
    if output.exists() or temporary.exists():
        raise FileExistsError(f"Output or preparation directory already exists: {output}")
    temporary.mkdir(parents=True)
    config = json.loads((model / "config.json").read_text())
    config["architectures"] = [TEXT_ARCHITECTURE]
    (temporary / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    for name in TOKENIZER_FILES:
        shutil.copyfile(model / name, temporary / name)
    for name in ("README.md", "LICENSE"):
        if (model / name).is_file():
            shutil.copyfile(model / name, temporary / name)
    by_shard = defaultdict(list)
    for key, shard in text_weights.items():
        by_shard[shard].append(key)
    for shard, keys in by_shard.items():
        with safe_open(model / shard, framework="pt", device="cpu") as src:
            save_file({key: src.get_tensor(key) for key in keys}, temporary / shard, metadata={"format": "pt"})
    (temporary / index_name).write_text(json.dumps({"weight_map": text_weights}, indent=2) + "\n")
    temporary.replace(output)
