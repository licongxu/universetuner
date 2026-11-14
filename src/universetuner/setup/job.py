"""Turn a local model and a dataset path into a MaxText training job."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from universetuner.setup.paths import StorageError, infer_file_format, resolve_storage
from universetuner.setup.targets import ParameterScope, ScopeSpec, resolve_scope, supported_model_names

Method = Literal["sft", "dpo", "orpo", "grpo", "gspo"]
FileFormat = Literal["json", "parquet"]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_E2B_RECIPE = _REPO_ROOT / "finetune" / "configs" / "e2b_fullft.yml"
_METHODS: tuple[Method, ...] = ("sft", "dpo", "orpo", "grpo", "gspo")
_ROLLOUT: tuple[Method, ...] = ("grpo", "gspo")
_PREFERENCE: tuple[Method, ...] = ("dpo", "orpo")
_PPO_MESSAGE = (
    "MaxText does not ship a PPO trainer. Tunix has tunix.rl.ppo.PpoLearner, "
    "and this package does not launch it. Supported methods are SFT, DPO, ORPO, GRPO, and GSPO."
)


@dataclass(frozen=True)
class LocalModel:
    """A Hugging Face model directory plus the MaxText checkpoint to train."""

    model_name: str
    hf_path: str
    checkpoint: str


@dataclass(frozen=True)
class TrainingData:
    """Annotation data. The file stays where it is; the job only points at it."""

    path: str
    file_format: FileFormat | None = None
    text_column: str = "messages"
    prompt_column: str = "prompt"
    answer_column: str = "answer"
    chosen_column: str = "chosen"
    rejected_column: str = "rejected"
    formatting_func: str | None = None


@dataclass(frozen=True)
class RunPlan:
    """Files and the command that launch one MaxText run."""

    method: Method
    output_dir: str
    config_text: str
    command: tuple[str, ...]
    env: dict[str, str]
    notes: tuple[str, ...]
    processor_text: str | None = None

    def write(self, *, allowed_roots: tuple[str, ...] = ("/mnt/data",)) -> Path:
        """Write the config under output_dir and return that directory."""
        resolve_storage(self.output_dir, kind="output", allowed_roots=allowed_roots)
        directory = Path(self.output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"{self.method}.yml").write_text(self.config_text, encoding="utf-8")
        if self.processor_text is not None:
            (directory / "process_data.py").write_text(self.processor_text, encoding="utf-8")
        return directory


def plan_sft(
    model: LocalModel,
    data: TrainingData,
    output_dir: str,
    *,
    scope: ParameterScope | None = None,
    run_name: str | None = None,
    steps: int = 100,
    max_target_length: int = 1024,
    maxtext_root: str | None = None,
    allowed_roots: tuple[str, ...] = ("/mnt/data",),
) -> RunPlan:
    """Plan supervised fine-tuning. JSONL and parquet may be local or gs://."""
    return _plan(
        "sft",
        model,
        data,
        output_dir,
        scope=scope,
        run_name=run_name,
        steps=steps,
        max_target_length=max_target_length,
        maxtext_root=maxtext_root,
        allowed_roots=allowed_roots,
    )


def plan_dpo(
    model: LocalModel,
    data: TrainingData,
    output_dir: str,
    *,
    scope: ParameterScope | None = None,
    run_name: str | None = None,
    steps: int = 100,
    max_target_length: int = 1024,
    maxtext_root: str | None = None,
    allowed_roots: tuple[str, ...] = ("/mnt/data",),
) -> RunPlan:
    """Plan DPO on chosen/rejected pairs."""
    return _plan(
        "dpo",
        model,
        data,
        output_dir,
        scope=scope,
        run_name=run_name,
        steps=steps,
        max_target_length=max_target_length,
        maxtext_root=maxtext_root,
        allowed_roots=allowed_roots,
    )


def plan_orpo(
    model: LocalModel,
    data: TrainingData,
    output_dir: str,
    *,
    scope: ParameterScope | None = None,
    run_name: str | None = None,
    steps: int = 100,
    max_target_length: int = 1024,
    maxtext_root: str | None = None,
    allowed_roots: tuple[str, ...] = ("/mnt/data",),
) -> RunPlan:
    """Plan ORPO. It uses the DPO trainer with dpo.algo set to orpo."""
    return _plan(
        "orpo",
        model,
        data,
        output_dir,
        scope=scope,
        run_name=run_name,
        steps=steps,
        max_target_length=max_target_length,
        maxtext_root=maxtext_root,
        allowed_roots=allowed_roots,
    )


def plan_grpo(
    model: LocalModel,
    data: TrainingData,
    output_dir: str,
    *,
    scope: ParameterScope | None = None,
    run_name: str | None = None,
    steps: int = 100,
    max_target_length: int = 1024,
    maxtext_root: str | None = None,
    allowed_roots: tuple[str, ...] = ("/mnt/data",),
) -> RunPlan:
    """Plan GRPO. MaxText loads hf_train_files for RL as parquet only."""
    return _plan(
        "grpo",
        model,
        data,
        output_dir,
        scope=scope,
        run_name=run_name,
        steps=steps,
        max_target_length=max_target_length,
        maxtext_root=maxtext_root,
        allowed_roots=allowed_roots,
    )


def plan_gspo(
    model: LocalModel,
    data: TrainingData,
    output_dir: str,
    *,
    scope: ParameterScope | None = None,
    run_name: str | None = None,
    steps: int = 100,
    max_target_length: int = 1024,
    maxtext_root: str | None = None,
    allowed_roots: tuple[str, ...] = ("/mnt/data",),
) -> RunPlan:
    """Plan GSPO-token. It uses the same trainer as GRPO."""
    return _plan(
        "gspo",
        model,
        data,
        output_dir,
        scope=scope,
        run_name=run_name,
        steps=steps,
        max_target_length=max_target_length,
        maxtext_root=maxtext_root,
        allowed_roots=allowed_roots,
    )


def plan_ppo(*_args: object, **_kwargs: object) -> RunPlan:
    """PPO is implemented in Tunix and is not launched by MaxText."""
    raise StorageError(_PPO_MESSAGE)


def _plan(
    method: Method,
    model: LocalModel,
    data: TrainingData,
    output_dir: str,
    *,
    scope: ParameterScope | None,
    run_name: str | None,
    steps: int,
    max_target_length: int,
    maxtext_root: str | None,
    allowed_roots: tuple[str, ...],
) -> RunPlan:
    if method not in _METHODS:
        raise StorageError(f"Unhandled training method: {method}")
    if steps < 1:
        raise StorageError("steps must be at least 1.")
    if max_target_length < 1:
        raise StorageError("max_target_length must be at least 1.")
    file_format = infer_file_format(data.path, data.file_format)
    if method in _ROLLOUT and file_format != "parquet":
        raise StorageError(
            f"{method.upper()} reads hf_train_files as parquet. Put the annotations in a parquet file "
            "on GCS or /mnt/data, or use SFT for jsonl."
        )
    chosen_scope = scope or ParameterScope()
    root = Path(maxtext_root or os.path.expanduser("~/software/maxtext")).resolve()
    _require_known_model(model.model_name, root)
    scope_spec = resolve_scope(model.model_name, chosen_scope, root)
    checked_output = resolve_storage(output_dir, kind="output", allowed_roots=allowed_roots)
    checked_data = resolve_storage(data.path, kind="data", allowed_roots=allowed_roots)
    checked_model = resolve_storage(model.hf_path, kind="model", allowed_roots=allowed_roots)
    checked_checkpoint = resolve_storage(model.checkpoint, kind="model", allowed_roots=allowed_roots)
    name = run_name or f"{model.model_name}-{method}"
    config_path = str(Path(checked_output) / f"{method}.yml")
    processor_path = str(Path(checked_output) / "process_data.py")
    processor_text = (
        _rollout_processor(data.prompt_column, data.answer_column) if method in _ROLLOUT else None
    )
    config_text = _render_config(
        method,
        model_name=model.model_name,
        hf_path=checked_model,
        checkpoint=checked_checkpoint,
        data_path=checked_data,
        file_format=file_format,
        data=data,
        output_dir=checked_output,
        run_name=name,
        steps=steps,
        max_target_length=max_target_length,
        processor_path=processor_path if processor_text is not None else None,
        maxtext_root=root,
        scope=chosen_scope,
        scope_spec=scope_spec,
    )
    return RunPlan(
        method=method,
        output_dir=checked_output,
        config_text=config_text,
        processor_text=processor_text,
        command=_command(method, config_path),
        env={"PYTHONPATH": f"{root / 'src'}{os.pathsep}{_REPO_ROOT}"},
        notes=_notes(method, checked_data, chosen_scope, scope_spec),
    )


def _command(method: Method, config_path: str) -> tuple[str, ...]:
    if method == "sft":
        module = "maxtext.trainers.post_train.sft.train_sft"
    elif method in _PREFERENCE:
        module = "maxtext.trainers.post_train.dpo.train_dpo"
    elif method in _ROLLOUT:
        module = "maxtext.trainers.post_train.rl.train_rl"
    else:
        raise StorageError(f"Unhandled training method: {method}")
    return (sys.executable, "-m", module, config_path)


def _notes(method: Method, data_path: str, scope: ParameterScope, spec: ScopeSpec) -> tuple[str, ...]:
    shared = (
        f"Training reads {data_path} in place. This job does not copy it.",
        "Checkpoints and this config stay under the output directory on the allowed root.",
        _scope_note(scope, spec),
    )
    if method == "sft":
        return shared + ("SFT uses Hugging Face streaming, so a gs:// jsonl is not downloaded first.",)
    if method in _PREFERENCE:
        return shared + ("Preference training reads chosen and rejected responses.",)
    if method in _ROLLOUT:
        algo = "GRPO" if method == "grpo" else "GSPO-token"
        return shared + (
            f"{algo} uses the built-in math rewards unless you edit the generated config.",
            "The inherited MaxText rl.yml expects multiple chips and Pathways.",
        )
    raise StorageError(f"Unhandled training method: {method}")


def _scope_note(scope: ParameterScope, spec: ScopeSpec) -> str:
    if scope.mode == "lora":
        return f"LoRA rank {scope.lora_rank} matches {spec.lora_module_path}."
    if spec.trainable_parameters_mask:
        target = ", ".join(scope.parts) if scope.parts else "the custom pattern"
        return f"Full-parameter updates are limited to {target}."
    return "Full-parameter update. Every parameter is trainable."


def _render_config(
    method: Method,
    *,
    model_name: str,
    hf_path: str,
    checkpoint: str,
    data_path: str,
    file_format: FileFormat,
    data: TrainingData,
    output_dir: str,
    run_name: str,
    steps: int,
    max_target_length: int,
    processor_path: str | None,
    maxtext_root: Path,
    scope: ParameterScope,
    scope_spec: ScopeSpec,
) -> str:
    lines = [
        f"base_config: {_yaml(str(_base_config(method, model_name, maxtext_root)))}",
        f"run_name: {_yaml(run_name)}",
        f"model_name: {_yaml(model_name)}",
        f"tokenizer_path: {_yaml(hf_path)}",
        f"load_parameters_path: {_yaml(checkpoint)}",
        f"base_output_directory: {_yaml(output_dir)}",
        f"max_target_length: {max_target_length}",
        "per_device_batch_size: 1",
        "enable_checkpointing: true",
        *_gemma_small_lines(model_name),
        *_scope_lines(scope, scope_spec),
    ]
    if method == "sft":
        lines.extend(
            [
                "dataset_type: hf",
                "use_sft: true",
                "sft_train_on_completion_only: true",
                f"hf_path: {_yaml(file_format)}",
                f"hf_train_files: {_yaml(data_path)}",
                "train_split: train",
                f"train_data_columns: [{_yaml(data.text_column)}]",
                f"metrics_file: {_yaml(str(Path(output_dir) / run_name / 'metrics.jsonl'))}",
                f"steps: {steps}",
                "eval_interval: -1",
            ]
        )
        if data.formatting_func:
            lines.append(f"formatting_func_path: {_yaml(data.formatting_func)}")
    elif method in _PREFERENCE:
        lines.extend(
            [
                "dataset_type: hf",
                "use_sft: false",
                "use_dpo: true",
                "packing: false",
                "dpo:",
                f"  algo: {_yaml(method)}",
                f"hf_path: {_yaml(file_format)}",
                f"hf_train_files: {_yaml(data_path)}",
                "train_split: train",
                f"train_data_columns: [{_yaml(data.chosen_column)}, {_yaml(data.rejected_column)}]",
                f"eval_data_columns: [{_yaml(data.chosen_column)}, {_yaml(data.rejected_column)}]",
                f"steps: {steps}",
                "eval_interval: -1",
            ]
        )
    elif method in _ROLLOUT:
        if processor_path is None:
            raise StorageError(f"{method.upper()} requires a dataset processor.")
        loss_algo = "grpo" if method == "grpo" else "gspo-token"
        lines.extend(
            [
                "use_sft: false",
                f"hf_train_files: {_yaml(data_path)}",
                "dataset_name: local",
                "eval_dataset_name: local",
                "train_split: train",
                "train_fraction: 1.0",
                f"dataset_processor_path: {_yaml(processor_path)}",
                f"num_batches: {steps}",
                "max_prefill_predict_length: 256",
                "rl:",
                f"  loss_algo: {_yaml(loss_algo)}",
            ]
        )
    else:
        raise StorageError(f"Unhandled training method: {method}")
    return "\n".join(lines) + "\n"


def _require_known_model(model_name: str, maxtext_root: Path) -> None:
    names = supported_model_names(maxtext_root)
    if model_name not in names:
        raise StorageError(
            f"Unknown MaxText model {model_name!r}. The planner covers all {len(names)} names MaxText can train."
        )


def _base_config(method: Method, model_name: str, maxtext_root: Path) -> Path:
    if model_name == "gemma4-e2b" and method not in _ROLLOUT:
        if not _E2B_RECIPE.is_file():
            raise StorageError(f"Gemma E2B recipe is missing: {_E2B_RECIPE}")
        return _E2B_RECIPE
    filename = {
        "sft": "sft.yml",
        "dpo": "dpo.yml",
        "orpo": "dpo.yml",
        "grpo": "rl.yml",
        "gspo": "rl.yml",
    }[method]
    base = maxtext_root / "src" / "maxtext" / "configs" / "post_train" / filename
    if not base.is_file():
        raise StorageError(f"MaxText config is missing: {base}")
    return base


def _gemma_small_lines(model_name: str) -> list[str]:
    if model_name not in ("gemma4-e2b", "gemma4-e4b"):
        return []
    return ["scan_layers: false", "use_multimodal: false", "remat_policy: full"]


def _scope_lines(scope: ParameterScope, spec: ScopeSpec) -> list[str]:
    if spec.lora_module_path is None:
        lines = ["lora:", "  enable_lora: false"]
    else:
        lines = [
            "lora:",
            "  enable_lora: true",
            f"  lora_rank: {scope.lora_rank}",
            f"  lora_alpha: {_number(scope.lora_alpha)}",
            f"  lora_module_path: {_yaml(spec.lora_module_path)}",
        ]
    if spec.trainable_parameters_mask:
        rendered = ", ".join(_yaml(pattern) for pattern in spec.trainable_parameters_mask)
        lines.append(f"trainable_parameters_mask: [{rendered}]")
    return lines


def _rollout_processor(prompt_column: str, answer_column: str) -> str:
    """Map one row onto the prompt and answer fields train_rl expects."""
    prompt = json.dumps(prompt_column)
    answer = json.dumps(answer_column)
    return f'''"""Map a parquet row onto the fields MaxText GRPO rewards read."""

import json


def process_data(dataset_name, model_tokenizer, template_config, tmvp_config, row):
    del dataset_name, template_config, tmvp_config
    question = str(row[{prompt}])
    answer = str(row[{answer}])
    messages = [{{"role": "user", "content": question}}]
    prompts = model_tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    return {{
        "prompts": prompts,
        "question": question,
        "answer": json.dumps([answer]),
    }}
'''


def _yaml(value: str) -> str:
    return json.dumps(value)


def _number(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return repr(float(value))
