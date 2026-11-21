"""QFT split isolation, TPU mesh configuration and OPSD token alignment."""

import json

import numpy as np
import pytest

from universetuner.qft.__main__ import parser
from universetuner.qft.data import code_block, prepare_data, process_data
from universetuner.qft.train import make_config


def test_qft_split_and_rollout_metadata(tmp_path):
    import pyarrow.parquet as parquet

    from universetuner.qft.data import DIRECTORIES

    for directory in DIRECTORIES.values():
        for split, problem_id in (("train", "p1"), ("val", "p2")):
            path = tmp_path / directory / split
            path.mkdir(parents=True)
            details = {
                "Problem Statement": "Compute x squared.",
                "Answer Requirements": "Return a scalar.",
                "Solution": "Privileged derivation.",
                "Answer": "Privileged answer.",
                "Code": "```python\ndef square(x):\n    return x * x\n```",
                "test": {"function_name": "square", "test_cases": [{"output": 987}]},
            }
            (path / f"{problem_id}.json").write_text(json.dumps({
                "problem_id": problem_id, "problem_details": details,
            }))

    output = tmp_path / "prepared"
    assert prepare_data(tmp_path, output) == {"train": 3, "validation": 3}
    train = parquet.read_table(output / "train.parquet").to_pylist()
    evaluation = parquet.read_table(output / "validation.parquet").to_pylist()
    assert {row["key"] for row in train} == {"easy/p1", "medium/p1", "hard/p1"}
    assert not ({row["key"] for row in train} & {row["key"] for row in evaluation})

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return messages[0]["content"]

    inputs = process_data("local", Tokenizer(), None, None, train[0])
    assert "def square(x)" in inputs["prompts"]
    assert "Privileged" not in inputs["prompts"]
    assert "987" not in inputs["prompts"]
    assert inputs["verifier"] == train[0]["verifier"]
    assert code_block(r"\begin{python}print(1)\end{python}") == "print(1)"


@pytest.mark.parametrize("method", ["grpo", "opsd"])
def test_qft_multi_chip_config(method, tmp_path):
    args = parser().parse_args([method, "--name", "test", "--batch-size", "2"])
    config = make_config(args, 8, tmp_path / "train.parquet")
    assert config["ici_tensor_parallelism"] == config["rollout_tensor_parallelism"] == 4
    assert config["ici_fsdp_parallelism"] == config["rollout_data_parallelism"] == 2
    assert config["vllm_hf_overrides"]["architectures"] == ["MaxTextForCausalLM"]
    assert not config["num_test_batches"]
    assert "lora" not in config
    assert not config["load_checkpoint_only_once"]
    assert config["rl"]["grpo_beta"] == (0.04 if method == "grpo" else 0.0)
    assert bool(config["reward_functions"]) == (method == "grpo")


def test_cloud_checkpoint_default_and_local_override(tmp_path, monkeypatch):
    from universetuner.qft.archive import DEFAULT_ARCHIVE

    monkeypatch.delenv("QFT_ARCHIVE", raising=False)
    cli = parser()
    common = ["grpo", "--name", "test", "--output", str(tmp_path)]
    assert make_config(cli.parse_args(common), 2, tmp_path)["base_output_directory"] == DEFAULT_ARCHIVE
    assert make_config(cli.parse_args([*common, "--local-only"]), 2, tmp_path)["base_output_directory"] == str(tmp_path)


def test_rollout_perplexity_uses_token_logprobs(tmp_path):
    from types import SimpleNamespace

    from universetuner.qft.archive import ExperimentMetrics, RunArchive

    metrics = ExperimentMetrics(RunArchive(tmp_path, None, {}), policy_objective=True)
    metrics.log_rollout(SimpleNamespace(tokens=[[1, 2], [3]], logprobs=[[-1.0, -2.0], [-3.0]]), "train", 0)
    metrics.log("actor", "perplexity", 1.0, "train", 1)
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [(row["source"], row["metric"]) for row in rows] == [
        ("rollout", "completion_tokens"), ("rollout", "completion_nll"),
        ("rollout", "perplexity"), ("actor", "exp_objective"),
    ]
    assert [row["value"] for row in rows] == pytest.approx([3, 2, np.exp(2), 1])


def test_opsd_preserves_sampled_eos_even_when_it_is_padding():
    from universetuner.qft.opsd import make_batch

    batch = make_batch([[4, 5]], [[7, 4, 5]], [[21, 0]], 4, 4, 0)
    np.testing.assert_array_equal(batch.student, [[0, 0, 4, 5]])
    np.testing.assert_array_equal(batch.teacher, [[0, 7, 4, 5]])
    np.testing.assert_array_equal(batch.completion, [[21, 0, 0, 0]])
    np.testing.assert_array_equal(batch.mask, [[True, True, False, False]])


@pytest.mark.parametrize("objective", ["jsd", "sampled"])
def test_opsd_only_updates_student_context(objective):
    from flax import nnx
    import jax.numpy as jnp

    from universetuner.qft.opsd import PolicyBatch, distillation_loss, make_batch, teacher_targets

    class TinyModel(nnx.Module):
        def __init__(self):
            self.weights = nnx.Param(jnp.arange(16, dtype=jnp.float32).reshape(4, 4) * 0.01)
            self.weights[...] = self.weights[...] + jnp.eye(4)

        def __call__(self, tokens, **kwargs):
            return self.weights[jnp.cumsum(tokens, axis=1) % 4], None

    model = TinyModel()
    batch = make_batch([[1]], [[2]], [[3]], 2, 2, 0)

    def loss(policy):
        target = teacher_targets(policy, batch, pad_id=0, objective=objective, temperature=1.0)
        inputs = PolicyBatch(batch.student, batch.completion, batch.mask, target)
        value, _ = distillation_loss(
            policy, inputs, pad_id=0, objective=objective, temperature=1.0,
        )
        return value

    value, grads = nnx.value_and_grad(loss)(model)
    assert np.isfinite(value)
    assert np.any(np.asarray(grads.weights[1]) != 0)
    np.testing.assert_array_equal(grads.weights[2], np.zeros(4))


def test_qft_sft_data_and_recipe_resolution(tmp_path, monkeypatch):
    import gzip
    from pathlib import Path
    import yaml

    from universetuner.qft.sft import resolve_sft_config
    from universetuner.qft.sft_data import build_sft_data

    for split, pid in (("train", "p1"), ("val", "p2")):
        folder = tmp_path / "qft_easy_single_step" / split
        folder.mkdir(parents=True)
        (folder / f"{pid}.json").write_text(json.dumps({"problem_id": pid}))

    sft_dir = tmp_path / "sft/qwen3-30b/easy"
    sft_dir.mkdir(parents=True)
    with gzip.open(sft_dir / "train.jsonl.gz", "wt") as handle:
        handle.write(json.dumps({
            "problem_id": "p1", "difficulty": "easy", "model": "Qwen/Qwen3-30B-A3B", "attempt_number": 1,
            "conversations": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "short"}],
        }) + "\n")
        handle.write(json.dumps({
            "problem_id": "p1", "difficulty": "easy", "model": "Qwen/Qwen3-30B-A3B", "attempt_number": 2,
            "conversations": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "x " * 40}],
        }) + "\n")
    with gzip.open(sft_dir / "validation.jsonl.gz", "wt") as handle:
        handle.write(json.dumps({
            "problem_id": "p2", "difficulty": "easy", "model": "Qwen/Qwen3-30B-A3B", "attempt_number": 1,
            "conversations": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "val"}],
        }) + "\n")

    class FakeTokenizer:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
            text = " ".join(f"{m['role']}:{m['content']}" for m in messages)
            return f"{text} assistant:" if add_generation_prompt else text

        def __call__(self, text):
            return {"input_ids": text.split()}

    import transformers
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda path: FakeTokenizer())

    out = tmp_path / "sft-out"
    stats = build_sft_data(tmp_path, out, tmp_path / "tok", teacher="qwen3-30b", difficulty="easy", max_length=10)
    assert stats["train"]["rows"] == 1
    assert stats["train"]["dropped_over_max_length"] == 1
    assert stats["validation"]["rows"] == 1

    recipe_path = Path(__file__).resolve().parents[1] / "finetune/configs/qft_sft_easy_qwen3_30b_lora.yml"
    raw = yaml.safe_load(recipe_path.read_text())
    args = parser().parse_args([
        "sft", "--config", str(recipe_path), "--name", "test-sft",
        "--data-root", str(tmp_path), "--steps", "12", "--grad-accum", "2", "--learning-rate", "1.5e-4",
    ])
    resolved = resolve_sft_config(raw, args)
    assert resolved["hf_train_files"] == str(tmp_path / "datasets/verify_qft_prepared/sft-qwen3-30b-easy-L32768/train.jsonl")
    assert resolved["steps"] == 12
    assert resolved["gradient_accumulation_steps"] == 2
    assert resolved["learning_rate"] == 1.5e-4
    assert resolved["lora"]["lora_rank"] == 16
    assert resolved["lora"]["lora_alpha"] == 32.0
    assert raw["checkpoint_period"] == 50
    assert args.save_every == 50


def test_qft_sft_resume_resolution_and_restore(tmp_path):
    from types import SimpleNamespace

    from universetuner.qft.sft import resolve_sft_resume, restore_sft_trainer

    recipe_path = tmp_path / "sft.yml"
    recipe_path.write_text("steps: 500\n")
    args = parser().parse_args([
        "sft", "--config", str(recipe_path), "--name", "sft-resumed",
        "--resume-from", "gs://bucket/qft/sft-run-001",
    ])
    assert args.save_every == 50
    assert args.resume_from == "gs://bucket/qft/sft-run-001"

    assert resolve_sft_resume("gs://bucket/qft/sft-run-001/") == ("gs://bucket/qft/sft-run-001/checkpoints", None)
    assert resolve_sft_resume("gs://bucket/qft/sft-run-001/checkpoints") == ("gs://bucket/qft/sft-run-001/checkpoints", None)
    assert resolve_sft_resume("gs://bucket/qft/sft-run-001/checkpoints/150/") == ("gs://bucket/qft/sft-run-001/checkpoints", 150)
    with pytest.raises(ValueError, match="non-empty"):
        resolve_sft_resume("")

    calls = {}

    class FakeCheckpointManager:
        def __init__(self, root_directory):
            calls["root_directory"] = root_directory
            calls["closed"] = False

        def maybe_restore(self, model, optimizer, *, step=None, restore_only_lora_params=False):
            calls["restore"] = (model, optimizer, step, restore_only_lora_params)
            return 150, {"restored": True}

        def close(self):
            calls["closed"] = True

    batches = iter(range(2000))
    trainer = SimpleNamespace(
        model="fake-model",
        optimizer="fake-opt",
        _lora_enabled=True,
        _train_steps=0,
        _iter_steps=0,
        _restored_custom_metadata={},
        config=SimpleNamespace(get_with_default=lambda key, default: 8 if key == "gradient_accumulation_steps" else default),
        data_hooks=SimpleNamespace(train_data_iterator=batches),
    )

    step = restore_sft_trainer(
        trainer,
        "gs://bucket/qft/sft-run-001/checkpoints",
        150,
        checkpoint_manager_cls=FakeCheckpointManager,
    )
    assert step == 150
    assert calls["root_directory"] == "gs://bucket/qft/sft-run-001/checkpoints"
    assert calls["restore"] == ("fake-model", "fake-opt", 150, True)
    assert calls["closed"] is True
    assert trainer._train_steps == 150
    assert trainer._iter_steps == 1200
    assert trainer._restored_custom_metadata == {"restored": True}
    assert next(batches) == 1200

    class EmptyCheckpointManager(FakeCheckpointManager):
        def maybe_restore(self, model, optimizer, *, step=None, restore_only_lora_params=False):
            return 0, {}

    with pytest.raises(ValueError, match="No finalized SFT checkpoint"):
        restore_sft_trainer(
            trainer,
            "gs://bucket/qft/empty/checkpoints",
            None,
            checkpoint_manager_cls=EmptyCheckpointManager,
        )
