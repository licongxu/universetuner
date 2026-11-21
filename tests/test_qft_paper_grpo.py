"""The paper preset, reward alignment and optimizer checkpoint contract."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from universetuner.qft.__main__ import parser
from universetuner.qft.archive import RunArchive
from universetuner.qft.data import code_block
from universetuner.qft.paper_grpo import batch_indices, clipped_loss, recipe, training_loop


def test_paper_recipe_and_full_pool():
    args = parser().parse_args(["grpo-easy", "--name", "example"])
    config, lora = recipe(args)
    assert (args.steps, args.batch_size, args.generations, args.max_completion) == (2200, 4, 32, 20000)
    assert args.temperature == 1 and config["learning_rate"] == 1e-6
    assert config["rl"]["grpo_beta"] == 0
    assert lora["lora_rank"] == 16 and lora["lora_alpha"] == 32
    order = [i for step in range(1, 514) for i in batch_indices(step, 4, 1026, 42)]
    assert set(order[:1026]) == set(order[1026:2052]) == set(range(1026))
    assert order[:1026] != order[1026:2052]
    assert code_block("```python\npass\n```\n```python\n\n```") == "pass"


def test_asymmetric_clipping_and_mask():
    jnp = pytest.importorskip("jax.numpy")
    old = jnp.zeros(3)
    new = jnp.log(jnp.array([1.5, .5, 10]))
    mask = jnp.array([True, True, False])
    assert float(clipped_loss(new, old, 1., mask)) == pytest.approx(-(1.28 + .5)/2)
    assert float(clipped_loss(new, old, -1., mask)) == pytest.approx((1.5 + .8)/2)


def test_mixed_rewards_save_and_restore_gradients(tmp_path, monkeypatch):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from flax import nnx
    import optax
    from orbax import checkpoint as ocp
    from universetuner.qft import reward

    prompts = []
    synced = []
    class Rollout:
        def generate(self, _, sampling, *, prompt_token_ids):
            prompts.extend(prompt_token_ids)
            return SimpleNamespace(text=["good", "bad"], tokens=[[3], [4]], logprobs=[[-1.], [-1.]])
        def release_for_training(self, **kwargs):
            pass
        def restore_after_training(self):
            pass
        def update_params(self, weights):
            synced.append(np.asarray(weights["kernel"][...]))

    monkeypatch.setattr(reward, "qft_reward", lambda rows, text, verifier: [float(t == "good") for t in text])
    def objective(f, base, other, tokens, mask, old, adv):
        prediction = f["kernel"]["b"].sum() * tokens[1:].astype(jnp.float32) + old
        return clipped_loss(prediction, old, adv, mask), (jnp.int32(0), jnp.float32(0))
    opt = optax.adamw(1e-6, weight_decay=0.)
    factors = {"kernel": {"a": jnp.ones((1, 1, 1)), "b": jnp.zeros((1, 1, 1))}}
    base = nnx.State({"kernel": nnx.Param(jnp.zeros((1, 1, 1)))})
    train = [{"key": "easy/train", "ids": [1, 2], "verifier": "hidden"}]
    val = [{"key": "easy/heldout", "ids": [8, 9], "verifier": "hidden"}]
    options = ["grpo-easy", "--local-only", "--batch-size", "1", "--generations", "2",
               "--eval-generations", "2", "--eval-every", "1", "--max-completion", "64"]
    for target in (1, 2):
        args = parser().parse_args([*options, "--name", str(target), "--steps", str(target)])
        if target == 2:
            args.resume_from = str(tmp_path / "1")
        directory = tmp_path / str(target)
        archive = RunArchive(directory, None, {})
        training_loop(args, archive, train, val, SimpleNamespace(eos_token_id=5), Rollout(),
                      None, base, (), factors, opt.init(factors), opt,
                      jax.value_and_grad(objective, has_aux=True), 2.)
        assert json.loads((directory / "best.json").read_text())["mean"] == .5
        with ocp.StandardCheckpointer() as ck:
            grad = ck.restore(directory / "gradients" / str(target), factors)
            ckpt = ck.restore(directory / "checkpoints" / str(target),
                              dict(step=0, adapters=factors, optimizer=opt.init(factors), best_mean=-1.))
        assert float(grad["kernel"]["b"].sum()) != 0.
        assert ckpt["step"] == ckpt["optimizer"][0].count == target
    assert prompts == [[1, 2], [1, 2], [8, 9], [8, 9]] * 2
    assert np.array_equal(synced[0], synced[1])  # first validation and resumed rollout
    assert not np.array_equal(synced[1], synced[2])


def test_replay_rollouts_recovers_step_and_resamples_next(tmp_path, monkeypatch):
    import gzip
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from flax import nnx
    import optax
    from orbax import checkpoint as ocp
    from universetuner.qft import reward

    shard_dir = tmp_path / "source" / "rollouts"
    shard_dir.mkdir(parents=True)
    replayed_records = [
        {"key": "easy/train", "policy_step": 0, "tokens": [3], "logprobs": [-1.0],
         "text": "```python\nx = 1\n```", "reward": 1.0, "truncated": False, "extraction_failed": False},
        {"key": "easy/train", "policy_step": 0, "tokens": [4], "logprobs": [-1.0],
         "text": "no code", "reward": 0.0, "truncated": False, "extraction_failed": True},
    ]
    with gzip.open(shard_dir / "train-00001-00000.jsonl.gz", "wt") as f:
        for rec in replayed_records:
            f.write(json.dumps(rec) + "\n")

    calls = []
    synced = []
    class Rollout:
        def generate(self, _, sampling, *, prompt_token_ids):
            calls.append(prompt_token_ids)
            return SimpleNamespace(text=["```python\ny = 2\n```", "bad"], tokens=[[3], [4]], logprobs=[[-1.], [-1.]])
        def release_for_training(self, **kwargs):
            pass
        def restore_after_training(self):
            pass
        def update_params(self, weights):
            synced.append(np.asarray(weights["kernel"][...]).copy())

    monkeypatch.setattr(reward, "qft_reward", lambda rows, text, verifier: [1.0, 0.0])
    def objective(f, base, other, tokens, mask, old, adv):
        prediction = f["kernel"]["b"].sum() * tokens[1:].astype(jnp.float32) + old
        return clipped_loss(prediction, old, adv, mask), (jnp.int32(0), jnp.float32(0))
    opt = optax.adamw(1e-6, weight_decay=0.)
    factors = {"kernel": {"a": jnp.ones((1, 1, 1)), "b": jnp.zeros((1, 1, 1))}}
    embed = jnp.ones((4, 2))
    base = nnx.State({"kernel": nnx.Param(jnp.zeros((1, 1, 1))), "embed": nnx.Param(embed)})
    train = [{"key": "easy/train", "ids": [1, 2], "verifier": "hidden"}]
    val = [{"key": "easy/heldout", "ids": [8, 9], "verifier": "hidden"}]
    args = parser().parse_args([
        "grpo-easy", "--local-only", "--name", "recovered", "--steps", "2",
        "--batch-size", "1", "--generations", "2", "--eval-every", "0",
        "--max-completion", "64", "--replay-rollouts", str(tmp_path / "source"),
    ])
    directory = tmp_path / "recovered"
    archive = RunArchive(directory, None, {})
    synced_embeds = []
    orig_update = Rollout.update_params
    def check_update(self, weights):
        synced_embeds.append(weights["embed"][...])
        return orig_update(self, weights)
    monkeypatch.setattr(Rollout, "update_params", check_update)
    training_loop(args, archive, train, val, SimpleNamespace(eos_token_id=5), Rollout(),
                  None, base, (), factors, opt.init(factors), opt,
                  jax.value_and_grad(objective, has_aux=True), 2.)
    assert len(calls) == 1  # step 1 replayed; only step 2 sampled
    assert len(synced) == 1  # updated policy synced between step 1 and step 2
    assert synced_embeds[0] is embed  # untouched frozen base weights must stay aliased, not copied
    assert float(synced[0].sum()) != 0.0
    assert json.loads((directory / "replay-step-00001.json").read_text())["passed"] == 1
    with ocp.StandardCheckpointer() as ck:
        grad = ck.restore(directory / "gradients/1", factors)
        ckpt = ck.restore(directory / "checkpoints/1",
                          dict(step=0, adapters=factors, optimizer=opt.init(factors), best_mean=-1.))
    assert float(grad["kernel"]["b"].sum()) != 0.0
    assert ckpt["step"] == 1

    # Corrupt key/policy_step/length must fail loudly.
    for mutation in (
        {"key": "easy/wrong"},
        {"policy_step": 1},
        {"logprobs": [-1.0, -2.0]},
        {"reward": 0.5},
    ):
        bad_dir = tmp_path / f"bad_{next(iter(mutation))}" / "rollouts"
        bad_dir.mkdir(parents=True)
        bad_rows = [dict(replayed_records[0], **mutation), replayed_records[1]]
        with gzip.open(bad_dir / "train-00001-00000.jsonl.gz", "wt") as f:
            for rec in bad_rows:
                f.write(json.dumps(rec) + "\n")
        bad_args = parser().parse_args([
            "grpo-easy", "--local-only", "--name", f"run_{next(iter(mutation))}", "--steps", "1",
            "--batch-size", "1", "--generations", "2", "--eval-every", "0",
            "--max-completion", "64", "--replay-rollouts", str(bad_dir),
        ])
        with pytest.raises(ValueError):
            training_loop(bad_args, RunArchive(tmp_path / bad_args.name, None, {}), train, val,
                          SimpleNamespace(eos_token_id=5), Rollout(), None, base, (), factors,
                          opt.init(factors), opt, jax.value_and_grad(objective, has_aux=True), 2.)


def test_flexible_tp_dp_and_ppo_options():
    for tp, expected_dp in ((1, 4), (2, 2), (4, 1)):
        args = parser().parse_args([
            "grpo-easy", "--name", "opt", "--tp", str(tp),
            "--batch-size", "8", "--generations", "8",
            "--ppo-epochs", "2", "--mini-batches", "2", "--grad-clip", "1.0",
        ])
        cfg, _ = recipe(args)
        assert cfg["rollout_tensor_parallelism"] == tp
        assert cfg["rollout_data_parallelism"] == expected_dp
        assert cfg["enable_dp_attention"] is (expected_dp > 1)


def test_multi_epoch_minibatch_ppo_updates(tmp_path, monkeypatch):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from flax import nnx
    import optax
    from universetuner.qft import reward

    class Rollout:
        def generate(self, _, sampling, *, prompt_token_ids):
            n = len(prompt_token_ids)
            texts = ["good" if i % 2 == 0 else "bad" for i in range(n)]
            return SimpleNamespace(text=texts, tokens=[[3]] * n, logprobs=[[-1.]] * n)
        def release_for_training(self, **kwargs):
            pass
        def restore_after_training(self):
            pass
        def update_params(self, weights):
            pass

    monkeypatch.setattr(reward, "qft_reward", lambda rows, text, verifier: [float(t == "good") for t in text])
    def objective(f, base, other, tokens, mask, old, adv):
        prediction = f["kernel"]["b"].sum() * tokens[1:].astype(jnp.float32) + old
        return clipped_loss(prediction, old, adv, mask), (jnp.int32(0), jnp.float32(0))

    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(1e-5, weight_decay=0.))
    factors = {"kernel": {"a": jnp.ones((1, 1, 1)), "b": jnp.zeros((1, 1, 1))}}
    base = nnx.State({"kernel": nnx.Param(jnp.zeros((1, 1, 1)))})
    train = [{"key": f"easy/t{i}", "ids": [1, 2], "verifier": "hidden"} for i in range(4)]
    val = [{"key": "easy/v0", "ids": [8, 9], "verifier": "hidden"}]
    args = parser().parse_args([
        "grpo-easy", "--local-only", "--no-checkpoints", "--name", "ppo_mb",
        "--steps", "1", "--batch-size", "2", "--generations", "4", "--eval-every", "0",
        "--max-completion", "64", "--ppo-epochs", "2", "--mini-batches", "2", "--grad-clip", "1.0",
    ])
    directory = tmp_path / "ppo_mb"
    archive = RunArchive(directory, None, {})
    training_loop(args, archive, train, val, SimpleNamespace(eos_token_id=5), Rollout(),
                  None, base, (), factors, opt.init(factors), opt,
                  jax.value_and_grad(objective, has_aux=True), 2.)
    metrics_text = (directory / "metrics.csv").read_text()
    assert "1,train,grpo,optimizer_updates,4.0," in metrics_text
