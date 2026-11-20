"""On-policy self-distillation with the current MaxText/Tunix actor."""

from flax import nnx, struct
from flax.core.spmd import logical_axis_rules
import jax
import jax.numpy as jnp
import numpy as np
from tunix.rl import rl_cluster

from universetuner.qft.data import format_prompt


@struct.dataclass
class DistillationBatch:
    student: jax.Array
    teacher: jax.Array
    completion: jax.Array
    mask: jax.Array


@struct.dataclass
class PolicyBatch:
    student: jax.Array
    completion: jax.Array
    mask: jax.Array
    teacher_target: jax.Array


def privileged_question(question: str, reference: str) -> str:
    return (
        f"{question}\n\n"
        "Here is a verified reference solution to inform your reasoning. "
        "Give a complete, independent response to the question.\n\n"
        f"{reference}"
    )


def make_batch(student_rows, teacher_rows, completions, prompt_length, completion_length, pad_id):
    """Align both contexts at the completion boundary without re-encoding the rollout."""
    if not len(student_rows) == len(teacher_rows) == len(completions):
        raise ValueError("Student, teacher and rollout batch sizes differ")

    def padded(rows, width, left=False):
        result = np.full((len(rows), width), pad_id, dtype=np.int32)
        for i, row in enumerate(rows):
            length = len(row)
            if length > width:
                raise ValueError(f"Received {length} tokens with a {width}-token limit")
            if length:
                start = width - length if left else 0
                result[i, start : start + length] = row
        return result

    mask = np.arange(completion_length)[None, :] < np.array([len(row) for row in completions])[:, None]
    return DistillationBatch(
        jnp.asarray(padded(student_rows, prompt_length, left=True)),
        jnp.asarray(padded(teacher_rows, prompt_length, left=True)),
        jnp.asarray(padded(completions, completion_length)),
        jnp.asarray(mask),
    )


def distribution(model, prompt, completion, loss_mask, *, pad_id, objective, temperature):
    tokens = jnp.concatenate((prompt, completion), axis=1)
    mask = jnp.concatenate((prompt != pad_id, loss_mask), axis=1)
    positions = jnp.maximum(jnp.cumsum(mask, axis=1) - 1, 0).astype(jnp.int32)
    logits, _ = model(
        tokens, positions=positions, cache=None, attention_mask=None,
        segment_ids=mask.astype(jnp.int32),
    )
    # The last prompt position predicts the first completion token.
    width = completion.shape[1]
    logits = logits[:, -width - 1 : -1].astype(jnp.float32) / temperature
    if objective == "jsd":
        return jax.nn.log_softmax(logits, axis=-1)
    selected = jnp.take_along_axis(logits, completion[..., None], axis=-1)[..., 0]
    return selected - jax.nn.logsumexp(logits, axis=-1)


def teacher_targets(model, batch, *, pad_id, objective, temperature):
    return jax.lax.stop_gradient(distribution(
        model, batch.teacher, batch.completion, batch.mask,
        pad_id=pad_id, objective=objective, temperature=temperature,
    ))


def distillation_loss(model, train_example, *, pad_id, objective, temperature):
    """Match detached targets scored under the current actor before its update."""
    batch = train_example
    teacher = jax.lax.stop_gradient(batch.teacher_target)
    student = distribution(
        model, batch.student, batch.completion, batch.mask,
        pad_id=pad_id, objective=objective, temperature=temperature,
    )
    if objective == "jsd":
        mixture = jnp.logaddexp(teacher, student) - jnp.log(2.0)
        loss = 0.5 * jnp.sum(
            jnp.exp(teacher) * (teacher - mixture) + jnp.exp(student) * (student - mixture),
            axis=-1,
        )
    else:
        advantage = jax.lax.stop_gradient(teacher - student)
        loss = -advantage * student
    return jnp.where(batch.mask, loss, 0).sum() / jnp.maximum(batch.mask.sum(), 1), {}


def learner_factory(base, tokenizer, objective):
    """Attach an OPSD learner to the standard MaxText rollout and checkpoint loop."""

    class Learner(base):
        def __init__(self, rl_cluster, algo_config, reward_fns):
            super().__init__(rl_cluster, algo_config, reward_fns)
            self.can_enable_async_rollout = False
            actor = rl_cluster.actor_trainer

            @nnx.jit
            def score_teacher(model, batch):
                return teacher_targets(
                    model, batch, pad_id=rl_cluster.rollout.pad_id(),
                    objective=objective, temperature=algo_config.temperature,
                )

            self.score_teacher = score_teacher

            def loss_fn(model, train_example):
                return distillation_loss(
                    model, train_example,
                    pad_id=rl_cluster.rollout.pad_id(),
                    objective=objective, temperature=algo_config.temperature,
                )

            actor.with_loss_fn(loss_fn, has_aux=True)
            actor.with_gen_model_input_fn(lambda batch: {"train_example": batch})
            actor.with_rl_metrics_to_log({})
            actor.with_tqdm_metrics_to_display([])

        def _num_generations(self):
            return 1

        def _compute_trajectory_ids(self, example, steps):
            return [f"{steps}_{i}" for i in range(len(example["prompts"]))]

        def _generate_and_compute_advantage(self, training_input, mode=rl_cluster.Mode.TRAIN):
            config = self.rl_cluster.get_rollout_config(mode)
            output = self.rl_cluster.generate(
                prompts=list(training_input["prompts"]), mode=mode,
                micro_batch_size=self._rollout_micro_batch_size,
            )
            teacher_rows = [
                tokenizer.encode(text, add_special_tokens=False)
                for text in training_input["teacher_prompt"]
            ]
            batch = make_batch(
                output.left_padded_prompt_tokens, teacher_rows, output.tokens,
                config.max_prompt_length, config.max_tokens_to_generate,
                self.rl_cluster.rollout.pad_id(),
            )
            # Keep the frozen teacher pass out of the gradient executable.
            # Rollout and teacher observe the actor before the next update.
            self.rl_cluster.release_rollout_for_training()
            role = rl_cluster.Role.ACTOR
            mesh = self.rl_cluster.r2m[role]
            rules = self.rl_cluster.cluster_config.role_to_logical_axis_rule[role]
            with mesh, logical_axis_rules(rules):
                target = self.score_teacher(self.rl_cluster.actor_trainer.model, batch)
                target.block_until_ready()
            return PolicyBatch(batch.student, batch.completion, batch.mask, target)

    return Learner
