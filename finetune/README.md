# Gemma 4 E2B full SFT

Fine-tuning uses the `tpu_rl` environment. Activate it before any command in this directory:

```bash
source ~/envs/tpu_rl/bin/activate
~/software/universetuner/finetune/run smoke
```

`finetune/run` can be started from any directory. It puts the MaxText checkout on `PYTHONPATH` and passes an absolute config path. The MaxText package already installed in `tpu_rl` has no Gemma 4 E2B config, and from your home directory it rewrites `finetune/configs/smoke.yml` to `~/src/finetune/configs/smoke.yml`. Checkpoints go under `~/local_llm_model/gemma-4-E2B-it_checkpoints`.

Run settings are the YAML files in `finetune/configs/`. Each file extends the one named in `base_config`.

| File | What it runs |
| --- | --- |
| `convert.yml` | Hugging Face weights to the MaxText checkpoint the other files load |
| `e2b_fullft.yml` | Shared 1-chip recipe: BF16 SGD, full remat, vocab tiling, LoRA off |
| `smoke.yml` | Synthetic data, 256 tokens, 10 steps, no checkpoint |
| `sft_openthoughts.yml` | OpenThoughts-114k, 512 tokens, 100 steps |
| `sft_openthoughts_study.yml` | OpenThoughts-114k, 1024 tokens, 1000 steps |
| `sft_ot3_10k.yml` | OpenThoughts3 fixed 10k sample, 1024 tokens, 5 epochs, BF16 SGD, batch 1 |

```bash
~/software/universetuner/finetune/run convert
~/software/universetuner/finetune/run smoke
~/software/universetuner/finetune/run sft_openthoughts
~/software/universetuner/finetune/run sft_openthoughts_study
~/software/universetuner/finetune/run sft_ot3_10k
```

`sft_ot3_10k` reads `/mnt/data/datasets/openthoughts3_10k_seed0_5epochs.jsonl`. Build that file first with `finetune/sample_openthoughts3.py`. Checkpoints and the Hugging Face cache are on `/mnt/data` through the `~/local_llm_model` and `~/.cache/huggingface` symlinks.

Stop `./serve` first. This VM has one TPU chip, and the server holds it.

Each run writes plot files under `~/local_llm_model/gemma-4-E2B-it_checkpoints/runs/<run_name>/`:

- `metrics.csv` and `metrics.jsonl`: one row per step, including loss, learning rate, grad norm, perplexity, and step time
- `config.json`: the resolved training settings for that run

## VerifiableQFT on TPU

The QFT launcher uses Qwen3.5-4B-Base, the patched MaxText source at revision
`491994165`, and a newer Tunix runtime with its compiled sequence-packing module.
Use one JAX controller. For a multi-host Pathways deployment, start the controller
and workers first so the full slice is visible to JAX. Pass `--pathways` to the
training command in that environment.

Prepare the train and validation Parquet files and the converted bf16 model:

```bash
source ~/envs/tpu_rl/bin/activate
work=/mnt/data/local_llm_model/Qwen3.5-4B-Base_checkpoints

./finetune/qft prepare-data
./finetune/qft prepare-model
uv pip install --no-deps --target "$work/tunix-runtime" \
  'git+https://github.com/google/tunix.git@3dcdb9e2d977ae76d809a813faceab47dd310e41'
uv pip install --target "$work/tunix-runtime" sqlalchemy
```

`prepare-data` preserves the upstream split and uses `(difficulty, problem_id)`
as the key. Both training entry points read only `train.parquet`. The held-out
file is available for separate evaluation. `prepare-model` uses the patched MaxText
source by default and writes the standalone 4B MaxText profile and converted
checkpoint under `$work`. Set `--maxtext-source` to the patched source checkout
on a new machine. The launcher accepts local paths for the HF model, prepared
Parquet directory, MaxText source, Tunix runtime, and converted checkpoint.
The bundled dense Qwen patch also allows preparation from a clean MaxText
checkout at `491994165745c25eafa2caa3982e409690f946c3`.

GRPO evaluates generated Python against the supplied cases for each training
problem. Install the Linux `bubblewrap` and `util-linux` tools on the controller,
or set `QFT_BWRAP` to the bubblewrap executable. The launcher self-tests the verifier before it starts training and uses the dataset's `reward.py`
inside the worker. Adjust verifier parallelism with `QFT_VERIFIER_WORKERS`.

```bash
./finetune/qft grpo --name qft-grpo-4chip --chips 4 --tp 4 \
  --batch-size 1 --generations 4 --steps 100

./finetune/qft opsd --name qft-opsd-4chip --chips 4 --tp 4 \
  --batch-size 1 --objective sampled --steps 100
```

Each GRPO group comes from one policy version. The launcher unrolls and
checks coverage of the scanned Qwen layers before syncing actor weights to
the unscanned vLLM rollout model. OPSD generates from the
question-only student, scores the same tokens with a reference-conditioned
teacher, and updates the student with detached teacher scores. Teacher scoring runs before
the gradient program to reduce HBM use.
The default sampled-token objective uses less memory. Set `--objective jsd`
for full-vocabulary Jensen–Shannon divergence, with a shorter context or
smaller batch if needed. OPSD filters out prompts whose student or teacher
context exceeds `--max-prompt`. Both methods save full actor weights.
The one-chip default optimizer is SGD and GRPO uses no KL reference by default.
Multi-chip training defaults to AdamW and GRPO uses a separately restored frozen
reference with KL weight 0.04. OPSD uses the current actor for its teacher pass.

`--dry-run --chips 4` prints the resolved configuration without using a TPU.
Two and four chips can use a single tensor-parallel group. For eight chips,
`--tp 4 --batch-size 2` configures two rollout replicas and actor FSDP across
those groups. `--chips` checks the visible hardware count. For a fresh run,
use a fresh `--name`. The launcher preserves the configuration and eligible
training input alongside the checkpoints. For a one-chip smoke test, use one
step and short generation limits. A short GRPO rollout can exhaust its token
budget before emitting the code block.

Convert the base model or export a trained actor before inference:

```bash
./finetune/qft text-model --output "$work/hf-base-text"
./finetune/qft export --checkpoint /path/to/checkpoints/actor/STEP/model_params \
  --output "$work/hf-grpo"
./finetune/qft serve --model "$work/hf-grpo" --tp 4 --max-length 8192
```

The text-only Qwen architecture supports prompt-token log probabilities in
the TPU vLLM backend. Use `--tp 1` for one chip. Start standalone serving after
training releases the chips or on a separate accelerator.

### Validation on the development host

On one v6e chip, a short GRPO smoke run completed generation, the training
step, and the weight sync. The short responses did not reach the verifier's
Python block. The actor export also served text and prompt log probabilities
through `finetune/qft serve`. OPSD completed rollout and teacher scoring, then
the 32 GB chip ran out of HBM during the actor gradient step. Unit tests cover
the sampled-token and JSD losses and verify that the teacher receives no
gradient. The 2-, 4-, and 8-device meshes passed config validation with simulated
JAX devices. Physical multi-chip training and serving remain to be validated
on the new hardware.
