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

### Fresh TPU VM and Flex Start

On an x86-64 Linux TPU VM with the branch checked out, install the system tools
`git`, `curl`, `build-essential`, `libnuma1`, `libibverbs1` and `util-linux`.
GRPO also needs `bubblewrap` and working unprivileged user namespaces.
Attach a service account that can list and read the model and dataset objects
and create, read, list and replace run objects. Provide outbound access to GitHub,
PyPI, the PyTorch CPU wheel index, and GCS. Give the VM a writable data directory
and budget at least 30 GB of free disk for the Python runtime, model, dataset,
and caches. The Flex Start startup script can run the command below once the
checkout is available to the VM's runtime user.

```bash
QFT_DATA_ROOT=/mnt/data ./finetune/start-qft grpo \
  --name qft-grpo-v6e4-001 --chips 4 --tp 4 --steps 100 --save-every 10
```

The startup command creates `~/envs/tpu_rl` when it is absent. Set `QFT_VENV`
to a fresh path if this user already has a separate `tpu_rl` environment.
`./finetune/install-qft` installs the same lock independently. It includes the
compiled Tunix extension, JAX/MaxText dependencies, and the matching
`vllm-tpu`/`tpu-inference` 0.33.0 pair. The lock targets Python 3.12 and uses
PyTorch CPU wheels for model conversion. Activate the installed virtual
environment before running the `universetuner-qft` console command.

For an account with a separate bucket, mirror the inputs and set
`QFT_MODEL_URI` to the Hugging Face snapshot prefix, `QFT_DATASET_URI` to the
VerifiableQFT snapshot prefix, `QFT_BASE_CHECKPOINT` to the converted
`0/items` directory, and `QFT_ARCHIVE` to a writable runs prefix.
The startup command verifies GCS access before staging the snapshots. It
checks object count and CRC32C and restores the converted model from GCS.
Pass the startup script through the Flex Start queued resource metadata and
provide repo read access to the startup identity. The launcher supports
single-host slices directly.
[Cloud TPU queued resource startup scripts](https://docs.cloud.google.com/tpu/docs/queued-resources#request_a_queued_resource_with_a_startup_script)

For example, save this startup script with a checkout URL that the VM can read.
Use the Git revision and a run name for the experiment you are queueing. On an
Ubuntu image, the script can install the system dependencies before startup.

```bash
#!/usr/bin/env bash
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive GIT_TERMINAL_PROMPT=0
apt-get update
apt-get install -y git curl build-essential libnuma1 libibverbs1 util-linux bubblewrap
git clone --branch finetune_qft "$REPO_URL" /opt/universetuner
git -C /opt/universetuner checkout --detach "$REPO_REVISION"
exec /opt/universetuner/finetune/start-qft grpo \
  --name qft-flex-v6e4-001 --chips 4 --tp 4 --steps 100 --save-every 10
```

Define `REPO_URL` and `REPO_REVISION` in the submitted script. During startup,
use the TPU VM's startup logs for errors that occur before a run prefix exists.
After the prefix is claimed, inspect `status.json` and `train.log` on GCS.

### Existing TPU environment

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

### GCS checkpoints and experiment records

SFT, GRPO and OPSD write native Orbax checkpoints directly to
`gs://tpu_2026_local_llm/finetune_detail/qft/<run-name>/checkpoints/`.
RL places actor checkpoints under `actor/<step>/`. Use `--save-every` to
set the interval, `--archive gs://BUCKET/PREFIX` to change the parent,
or `--local-only` for a local test. A claimed name identifies one attempt.

The run prefix contains the launch recipe, resolved configuration, run
metadata, status, training log, metrics in CSV and JSONL, and TensorBoard
files when enabled. RL also archives the eligible training Parquet file.
SFT archives explicitly configured local train and eval files under `inputs/`.
The launcher publishes the records during training and at exit. In the RL
metrics, rollout records use the policy step before the update, and actor
loss uses the completed optimizer step. The rollout perplexity is
`exp(mean token NLL)` from the raw vLLM scores on generated tokens.
SFT records the MaxText cross-entropy and its perplexity. A held-out SFT
perplexity requires an evaluation split in the recipe. GRPO and OPSD loss
are policy objectives. Tunix's exponential of that objective is recorded
as `exp_objective`.

For the QFT Easy paper-baseline SFT recipe (`Qwen3.5-4B-Base`, LoRA `r=16`,
`alpha=32`, 32,768 packed context, Qwen3-30B-A3B teacher traces on the official
Easy split, 5 epochs / 500 steps at 262K tokens/step):

```bash
./finetune/qft prepare-sft-data --teacher qwen3-30b --difficulty easy --max-length 32768
./finetune/qft sft \
  --config finetune/configs/qft_sft_easy_qwen3_30b_lora.yml \
  --name qft-sft-easy-qwen3-30b-lora-001 \
  --save-every 100
```

The recipe uses `${QFT_DATA_ROOT}`, `${QFT_MAXTEXT}`, `${QFT_MODEL}`, and
`${QFT_BASE_CHECKPOINT}` placeholders that `finetune/qft sft` resolves
automatically, and `finetune/start-qft sft` runs `prepare-sft-data` before
launching training. On a fresh Flex Start TPU VM:

```bash
#!/usr/bin/env bash
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive GIT_TERMINAL_PROMPT=0
apt-get update
apt-get install -y git curl build-essential libnuma1 libibverbs1 util-linux
git clone --branch finetune_qft "$REPO_URL" /opt/universetuner
git -C /opt/universetuner checkout --detach "$REPO_REVISION"
# 1 chip (v6e-1): default grad_accum=8 (~9.8h for 5 epochs).
# 4 chips (v6e-4): pass --grad-accum 2 to keep the same 262K-token global batch (~2.5h).
exec /opt/universetuner/finetune/start-qft sft \
  --config /opt/universetuner/finetune/configs/qft_sft_easy_qwen3_30b_lora.yml \
  --name qft-sft-easy-qwen3-30b-lora-flex-001 \
  --save-every 100
```

Convert the base model or export a trained actor before inference:

```bash
./finetune/qft text-model --output "$work/hf-base-text"
./finetune/qft export --checkpoint \
  gs://tpu_2026_local_llm/finetune_detail/qft/RUN/checkpoints/actor/STEP/model_params \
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

### Easy GRPO with the SFT LoRA targets on v6e-4

Run the paper-style experiment on an already staged host with the active
`tpu_rl` environment. On a new host, `finetune/start-qft grpo-easy` stages
the inputs and installs the locked environment first.

```bash
./finetune/qft grpo-easy --name easy-grpo-001
```

The default uses Qwen3.5-4B-Base and reads rank 16, alpha 32 and the projection
pattern from the Easy SFT recipe. One optimizer step draws four questions
from the 1,026 official Easy training problems. Each epoch reshuffles the pool
with a fixed seed. The current policy samples 32 responses per question at
temperature 1, up to 20,000 response tokens. The verifier checks the last
nonempty Python block. All 128 rewards are available before the single AdamW
update. Sequence gradients are accumulated one response at a time, with a
token-mean clipped surrogate per sequence, population-standardized advantages,
clip 0.2/0.28, constant LR 1e-6, zero weight decay, KL and entropy penalty.
`--rollout-concurrency` sets the maximum number of simultaneously sampled
sequences. The optimizer batch stays fixed. The adapter and its optimizer
state are FP32. The actor and sampler use the same merged bf16 kernels.

The default budget is 2,200 updates. Every 100 steps the updated policy samples
32 attempts on each of the 80 held-out Easy questions, including their public
function signatures. The validation verifier runs after generation. The run
writes the best observed validation mean@32 to `best.json`. The authors used
full fine-tuning of DeepSeek-R1-Distill-Qwen-7B, selected step 2,200 by
validation and used 100 fresh attempts per problem for the final benchmarks.
Their published training curve used the earlier validation conventions. This
launcher uses the distributed dataset snapshot.
[QFT paper, sections 4.2 and 5.1](https://arxiv.org/html/2604.18936v2#S5.SS1)

| Run artifact | Contents |
| --- | --- |
| `metrics.csv`, `metrics.jsonl`, `tensorboard/` | Optimizer step, GRPO policy loss, global gradient and update L2 norms, norms by scanned projection, learning rate, reward mean and group dispersion, zero/mixed/all-correct group counts, sampled-token NLL and perplexity, extraction failures, truncations, scored-token clipping and log ratios, per-step time and four-chip training time |
| `rollouts/*.jsonl.gz` | Question key, generating policy step, generated text, token IDs, raw sampled-token log probabilities, binary reward, extraction and truncation flags. Each uploaded shard passes GCS checksum verification before local removal |
| `gradients/STEP/` | Full averaged FP32 gradients of both LoRA factors, before the AdamW update. In each tensor the leading index identifies the scanned repetition. Repetition `i` and slot `layer_j` correspond to decoder layer `4*i+j` |
| `checkpoints/STEP/` | Orbax adapter weights, AdamW moments, optimizer step and validation score known at checkpoint time. Restore with the same base and recipe |
| `sampling-progress.json`, `progress.json`, `status.json` | Latest published rollout shard, update progress and run state |
| `model-stats.json`, `split-keys.json`, `recipe.json`, `resolved-config.json`, `run.json`, `train.log` | Trainable/frozen counts and shapes, exact problem membership and experiment configuration |

Weights and raw gradients are saved at step 1, every 10 steps, validation
boundaries, and the final step. Set `--save-every 1` for every gradient tensor.
Both scalar formats use the existing OPSD fields `step, split, source, metric,
value, wall_time`. Training scalar step 1 summarizes rollouts from policy 0
and the update to policy 1. Use `policy_step` in the rollout shards when
aligning generation metrics with OPSD. The model sizes, data coverage and
generation budgets also matter for comparisons. Validation accuracy, policy
loss and sampled-token NLL measure different quantities.

#### Time-limited Flex Start

From Cloud Shell or a recent Google Cloud CLI with Compute Engine Flex Start
support, run the following command from this checkout. It uploads the current
source and lockfile, including working-tree changes, to the experiment bucket.
The startup script checks the archive hash, installs the verifier dependencies,
stages inputs and starts training. The default location is us-east5-a, and a
request waits up to 24 hours for capacity. Set `ZONE`, `QUEUE_DURATION`,
`SERVICE_ACCOUNT` or `QFT_ARCHIVE` to override these defaults.

```bash
PROJECT=tpu-2026 ./finetune/flex-qft-grpo easy-grpo-flex-001 24
```

The second argument is the VM lifetime in hours (1–168), including setup.
Compute Engine enforces that limit and deletes the VM at expiry. The trainer
estimates the next step duration to save at a completed step before expiry.
An unusually long rollout or validation can exhaust a reservation mid-step.
Use a fresh attempt name and the previous run prefix for the next slice. The launcher selects its latest
finalized checkpoint, or accepts an explicit step directory. The target `--steps` remains the absolute total over attempts.
A single reservation's duration does not guarantee 2,200 updates.

```bash
PROJECT=tpu-2026 ./finetune/flex-qft-grpo easy-grpo-flex-002 24 \
  --resume-from gs://tpu_2026_local_llm/finetune_detail/qft/easy-grpo-flex-001
```

[Google Cloud TPU Flex Start provisioning](https://docs.cloud.google.com/compute/docs/tpus/create-tpu-vm-instance)

For a measured choice of rollout concurrency, pass `--profile-tpu
--rollout-concurrency 128 --rollout-hbm 0.88` to the launcher. It runs a
full-length actor backward pass without applying its gradient, then warms and
times the same 128 short completions at each candidate concurrency (32, 64,
128). The highest measured tokens/s selects the submission batch size.
The original 20,000-token allowance applies to all training rollouts.
`tpu-profile.json` records compiled memory and timing. Hourly CSV files
in `telemetry/` record each chip's HBM use, duty cycle and TensorCore
utilization every ten seconds. Profile timings cover this workload and
hardware configuration. Long-tail production throughput is recorded separately.
Set `QFT_PREPARE_ONLY=1` when invoking the Flex launcher to publish the hashed
source bundle and startup script and exit before requesting a VM.
