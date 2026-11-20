## Verifiable QFT fine-tuning

This branch adapts projection-sampled SFT to graduate-level quantum field theory questions. Train each user-selected base model to produce a derivation and an executable solution that passes the problem's supplied tests. Check MaxText and TPU inference support for each model before choosing a training recipe or sequence length.

### Environment

Activate `tpu_rl` before data preparation, training, inference, or repository checks.

```bash
source ~/envs/tpu_rl/bin/activate
```

This VM has one TPU v6e chip with 32 GB HBM. The launchers use the patched MaxText checkout at `~/software/maxtext` (override with `MAXTEXT_ROOT` where supported). It contains the dense Ornith model mapping and training changes. For repository tests, expose its `src` directory with `PYTHONPATH=${MAXTEXT_ROOT:-$HOME/software/maxtext}/src python -m pytest -q`.

Use the latest stable `vllm-tpu` and matching `tpu-inference` for inference with `./serve`. The verified pair on this VM is 0.33.0. Use the TPU distributions. Run training and standalone serving in sequence so they can share the chip. Check prompt-token log probabilities as well as generation before using a model for projection sampling. The local MiniCPM5-2B checkpoint passed both checks on the TPU. Ornith served text completions. The TPU backend rejected prompt log probabilities for Ornith's multimodal architecture even with text-only serving enabled.

### Base model

Use [Qwen3.5-4B-Base](https://huggingface.co/Qwen/Qwen3.5-4B-Base) for the first QFT experiment. The Hugging Face snapshot is in `/mnt/data/local_llm_model/Qwen3.5-4B-Base`, revision `1001bb4d826a52d1f399e183466143f4da7b741b`. Its GCS copy is at `gs://tpu_2026_local_llm/models/Qwen3.5-4B-Base/`. The converted bf16 MaxText checkpoint is at `gs://tpu_2026_local_llm/models/Qwen3.5-4B-Base-maxtext/0/items/`. Put local run files in `/mnt/data/local_llm_model/Qwen3.5-4B-Base_checkpoints`.

- TPU inference passed with `vllm-tpu` and `tpu-inference` 0.33.0. The original Hugging Face architecture returned text and generated-token log probabilities. Its multimodal runner rejected prompt-token log probabilities. The text-only test copy at `/tmp/universetuner-qwen35-4b-base-text-only` uses `Qwen3_5ForCausalLM` and the original language tensors. It returned prompt-token log probabilities and matched the original model's short greedy completion.
- For MaxText, use `model_name=qwen3.5-4b-base` and the isolated MaxText copy inside the checkpoint directory. Set `MAXTEXT_ROOT` to `/mnt/data/local_llm_model/Qwen3.5-4B-Base_checkpoints/maxtext` and use its `src` on `PYTHONPATH`. The converted bf16 text checkpoint is under `converted/0/items`. The model profile ties the token embeddings and output head and uses Qwen's unscaled output projection. The local `smoke-sft.yml` is the single-chip LoRA SFT recipe. The smoke test completed one 2,048-token-context bf16 LoRA step on a real VerifiableQFT trace and wrote an adapter under `runs/qft-qwen35-4b-base-tied-head-lora-smoke/checkpoints/1`.

### Data

Use the local [VerifiableQFT](https://huggingface.co/datasets/nswoodward/VerifiableQFT) snapshot at `/mnt/data/datasets/verify_qft`, revision `33dae1a80c117c93eab4f03dce5153edf4a5b3eb`. Keep raw inputs in that snapshot and put derived datasets and checkpoints in separate QFT run directories outside the Git checkout.

The VerifiableQFT snapshot is also at `gs://tpu_2026_local_llm/finetune_detail/datasets/VerifiableQFT/33dae1a80c117c93eab4f03dce5153edf4a5b3eb/`. The TPU VM service account `35288729665-compute@developer.gserviceaccount.com` can read the model and dataset snapshots and write run artifacts in this bucket.

| Input | Use |
| --- | --- |
| `qft_{easy_single_step,medium_single_step,hard_multi_step}/train/*.json` | 2,588 training questions with reference solutions, Python implementations, and verifier cases |
| The same directories under `val/*.json` | 240 held-out questions, 80 per difficulty |
| `sft/combined/combined/train.jsonl.gz` | 24,918 verified expert conversations covering 2,454 train problems |
| `sft/combined/combined/validation.jsonl.gz` | 2,050 held-out expert conversations covering 216 validation problems |
| `reward.py` and `problem_details.test` | Upstream scoring logic and per-problem verifier cases |

Use `(difficulty, problem_id)` as the join key. The same ID can occur in multiple tiers. The combined SFT files already include the per-teacher and per-difficulty subsets. SFT rows carry `conversations` with `role` and `content`. Map the SFT row's `conversations` to MaxText's `messages` column. Preserve the derivation, answer, and Python solution when formatting for the selected model's chat template. Keep validation problems and their expert traces out of SFT, projection sampling, rollouts, and training-time reward inputs. During held-out generation, give the model only the question and the response format. Run generated Python in an isolated worker with restricted filesystem and network access. The upstream scorer uses a subprocess and timeout, which limit runtime but leave the worker with the invoking user's privileges.

### References

- [Finetuning with Sampling: SFT Learns Better Than You Think](https://arxiv.org/abs/2610.02140) describes the projection sampler.
- [Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models](https://arxiv.org/abs/2601.18734) describes OPSD.
- [Fine-Tuning Small Reasoning Models for Quantum Field Theory, v2](https://arxiv.org/abs/2604.18936v2) describes the QFT dataset and training baselines.

### Experiment

1. Record untuned base-model performance on all 240 raw validation problems. Use verifier pass rate overall and by difficulty. Record extraction failures and truncation separately. Use the existing GPQA or MMLU-Pro evaluators to measure retention on a fixed set of general science or reasoning questions.
2. Train a vanilla SFT baseline on verified expert traces for a fixed subset of training problems. Use completion-only loss.
3. For projection-sampled SFT, use the same frozen base model to generate expert-conditioned proposals, resample suffixes in blocks, and score each candidate under the question-only model and the expert-conditioned proposal distribution. Use the Metropolis–Hastings likelihood ratio with forward and reverse proposal probabilities. Verify complete candidates against the problem's training tests and retain only passing solutions. Keep the expert trace and verifier out of the final SFT prompt. Log proposal cost, attempt counts, and verified coverage.
4. Compare vanilla SFT, projection-sampled SFT, and a verifier-reward GRPO baseline once that path is ready. For each model, use the same starting checkpoint across methods, matched training problem coverage for the SFT comparison, and identical held-out prompts, generation budgets, and verifier settings. Report coverage and training and rollout costs.

### Inherited stack

The branch starts from `helloworld` at `fb934fc`. The paper-style Ornith QLoRA SFT recipe in `finetune/run sft_ornith_paper` completed a one-step TPU smoke test and is a working MaxText reference. The existing GRPO planner in `universetuner.setup` generates a parquet job and processor for MaxText `train_rl`. The generated job includes a `lora` block that this MaxText `RLConfig` rejects. The inherited RL defaults also enable Pathways and eval batches, use built-in math rewards, and leave the local eval file unset. A temporary single-chip GRPO smoke config loaded the local parquet batch and restored Gemma 4 E2B on TPU. The default rollout backend then failed because it has no `gemma4-e2b` weight mapping. QFT GRPO needs a validated rollout backend for the selected model, verifier metadata in the rollout rows, and a reward adapter. The projection sampler and QFT training and evaluation entry points are experiment work for this branch.

### Multi-chip QFT jobs

Use `finetune/qft` and the setup and launch commands in [finetune/README.md](finetune/README.md#verifiableqft-on-tpu). The QFT launcher supplies a text-only MaxText rollout model, official split membership, and separate GRPO and OPSD train paths. GRPO uses isolated execution for the QFT verifier. OPSD samples only from the student question, conditions the stop-gradient teacher on the reference solution, and scores the same sampled continuation under both contexts. The QFT launcher configures one JAX controller and supports selecting tensor parallelism independently of chip count.

### Experiment records and unattended startup

Use a distinct run name for each experiment or attempt. SFT, GRPO, and OPSD write native Orbax checkpoints directly to `gs://tpu_2026_local_llm/finetune_detail/qft/<run-name>/checkpoints/` and publish the recipe, resolved config, run status, logs, metrics and TensorBoard files in the run prefix. Use `--save-every` to change checkpoint cadence and `--local-only` for isolated development runs. GRPO and OPSD additionally record the eligible training data and the generated-token NLL and perplexity from pre-sampling logits. Use held-out traces to measure validation perplexity. Treat SFT cross-entropy, RL objective loss, verifier reward, and rollout perplexity as separate quantities.

Use `finetune/start-qft` on a fresh single-controller TPU VM, including when it is provisioned through Flex Start. It installs the pinned runtime into `tpu_rl`, verifies GCS access, stages the model and data, prepares the pinned MaxText profile, and starts training. The VM service account needs access to the input prefixes and can create, read, list and replace experiment objects. For multi-host jobs, arrange the Pathways controller and workers before invoking the launcher.
