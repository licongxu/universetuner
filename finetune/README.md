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
