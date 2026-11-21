"""Command-line entry points for QFT training and inference."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from universetuner.qft.archive import BASE_OBJECTS, BASE_REVISION, DATASET_OBJECTS, DATASET_REVISION, DEFAULT_ARCHIVE
from universetuner.qft.data import DIRECTORIES, prepare_data
from universetuner.qft.model import MODEL_NAME, TEXT_ARCHITECTURE, make_text_model, prepare_maxtext
from universetuner.qft.sft_data import TEACHERS, build_sft_data, sft_name

DATA_ROOT = Path(os.environ.get("QFT_DATA_ROOT", "/mnt/data")).expanduser().resolve()
BASE = DATA_ROOT / "local_llm_model/Qwen3.5-4B-Base"
WORK = BASE.with_name(f"{BASE.name}_checkpoints")
DATASET = DATA_ROOT / "datasets/verify_qft"
PREPARED = DATASET.with_name("verify_qft_prepared")
REPO = Path(__file__).resolve().parents[3]


def absolute(value: str) -> Path:
    return Path(value).expanduser().resolve()


def checkpoint_path(value: str) -> str:
    return value if value.startswith("gs://") else str(absolute(value))


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def maxtext_environment(root: Path) -> None:
    source = root / "src"
    if not (source / "maxtext/configs/models" / f"{MODEL_NAME}.yml").is_file():
        raise ValueError(f"The QFT MaxText profile is missing under {source}. Run prepare-model first.")
    os.environ["PYTHONPATH"] = os.pathsep.join([str(source), str(REPO / "src"), os.environ.get("PYTHONPATH", "")])
    sys.path.insert(0, str(source))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def convert(args) -> None:
    maxtext = args.work / "maxtext"
    checkpoint = args.work / "converted"
    if not maxtext.exists():
        prepare_maxtext(args.maxtext_source, args.model, maxtext)
    maxtext_environment(maxtext)
    if args.profile_only:
        print(maxtext)
        return
    if checkpoint.exists():
        if (checkpoint / "0/items/_METADATA").is_file():
            print(checkpoint / "0/items")
            return
        raise ValueError(f"Found an incomplete conversion at {checkpoint}")
    subprocess.run([
        sys.executable, "-m", "maxtext.checkpoint_conversion.to_maxtext",
        str(maxtext / "src/maxtext/configs/base.yml"),
        f"model_name={MODEL_NAME}", f"base_output_directory={checkpoint}",
        "run_name=qft-qwen35-4b-convert", "scan_layers=true", "param_scan_axis=0",
        "use_multimodal=false", "skip_jax_distributed_system=true", "log_config=false",
        "dtype=bfloat16", "weight_dtype=bfloat16", f"--hf_model_path={args.model}",
        "--save_dtype=bfloat16", "--simulated_cpu_devices_count=1",
    ], check=True)


def export_model(args) -> None:
    from etils import epath

    maxtext_environment(args.maxtext)
    if args.output.exists() or not epath.Path(args.checkpoint).is_dir():
        raise ValueError("Export requires an existing parameter checkpoint and a new output directory")
    temporary = args.output.with_name(f"{args.output.name}.exporting")
    if temporary.exists():
        raise FileExistsError(temporary)
    subprocess.run([
        sys.executable, "-m", "maxtext.checkpoint_conversion.to_huggingface",
        str(args.maxtext / "src/maxtext/configs/base.yml"),
        f"model_name={MODEL_NAME}", f"load_parameters_path={args.checkpoint}",
        f"base_output_directory={temporary}", f"--hf_model_path={args.model}",
        "run_name=qft-export", "scan_layers=true", "param_scan_axis=0", "use_multimodal=false",
        "hardware=cpu", "skip_jax_distributed_system=true", "log_config=false",
        "dtype=bfloat16", "weight_dtype=bfloat16",
    ], check=True, env={**os.environ, "JAX_PLATFORMS": "cpu"})
    config = temporary / "config.json"
    payload = json.loads(config.read_text())
    payload["architectures"] = [TEXT_ARCHITECTURE]
    config.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(args.output)


def serve(args) -> None:
    if args.tp not in (1, 2, 4):
        raise ValueError("For Qwen3.5-4B choose tensor parallelism 1, 2 or 4")
    config = json.loads((args.model / "config.json").read_text())
    if config["architectures"] != [TEXT_ARCHITECTURE]:
        raise ValueError("Run text-model or export first to enable prompt log probabilities")
    vllm = Path(sys.executable).with_name("vllm")
    if not vllm.is_file():
        raise ValueError("Install vllm-tpu in the active QFT environment first")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    command = [
        str(vllm), "serve", str(args.model), "--tensor-parallel-size", str(args.tp),
        "--host", args.host, "--port", str(args.port), "--max-model-len", str(args.max_length),
        "--served-model-name", os.environ.get("UNIVERSETUNER_SERVED_NAME") or args.model.name,
        "--dtype", os.environ.get("UNIVERSETUNER_DTYPE", "bfloat16"),
        "--gpu-memory-utilization", os.environ.get("UNIVERSETUNER_MEMORY", "0.90"),
        "--no-enable-prefix-caching",
    ]
    command.extend(args.extra)
    os.execv(command[0], command)


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="method", required=True)

    stage = commands.add_parser("stage", help="verify GCS permissions and stage the pinned model and data")
    stage.add_argument("--archive", default=DEFAULT_ARCHIVE)
    stage.add_argument("--model-uri", default=BASE_OBJECTS)
    stage.add_argument("--dataset-uri", default=DATASET_OBJECTS)

    prepare = commands.add_parser("prepare-data", help="prepare the pinned QFT train and held-out data")
    prepare.add_argument("--dataset", type=absolute, default=DATASET)
    prepare.add_argument("--output", type=absolute, default=PREPARED)

    prepare_sft = commands.add_parser("prepare-sft-data", help="prepare chat SFT JSONL files from rejection-sampled traces")
    prepare_sft.add_argument("--dataset", type=absolute, default=DATASET)
    prepare_sft.add_argument("--output", type=absolute, default=PREPARED)
    prepare_sft.add_argument("--model", type=absolute, default=BASE)
    prepare_sft.add_argument("--teacher", choices=TEACHERS, default="qwen3-30b")
    prepare_sft.add_argument("--difficulty", choices=tuple(DIRECTORIES), default="easy")
    prepare_sft.add_argument("--max-length", type=positive, default=32768)

    model = commands.add_parser("prepare-model", help="register and convert the HF base checkpoint")
    model.add_argument("--model", type=absolute, default=BASE)
    model.add_argument("--work", type=absolute, default=WORK)
    model.add_argument("--maxtext-source", type=absolute, default=Path.home() / "software/maxtext")
    model.add_argument("--profile-only", action="store_true", help="register the model without converting weights")

    text = commands.add_parser("text-model", help="prepare a text-only vLLM copy of the base")
    text.add_argument("--model", type=absolute, default=BASE)
    text.add_argument("--output", type=absolute, required=True)

    export = commands.add_parser("export", help="export an RL actor parameter checkpoint to vLLM")
    export.add_argument("--model", type=absolute, default=BASE)
    export.add_argument("--maxtext", type=absolute, default=WORK / "maxtext")
    export.add_argument("--checkpoint", type=checkpoint_path, required=True)
    export.add_argument("--output", type=absolute, required=True)

    sft = commands.add_parser("sft", help="run a MaxText SFT YAML recipe and archive the experiment on GCS")
    sft.add_argument("--config", type=absolute, required=True)
    sft.add_argument("--name", required=True)
    sft.add_argument("--data-root", type=absolute, default=DATA_ROOT)
    sft.add_argument("--model", type=absolute, default=BASE)
    sft.add_argument("--checkpoint", type=checkpoint_path,
                     default=os.environ.get("QFT_BASE_CHECKPOINT", str(WORK / "converted/0/items")))
    sft.add_argument("--maxtext", type=absolute, default=WORK / "maxtext")
    sft.add_argument("--tunix-runtime", type=absolute, default=WORK / "tunix-runtime")
    sft.add_argument("--output", type=absolute, default=WORK / "runs")
    sft.add_argument("--archive", default=os.environ.get("QFT_ARCHIVE", DEFAULT_ARCHIVE))
    sft.add_argument("--local-only", action="store_true")
    sft.add_argument("--no-checkpoints", action="store_true", help="skip checkpoints for smoke tests")
    sft.add_argument("--save-every", type=positive, default=50)
    sft.add_argument("--steps", type=positive)
    sft.add_argument("--learning-rate", type=float)
    sft.add_argument("--grad-accum", type=positive)
    sft.add_argument("--eval-every", type=int)
    sft.add_argument("--resume-from", type=checkpoint_path,
                     help="a finalized SFT step, checkpoints dir, or run prefix to resume from")

    inference = commands.add_parser("serve", help="serve a text model with TPU tensor parallelism")
    inference.add_argument("--model", type=absolute, required=True)
    inference.add_argument("--tp", type=positive, default=1)
    inference.add_argument("--max-length", type=positive, default=8192)
    inference.add_argument("--port", type=positive, default=8000)
    inference.add_argument("--host", default="127.0.0.1")
    inference.add_argument("extra", nargs=argparse.REMAINDER)

    for method in ("grpo", "opsd", "grpo-easy"):
        train = commands.add_parser(method, help=f"launch {method.upper()} on the visible TPU chips")
        train.add_argument("--model", type=absolute, default=BASE)
        train.add_argument("--maxtext", type=absolute, default=WORK / "maxtext")
        train.add_argument("--tunix-runtime", type=absolute, default=WORK / "tunix-runtime")
        train.add_argument("--checkpoint", type=checkpoint_path,
                           default=os.environ.get("QFT_BASE_CHECKPOINT", str(WORK / "converted/0/items")))
        train.add_argument("--data", type=absolute, default=PREPARED)
        train.add_argument("--output", type=absolute, default=WORK / "runs")
        train.add_argument("--archive", default=os.environ.get("QFT_ARCHIVE", DEFAULT_ARCHIVE),
                           help="GCS parent prefix for experiment runs")
        train.add_argument("--local-only", action="store_true", help="write run artifacts locally")
        train.add_argument("--verifier", type=absolute, default=DATASET / "reward.py")
        train.add_argument("--name", required=True)
        train.add_argument("--chips", type=positive)
        train.add_argument("--tp", type=positive)
        train.add_argument("--pathways", action="store_true")
        train.add_argument("--dry-run", action="store_true")
        train.add_argument("--steps", type=positive, default=100)
        train.add_argument("--save-every", type=positive, default=25)
        train.add_argument("--no-checkpoints", action="store_true", help="skip an actor checkpoint for smoke tests")
        train.add_argument("--batch-size", type=positive, default=1)
        train.add_argument("--max-prompt", type=positive, default=3072 if method == "opsd" else 2048)
        train.add_argument("--max-completion", type=positive, default=1024 if method == "opsd" else 2048)
        train.add_argument("--learning-rate", type=float, default=2e-6)
        train.add_argument("--temperature", type=float, default=1.0)
        train.add_argument("--rollout-hbm", type=float)
        train.add_argument("--optimizer", choices=("auto", "adamw", "sgd"), default="auto")
        if method in ("grpo", "grpo-easy"):
            train.add_argument("--generations", type=positive, default=4)
            train.add_argument("--kl", type=float, help="default: 0 on one chip, 0.04 on multiple chips")
        else:
            train.add_argument("--objective", choices=("jsd", "sampled"), default="sampled")

        if method == "grpo-easy":
            train.set_defaults(chips=4, tp=4, steps=2200, batch_size=4, generations=32,
                               max_prompt=1280, max_completion=20000, learning_rate=1e-6,
                               kl=0.0, optimizer="adamw", save_every=10)
            train.add_argument("--rollout-concurrency", type=positive, default=32)
            train.add_argument("--profile-tpu", action="store_true",
                               help="test a full-length adapter backward pass and benchmark rollout concurrency")
            train.add_argument("--eval-every", type=int, default=100)
            train.add_argument("--eval-generations", type=positive, default=32)
            train.add_argument("--seed", type=int, default=42)
            train.add_argument("--resume-from", type=checkpoint_path,
                               help="a finalized Easy GRPO step, or a run prefix to select its latest checkpoint")
            train.add_argument("--replay-rollouts", type=checkpoint_path,
                               help="a finalized rollout directory (or run prefix) to replay for the next step")
            train.add_argument("--hours", type=float,
                               help="save and stop at a step boundary within a training time budget")
            train.add_argument("--ppo-epochs", type=positive, default=1,
                               help="number of PPO/GRPO gradient epochs per rollout batch")
            train.add_argument("--mini-batches", type=positive, default=1,
                               help="number of mini-batch optimizer updates per PPO epoch")
            train.add_argument("--grad-clip", type=float, default=0.0,
                               help="global gradient norm clipping threshold (0 disables)")

    return cli


def main() -> None:
    cli = parser()
    args = cli.parse_args()
    try:
        if args.method == "stage":
            from google.cloud import storage
            from universetuner.qft.bootstrap import download_snapshot, probe

            client = storage.Client()
            probe(client, args.archive)
            print(f"GCS create, read and delete passed at {args.archive}", flush=True)
            download_snapshot(client, args.model_uri, BASE, 13)
            download_snapshot(client, args.dataset_uri, DATASET, 2867)
            inputs = {
                "model": {"uri": args.model_uri, "revision": BASE_REVISION if args.model_uri == BASE_OBJECTS else None},
                "dataset": {
                    "uri": args.dataset_uri,
                    "revision": DATASET_REVISION if args.dataset_uri == DATASET_OBJECTS else None,
                },
            }
            (DATA_ROOT / "qft-inputs.json").write_text(json.dumps(inputs, indent=2) + "\n")
        elif args.method == "prepare-data":
            print(prepare_data(args.dataset, args.output))
        elif args.method == "prepare-sft-data":
            target = args.output / sft_name(args.teacher, args.difficulty, args.max_length)
            print(json.dumps(build_sft_data(
                args.dataset, target, args.model,
                teacher=args.teacher, difficulty=args.difficulty, max_length=args.max_length,
            ), indent=2))
        elif args.method == "prepare-model":
            convert(args)
        elif args.method == "text-model":
            make_text_model(args.model, args.output)
        elif args.method == "export":
            export_model(args)
        elif args.method == "serve":
            if args.extra[:1] == ["--"]:
                args.extra = args.extra[1:]
            serve(args)
        else:
            if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", args.name):
                raise ValueError("Use a run name made of letters, digits, periods, underscores or hyphens")
            if not getattr(args, "dry_run", False):
                maxtext_environment(args.maxtext)
                if args.tunix_runtime.is_dir():
                    os.environ["PYTHONPATH"] = f"{args.tunix_runtime}{os.pathsep}{os.environ['PYTHONPATH']}"
                    sys.path.insert(0, str(args.tunix_runtime))
                for env, value in {
                    "JAX_RANDOM_WEIGHTS": "1",
                    "NEW_MODEL_DESIGN": "1",
                    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
                    "TPU_BACKEND_TYPE": "jax",
                    "TOKENIZERS_PARALLELISM": "false",
                }.items():
                    os.environ.setdefault(env, value)
            if args.method == "sft":
                from universetuner.qft.sft import run_sft

                run_sft(args)
                return
            if args.temperature <= 0 or args.learning_rate <= 0:
                raise ValueError("Temperature and learning rate must be positive")
            if args.method == "grpo-easy":
                from universetuner.qft.paper_grpo import run
                run(args)
                return
            from universetuner.qft.train import run_training

            run_training(args)
    except (OSError, ValueError) as error:
        cli.exit(2, f"qft: {error}\n")


if __name__ == "__main__":
    main()
