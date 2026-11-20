"""Keep QFT experiment records beside the native Orbax checkpoints."""

from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import importlib.metadata
import json
import logging
import math
from pathlib import Path
import subprocess
from threading import RLock
from urllib.parse import urlsplit

DEFAULT_ARCHIVE = "gs://tpu_2026_local_llm/finetune_detail/qft"
BASE_OBJECTS = "gs://tpu_2026_local_llm/models/Qwen3.5-4B-Base"
BASE_MAXTEXT = "gs://tpu_2026_local_llm/models/Qwen3.5-4B-Base-maxtext/0/items"
BASE_REVISION = "1001bb4d826a52d1f399e183466143f4da7b741b"
DATASET_REVISION = "33dae1a80c117c93eab4f03dce5153edf4a5b3eb"
DATASET_OBJECTS = f"gs://tpu_2026_local_llm/finetune_detail/datasets/VerifiableQFT/{DATASET_REVISION}"
MAXTEXT_REVISION = "491994165745c25eafa2caa3982e409690f946c3"
TUNIX_REVISION = "3dcdb9e2d977ae76d809a813faceab47dd310e41"


def bucket_path(uri: str) -> tuple[str, str]:
    parsed = urlsplit(uri)
    parts = parsed.path.strip("/").split("/")
    if (
        parsed.scheme != "gs" or not parsed.netloc or parsed.query or parsed.fragment
        or any(part in ("", ".", "..") for part in parts)
    ):
        raise ValueError("Use gs://BUCKET/PREFIX for the experiment archive")
    return parsed.netloc, "/".join(parts)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class RunArchive:
    """Claim a run, then publish local records using conditional GCS writes."""

    def __init__(self, local: Path, cloud: str | None, parameters: dict):
        self.local = local
        self.cloud = cloud
        self.parameters = parameters
        self.uploaded = {}
        self.generations = {}
        self.lock = RLock()
        self.bucket = None
        self.local.mkdir(parents=True, exist_ok=True)
        if cloud:
            from google.cloud import storage

            bucket, self.prefix = bucket_path(cloud)
            self.bucket = storage.Client().bucket(bucket)

    def upload(self, path: Path, *, name: str | None = None, create_only: bool = False) -> None:
        if not self.bucket:
            return
        name = name or path.relative_to(self.local).as_posix()
        stat = path.stat()
        signature = stat.st_size, stat.st_mtime_ns
        if self.uploaded.get(name) == signature and not create_only:
            return
        blob = self.bucket.blob(f"{self.prefix}/{name}")
        blob.upload_from_filename(
            str(path), if_generation_match=0 if create_only else self.generations.get(name, 0),
            checksum="crc32c",
        )
        self.generations[name] = int(blob.generation)
        self.uploaded[name] = signature

    def write_json(self, name: str, payload: dict) -> Path:
        path = self.local / name
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n")
        temp.replace(path)
        return path

    def publish(self) -> None:
        with self.lock:
            for name in ("train.yml", "resolved-config.json", "eligible-train.parquet",
                         "model-stats.json", "metrics.jsonl", "metrics.csv", "train.log"):
                path = self.local / name
                if path.is_file():
                    self.upload(path)
            for path in (self.local / "tensorboard").rglob("events.out.tfevents.*"):
                if path.is_file():
                    self.upload(path)

    @contextmanager
    def record(self):
        from google.api_core.exceptions import PreconditionFailed

        packages = ("jax", "libtpu", "flax", "orbax-checkpoint", "tensorstore",
                    "google-tunix", "vllm-tpu", "tpu-inference", "transformers")
        versions = {}
        for name in packages:
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                continue
        repo = Path(__file__).resolve().parents[3]
        git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, text=True,
                             capture_output=True, check=False)
        diff = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo,
                              text=True, capture_output=True, check=False)
        manifest = {
            "archive": self.cloud, "started_at": utc_now(),
            "code_revision": git.stdout.strip() or None,
            "modified_tracked_files": bool(diff.stdout),
            "maxtext_profile_revision": MAXTEXT_REVISION,
            "locked_tunix_revision": TUNIX_REVISION,
            "packages": versions, **self.parameters,
        }
        path = self.write_json("run.json", manifest)
        try:
            self.upload(path, create_only=True)
        except PreconditionFailed as error:
            raise ValueError(f"Run already exists at {self.cloud}. Specify a new --name.") from error
        self.publish()
        self.upload(self.write_json("status.json", {"state": "running", "started_at": manifest["started_at"]}))
        if self.cloud:
            print(f"Experiment archive: {self.cloud}", flush=True)
        handler = logging.FileHandler(self.local / "train.log", encoding="utf8")
        handler.setLevel(logging.INFO)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        root = logging.getLogger()
        root.addHandler(handler)
        try:
            try:
                yield
            except BaseException as error:
                try:
                    self.finish("failed", error)
                except Exception:
                    logging.exception("Could not publish failed run artifacts")
                raise
            else:
                self.finish(getattr(self, "final_state", "completed"))
        finally:
            root.removeHandler(handler)
            handler.close()

    def finish(self, state: str, error: BaseException | None = None) -> None:
        self.publish()
        status = {"state": state, "ended_at": utc_now()}
        if error is not None:
            status["error"] = f"{type(error).__name__}: {error}"
        self.upload(self.write_json("status.json", status))


class ExperimentMetrics:
    """Append scalar training records in a common JSONL and CSV format."""

    fields = ("step", "split", "source", "metric", "value", "wall_time")

    def __init__(self, archive: RunArchive, *, policy_objective: bool):
        self.archive = archive
        self.policy_objective = policy_objective

    def log(self, prefix, name, value, split, step):
        import numpy as np

        scalar = np.asarray(value)
        if scalar.size != 1 or scalar.dtype.kind in "OUS":
            return
        value = float(scalar.item())
        if self.policy_objective and name == "perplexity" and prefix != "rollout":
            name = "exp_objective"
        step = int(step)
        row = dict(step=step, split=str(split), source=prefix, metric=name,
                   value=value if math.isfinite(value) else None, wall_time=utc_now())
        jsonl = self.archive.local / "metrics.jsonl"
        csv_file = self.archive.local / "metrics.csv"
        with self.archive.lock:
            with jsonl.open("a", encoding="utf8") as file:
                file.write(json.dumps(row) + "\n")
            header = not csv_file.exists() or not csv_file.stat().st_size
            with csv_file.open("a", encoding="utf8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=self.fields)
                if header:
                    writer.writeheader()
                writer.writerow(row)

    def log_rollout(self, output, mode, step):
        import numpy as np

        if output.logprobs is None or len(output.tokens) != len(output.logprobs):
            raise ValueError("vLLM did not return log probabilities for the generated sequences")
        total_nll = 0.0
        count = 0
        for tokens, logprobs in zip(output.tokens, output.logprobs, strict=True):
            logprobs = np.asarray(logprobs)
            if logprobs.shape != (len(tokens),) or not np.all(np.isfinite(logprobs)):
                raise ValueError("vLLM returned invalid log probabilities for generated tokens")
            total_nll -= logprobs.sum(dtype=np.float64)
            count += len(tokens)
        self.log("rollout", "completion_tokens", count, mode, step)
        if count:
            nll = total_nll / count
            self.log("rollout", "completion_nll", nll, mode, step)
            self.log("rollout", "perplexity", np.exp(nll), mode, step)
