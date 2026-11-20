"""Run the upstream numerical verifier in an isolated Linux process."""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig

from universetuner.qft.data import code_block

_WORKER = """
import json, os, resource, sys

# Start without site initialization and import only the mounted dependencies.
sys.path.append('/packages')
resource.setrlimit(resource.RLIMIT_CPU, (20, 21))
resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))
resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
resource.setrlimit(resource.RLIMIT_NPROC, (512, 512))
import importlib.util
spec = importlib.util.spec_from_file_location('qft_verifier', '/reward.py')
verifier = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = verifier
spec.loader.exec_module(verifier)
payload = json.load(sys.stdin)
# Discard stdout and stderr at the descriptor level, including subprocesses.
result = os.dup(1)
with open('/dev/null', 'w') as sink:
    os.dup2(sink.fileno(), 1)
    os.dup2(sink.fileno(), 2)
score = verifier.compute_score('qft', payload['completion'], '', {'verifier_dict': payload['verifier']})
with os.fdopen(result, 'w') as output:
    print(float(score), file=output)
"""


@lru_cache(maxsize=1)
def sandbox_command() -> tuple[str, ...]:
    bwrap = shutil.which(os.environ.get("QFT_BWRAP", "bwrap"))
    unshare = shutil.which("unshare")
    source = Path(os.environ["QFT_VERIFIER"]).resolve(strict=True)
    if not bwrap or not unshare:
        raise RuntimeError("VerifiableQFT requires bubblewrap and util-linux unshare")
    python = Path(sys._base_executable).resolve()
    prefix = Path(sys.base_prefix).resolve()
    python_path = Path("/python") / python.relative_to(prefix)
    packages = Path(sysconfig.get_path("purelib")).resolve(strict=True)
    command = [
        unshare, "-Ur", "--", bwrap, "--unshare-all",
        "--die-with-parent", "--new-session", "--cap-drop", "ALL",
        "--clearenv", "--setenv", "OPENBLAS_NUM_THREADS", "1",
        "--setenv", "OMP_NUM_THREADS", "1",
        "--ro-bind", "/usr", "/usr",
        "--ro-bind", str(prefix), "/python",
        "--ro-bind", str(packages), "/packages",
        "--ro-bind", str(source), "/reward.py",
        "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--chdir", "/tmp",
    ]
    for directory in ("/lib", "/lib64"):
        if Path(directory).exists():
            command.extend(("--ro-bind", directory, directory))
    return (*command, "--", str(python_path), "-IS", "-c")


def verify(completion: str, verifier: str, *, timeout: float = 30.0) -> float:
    block = code_block(completion)
    if not block or len(block) > 65_536:
        return 0.0
    payload = json.dumps({"completion": f"```python\n{block}\n```", "verifier": json.loads(verifier)})
    try:
        result = subprocess.run(
            [*sandbox_command(), _WORKER], input=payload, text=True,
            capture_output=True, timeout=timeout, check=False,
        )
    except subprocess.TimeoutExpired:
        return 0.0
    if result.returncode == 0:
        return float(result.stdout.strip() == "1.0")
    return 0.0


def preflight() -> None:
    verifier = json.dumps({
        "function_name": "square",
        "test_cases": [{"inputs": {"x": 3}, "output": 9}],
    })
    completion = "```python\ndef square(x):\n    return x * x\n```"
    if verify(completion, verifier) != 1.0:
        raise RuntimeError("The isolated VerifiableQFT worker failed its self-test")


def qft_reward(prompts, completions, verifier, **kwargs) -> list[float]:
    """Tunix repeats metadata in the same order as the sampled completions."""
    del kwargs
    if not len(prompts) == len(completions) == len(verifier):
        raise ValueError("Prompts, completions and verifier payloads must remain aligned")
    workers = int(os.environ.get("QFT_VERIFIER_WORKERS", "4"))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(verify, completions, verifier))
