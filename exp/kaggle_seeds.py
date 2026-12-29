"""Train the same rows with several seeds on Kaggle GPUs and keep the adapters.

Nothing is exported, evaluated or published here: CI does the rest without a GPU.
"""

import importlib
import os
import queue
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

CONFIG = {"repo": "", "ref": "", "seeds": "42 43 44"}
# __CONFIG_OVERRIDES__
WORK = Path("/kaggle/working")
SRC = Path("/kaggle/tmp/repo")
TRAINING = {
    "BASE_MODEL_NAME": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "NUM_EPOCHS": "3",
    "LEARNING_RATE": "0.0002",
    "LORA_R": "16",
    "LORA_ALPHA": "32",
    # Two of the longest rows at once do not fit into the 16 GB of a T4. One at a time does,
    # and 1 x 16 keeps the effective batch at 16.
    "BATCH_SIZE": "1",
    "GRADIENT_ACCUMULATION_STEPS": "16",
    "MAX_SEQ_LENGTH": "1024",
    "ENGINE_BACKEND": "transformers",
    "LOG_LEVEL": "INFO",
}


def sh(*args: str, env: dict | None = None) -> None:
    print("+", " ".join(args), flush=True)
    subprocess.run(args, check=True, env={**os.environ, **(env or {})})


def preinstalled(*names: str) -> str:
    lines = []
    for name in names:
        try:
            lines.append(f"{name}=={version(name)}\n")
        except PackageNotFoundError:
            continue
    return "".join(lines)


SRC.mkdir(parents=True)
sh("git", "-C", str(SRC), "init", "--quiet")
sh("git", "-C", str(SRC), "fetch", "--depth", "1", CONFIG["repo"], CONFIG["ref"])
sh("git", "-C", str(SRC), "checkout", "--quiet", "FETCH_HEAD")
os.chdir(SRC)
pins = Path("/kaggle/tmp/pins.txt")
pins.write_text(preinstalled("torch", "torchvision", "torchaudio"))
sh(sys.executable, "-m", "pip", "install", "--quiet", "-c", str(pins), "-e", ".[train]")
sh(sys.executable, "-m", "pip", "uninstall", "--quiet", "-y", "torchao")
importlib.invalidate_caches()
cli = [sys.executable, "-m", "fastapi_assistant"]
sh(*cli, "data", "validate")

found = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=True).stdout
print(found, flush=True)
gpus: queue.Queue[str] = queue.Queue()
for number in range(len(found.strip().splitlines())):
    gpus.put(str(number))


def train(seed: str) -> bool:
    gpu = gpus.get()
    env = {
        **TRAINING,
        "SEED": seed,
        "OUTPUT_DIR": str(WORK / f"adapter-{seed}"),
        "CUDA_VISIBLE_DEVICES": gpu,
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    try:
        sh(*cli, "train", env=env)
        return True
    except subprocess.CalledProcessError:
        return False  # the other seeds are still worth having
    finally:
        gpus.put(gpu)


seeds = CONFIG["seeds"].split()
with ThreadPoolExecutor(gpus.qsize()) as pool:
    failed = [seed for seed, ok in zip(seeds, pool.map(train, seeds), strict=True) if not ok]
if failed:
    sys.exit(f"these seeds failed: {' '.join(failed)}")
