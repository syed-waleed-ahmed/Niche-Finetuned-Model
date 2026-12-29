"""Train the same rows with several seeds on a Kaggle GPU and export each as GGUF.

Nothing is evaluated or published here: the workflow downloads the files, and CI scores
them on the development questions.
"""

import importlib
import os
import queue
import shutil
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
    # The rows with documentation are up to twice as long as the others: 2 x 8 keeps the
    # effective batch at 16 in the same memory.
    "BATCH_SIZE": "2",
    "GRADIENT_ACCUMULATION_STEPS": "8",
    "MAX_SEQ_LENGTH": "1280",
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


def train(seed: str) -> Path:
    gpu = gpus.get()
    try:
        adapter, merged = WORK / f"adapter-{seed}", Path(f"/kaggle/tmp/merged-{seed}")
        env = {**TRAINING, "SEED": seed, "OUTPUT_DIR": str(adapter), "CUDA_VISIBLE_DEVICES": gpu}
        sh(*cli, "train", env=env)
        sh(*cli, "export", "merge", "--out", str(merged), env=env)
        return merged
    finally:
        gpus.put(gpu)


seeds = CONFIG["seeds"].split()
with ThreadPoolExecutor(gpus.qsize()) as pool:
    merged_dirs = list(pool.map(train, seeds))
for seed, merged in zip(seeds, merged_dirs, strict=True):
    out = Path(f"/kaggle/tmp/gguf-{seed}")
    sh("bash", "scripts/export_gguf.sh", str(merged), str(out), "Q4_K_M")
    shutil.move(out / "model-Q4_K_M.gguf", WORK / f"seed-{seed}.gguf")
    shutil.rmtree(merged)
