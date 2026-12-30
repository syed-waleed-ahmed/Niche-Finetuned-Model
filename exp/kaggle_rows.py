"""Let Qwen2.5-Coder-32B write training rows from the FastAPI documentation on two T4 GPUs.

Nothing is trained or published here, and no code of an answer runs: CI does that in closed
containers. Two environments, because vLLM needs an older FastAPI than the documentation is for.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

CONFIG = {"repo": "", "ref": "", "args": ""}
# __CONFIG_OVERRIDES__
TMP = Path("/kaggle/tmp")
SRC = TMP / "repo"
VLLM = "0.32.0"  # the last one built for CUDA 12.9; the driver of Kaggle may not have CUDA 13


def sh(*args: str, env: dict | None = None) -> None:
    print("+", " ".join(args), flush=True)
    subprocess.run(args, check=True, env={**os.environ, **(env or {})})


sh("nvidia-smi")
SRC.mkdir(parents=True)
sh("git", "-C", str(SRC), "init", "--quiet")
sh("git", "-C", str(SRC), "fetch", "--depth", "1", CONFIG["repo"], CONFIG["ref"])
sh("git", "-C", str(SRC), "checkout", "--quiet", "FETCH_HEAD")
os.chdir(SRC)

lock = Path("requirements/serve.txt").read_text(encoding="utf-8")
names = "fastapi|starlette|pydantic|pydantic-settings|httpx|uvicorn"
pins = re.findall(rf"^(?:{names})==[0-9A-Za-z.+!]+", lock, re.MULTILINE)
# Not to run anything with them: exp/rows_rules.py looks up the names that an answer uses.
sandbox = Path("eval/sandbox/requirements.txt").read_text(encoding="utf-8")
pins += re.findall(r"^(?:pyjwt|pwdlib)==[0-9A-Za-z.+!]+", sandbox, re.MULTILINE)
sh(sys.executable, "-m", "pip", "install", "--quiet", "-e", ".", *pins, "pyflakes", "uv")

python = str(TMP / "vllm" / "bin" / "python")
uv = [sys.executable, "-m", "uv"]
sh(*uv, "venv", "--quiet", "--python", "3.12", str(TMP / "vllm"))
sh(
    *uv, "pip", "install", "--quiet", "--python", python, f"vllm=={VLLM}+cu129",
    "--extra-index-url", f"https://wheels.vllm.ai/{VLLM}/cu129", "--torch-backend=cu129",
)  # fmt: skip
sh(
    python, "exp/rows_write.py", "/kaggle/working/written.jsonl", *CONFIG["args"].split(),
    env={
        "HELPER_PYTHON": sys.executable,
        "HF_HOME": str(TMP / "hf"),
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "VLLM_NO_USAGE_STATS": "1",
        "DO_NOT_TRACK": "1",
    },
)  # fmt: skip
