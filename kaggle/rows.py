"""Let Qwen2.5-Coder-32B write training rows from the FastAPI documentation on two T4 GPUs.

Nothing is trained or published here, and no code of an answer runs: CI does that in closed
containers. Two environments, because vLLM needs an older FastAPI than the documentation is for.
"""

import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

# "taken": the questions that earlier passes gave, for a command that names TAKEN.
CONFIG = {"repo": "", "ref": "", "command": "", "minutes": 60, "taken": []}
# __CONFIG_OVERRIDES__
TMP = Path("/kaggle/tmp")
SRC = TMP / "repo"
TAKEN = TMP / "taken.json"
VLLM = "0.32.0"  # the last one built for CUDA 12.9; the driver of Kaggle may not have CUDA 13


def sh(*args: str, tries: int = 1) -> None:
    """Run it. What needs the network gets more than one try."""
    for left in reversed(range(tries)):
        print("+", " ".join(args), flush=True)
        if subprocess.run(args).returncode == 0:
            return
        if left:
            time.sleep(30)
    sys.exit(f"failed: {' '.join(args[:3])}")


# Whoever fetches the output can see which commit and which command wrote it.
run = {key: value for key, value in CONFIG.items() if key != "taken"}
Path("/kaggle/working/run.json").write_text(json.dumps(run), encoding="utf-8")
sh("nvidia-smi")
SRC.mkdir(parents=True)
TAKEN.write_text(json.dumps(CONFIG["taken"]), encoding="utf-8")
sh("git", "-C", str(SRC), "init", "--quiet")
sh("git", "-C", str(SRC), "fetch", "--depth", "1", CONFIG["repo"], CONFIG["ref"], tries=3)
sh("git", "-C", str(SRC), "checkout", "--quiet", "FETCH_HEAD")
os.chdir(SRC)

lock = Path("requirements/serve.txt").read_text(encoding="utf-8")
names = "fastapi|starlette|pydantic|pydantic-settings|httpx|uvicorn"
pins = re.findall(rf"^(?:{names})==[0-9A-Za-z.+!]+", lock, re.MULTILINE)
# Not to run anything with them: scripts/rows/rules.py looks up the names that an answer uses.
sandbox = Path("eval/sandbox/requirements.txt").read_text(encoding="utf-8")
pins += re.findall(r"^(?:pyjwt|pwdlib)==[0-9A-Za-z.+!]+", sandbox, re.MULTILINE)
sh(sys.executable, "-m", "pip", "install", "--quiet", "-e", ".", *pins, "pyflakes", "uv", tries=3)

python = str(TMP / "vllm" / "bin" / "python")
uv = [sys.executable, "-m", "uv"]
sh(*uv, "venv", "--quiet", "--python", "3.12", str(TMP / "vllm"), tries=3)
sh(
    *uv, "pip", "install", "--quiet", "--python", python, f"vllm=={VLLM}+cu129",
    "--extra-index-url", f"https://wheels.vllm.ai/{VLLM}/cu129", "--torch-backend=cu129",
    tries=3,
)  # fmt: skip
command = [python, *CONFIG["command"].split()]
print("+", " ".join(command), flush=True)
work = subprocess.Popen(
    command,
    start_new_session=True,  # so that all of it can be stopped, the workers of vLLM too
    env={
        **os.environ,
        "HELPER_PYTHON": sys.executable,
        "HF_HOME": str(TMP / "hf"),
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "VLLM_NO_USAGE_STATS": "1",
        "DO_NOT_TRACK": "1",
    },
)
try:
    code = work.wait(timeout=CONFIG["minutes"] * 60)
except subprocess.TimeoutExpired:
    # What it wrote so far is in /kaggle/working. A session that hangs would use up the GPU hours.
    os.killpg(work.pid, signal.SIGKILL)
    sys.exit(f"stopped after {CONFIG['minutes']} minutes")
sys.exit(code)
