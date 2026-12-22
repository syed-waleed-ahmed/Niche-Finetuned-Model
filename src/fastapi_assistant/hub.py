"""Resolve model artifacts from local disk or the Hugging Face Hub.

Weights are build artifacts, never source: the LoRA adapter and the GGUF export
live in versioned Hugging Face repos, and a deployment pins a revision (tag or
commit). Local paths remain supported for development.
"""

from __future__ import annotations

import fnmatch
import hashlib
import http.client
import logging
import re
import shutil
import time
import urllib.request
from pathlib import Path

from .config import Settings

log = logging.getLogger(__name__)

ADAPTER_FILES = [
    "adapter_config.json",
    "adapter_model.safetensors",
    "adapter_model.bin",
    "tokenizer*",
    "special_tokens_map.json",
    "chat_template.jinja",
]

# Seconds without any data before the mirror is given up.
_MIRROR_TIMEOUT_S = 20

_CHECKPOINT_RE = re.compile(r"^checkpoint-(\d+)$")


def latest_checkpoint_with_adapter(output_dir: Path) -> Path | None:
    """Return the highest-numbered ``checkpoint-N`` folder that holds an adapter."""
    if not output_dir.is_dir():
        return None
    candidates: list[tuple[int, Path]] = []
    for child in output_dir.iterdir():
        match = _CHECKPOINT_RE.match(child.name)
        if match and (child / "adapter_config.json").is_file():
            candidates.append((int(match.group(1)), child))
    return max(candidates)[1] if candidates else None


def resolve_adapter_dir(settings: Settings) -> Path | None:
    """Locate the LoRA adapter to apply, or ``None`` to serve the base model.

    Order: Hub repo (``ADAPTER_REPO_ID`` at ``ADAPTER_REVISION``), then the final
    adapter in ``OUTPUT_DIR``, then the newest training checkpoint in it.
    """
    if not settings.use_adapter:
        return None
    if settings.adapter_repo_id:
        from huggingface_hub import snapshot_download

        if not settings.adapter_revision:
            log.warning(
                "ADAPTER_REVISION is not pinned; using the latest revision of %s",
                settings.adapter_repo_id,
            )
        path = snapshot_download(
            repo_id=settings.adapter_repo_id,
            revision=settings.adapter_revision,
            allow_patterns=ADAPTER_FILES,
        )
        return Path(path)
    if settings.has_trained_adapter:
        return settings.output_dir
    checkpoint = latest_checkpoint_with_adapter(settings.output_dir)
    if checkpoint is not None:
        log.warning(
            "No final adapter in %s; falling back to training checkpoint %s",
            settings.output_dir,
            checkpoint.name,
        )
    return checkpoint


def sha256_file(path: Path, chunk_size: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk_size):
            digest.update(block)
    return digest.hexdigest()


def verify_sha256(path: Path, expected: str | None) -> None:
    """Fail closed if ``path`` does not hash to ``expected`` (skipped when unset)."""
    if not expected:
        return
    started = time.perf_counter()
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(
            f"Checksum mismatch for {path.name}: expected sha256 {expected}, got {actual}"
        )
    log.info("Verified sha256 of %s in %.1fs", path.name, time.perf_counter() - started)


def resolve_gguf_path(settings: Settings) -> Path:
    """Locate the GGUF file for the llama.cpp backend (downloading it if needed).

    With ``GGUF_SHA256`` set, the file is hashed before use and a mismatch fails the
    load, so a corrupted or substituted download is never served.
    """
    path = _mirrored_gguf(settings)
    if path is not None:
        return path
    path = _locate_gguf(settings)
    verify_sha256(path, settings.gguf_sha256)
    return path


def _mirrored_gguf(settings: Settings) -> Path | None:
    """The verified GGUF from ``GGUF_MIRROR_URL``, or ``None`` to use the Hub.

    The Hub counts anonymous downloads per IP address. Hosts such as Cloud Run share
    theirs with other customers, so it can answer 429 and ask for a wait of minutes,
    longer than a startup probe allows. Any problem with the mirror falls back to the Hub.
    """
    if settings.gguf_path or not settings.gguf_mirror_url:
        return None
    if not settings.gguf_sha256:
        log.warning("GGUF_MIRROR_URL is ignored: it needs GGUF_SHA256 to check the file")
        return None

    from huggingface_hub.constants import HF_HOME

    target = Path(HF_HOME) / "mirror" / settings.gguf_sha256 / "model.gguf"
    partial = target.with_suffix(".part")
    try:
        if not target.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            log.info("Fetching the GGUF from the mirror %s", settings.gguf_mirror_url)
            with (
                urllib.request.urlopen(
                    settings.gguf_mirror_url, timeout=_MIRROR_TIMEOUT_S
                ) as response,
                partial.open("wb") as file,
            ):
                shutil.copyfileobj(response, file, 8 << 20)
            partial.replace(target)
        verify_sha256(target, settings.gguf_sha256)
        return target
    except (OSError, http.client.HTTPException, ValueError) as exc:
        log.warning("The GGUF mirror failed, using the Hub instead: %s", exc)
        # On Cloud Run the file system is memory: a second copy might not fit.
        partial.unlink(missing_ok=True)
        target.unlink(missing_ok=True)
        return None


def _locate_gguf(settings: Settings) -> Path:
    if settings.gguf_path:
        if not settings.gguf_path.is_file():
            raise FileNotFoundError(f"GGUF_PATH does not exist: {settings.gguf_path}")
        return settings.gguf_path
    if not settings.gguf_repo_id:
        raise ValueError("Set GGUF_PATH or GGUF_REPO_ID for the llamacpp backend")

    from huggingface_hub import HfApi, hf_hub_download

    filename = settings.gguf_filename
    if any(ch in filename for ch in "*?["):
        files = HfApi().list_repo_files(settings.gguf_repo_id, revision=settings.gguf_revision)
        matches = sorted(f for f in files if fnmatch.fnmatch(f, filename))
        if not matches:
            raise FileNotFoundError(
                f"No file matching {filename!r} in {settings.gguf_repo_id}@{settings.gguf_revision}"
            )
        filename = matches[0]
    log.info("Fetching %s from %s@%s", filename, settings.gguf_repo_id, settings.gguf_revision)
    return Path(
        hf_hub_download(
            repo_id=settings.gguf_repo_id,
            filename=filename,
            revision=settings.gguf_revision,
        )
    )
