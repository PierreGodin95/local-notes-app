"""One-time model downloads. Uses only the standard library, and resumes if interrupted."""

import logging
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Optional

from . import config

log = logging.getLogger("local_notes")

Progress = Optional[Callable[[int, int], None]]  # (bytes_done, bytes_total)


def download_file(url: str, dest: Path, progress: Progress = None, retries: int = 5) -> Path:
    """Download with automatic resume: a dropped or stalled connection restarts where it stopped."""
    for attempt in range(retries + 1):
        try:
            return _download_once(url, dest, progress)
        except urllib.error.HTTPError:
            raise  # 401 / 404…: retrying won't help
        except OSError as e:  # timeouts, connection resets, DNS hiccups
            if attempt == retries:
                raise
            log.warning("Download interrupted (%s), resuming in %d s…", e, 2 ** attempt)
            time.sleep(2 ** attempt)


def _download_once(url: str, dest: Path, progress: Progress = None, chunk_size: int = 1 << 20) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    start = tmp.stat().st_size if tmp.exists() else 0

    headers = {"User-Agent": "local-notes/0.1"}
    if start:
        headers["Range"] = f"bytes={start}-"
    if config.HF_TOKEN:
        headers["Authorization"] = f"Bearer {config.HF_TOKEN}"

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        if start and resp.status != 206:  # server ignored the resume request
            start = 0
        total = int(resp.headers.get("Content-Length") or 0) + start
        done = start
        with open(tmp, "ab" if start else "wb") as f:
            while True:
                block = resp.read(chunk_size)
                if not block:
                    break
                f.write(block)
                done += len(block)
                if progress:
                    progress(done, total)

    tmp.replace(dest)
    return dest


def download_llm(key: str, progress: Progress = None) -> Path:
    dest = config.model_path(key)
    if dest.exists():
        return dest
    return download_file(config.model_url(key), dest, progress)


def download_whisper(size: str) -> Path:
    """faster-whisper fetches its own files (respects HF_ENDPOINT)."""
    from faster_whisper import download_model

    dest = config.whisper_path(size)
    if (dest / "model.bin").exists():
        return dest
    download_model(size, output_dir=str(dest))
    return dest
