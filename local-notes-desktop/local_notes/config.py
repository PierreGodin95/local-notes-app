"""Paths and the list of models the app knows about.

Everything lives next to the app in a `models/` folder, so once the files are
downloaded the app never needs the internet again.
"""

import os
import sys
from pathlib import Path


def _app_dir() -> Path:
    """Folder that holds user data (models). Next to the .exe when packaged."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def _resource_dir() -> Path:
    """Folder that holds bundled read-only files (ui/, samples/)."""
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return Path(__file__).resolve().parent.parent


APP_DIR = _app_dir()
RESOURCE_DIR = _resource_dir()
UI_DIR = RESOURCE_DIR / "ui"
SAMPLES_DIR = RESOURCE_DIR / "samples"
MODELS_DIR = APP_DIR / "models"
WHISPER_DIR = MODELS_DIR / "whisper"

# Set HF_ENDPOINT=https://hf-mirror.com if huggingface.co is not reachable from your network.
HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
HF_TOKEN = os.environ.get("HF_TOKEN")  # only needed if a repo asks you to log in

# Small language models, 4-bit quantized (Q4_K_M) GGUF files for llama.cpp.
LLM_MODELS = {
    "llama-1b": {
        "label": "Llama 3.2 1B Instruct",
        "repo": "lmstudio-community/Llama-3.2-1B-Instruct-GGUF",
        "file": "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        "size_gb": 0.81,
    },
    "gemma-2b": {
        "label": "Gemma 2 2B Instruct",
        "repo": "bartowski/gemma-2-2b-it-GGUF",
        "file": "gemma-2-2b-it-Q4_K_M.gguf",
        "size_gb": 1.71,
    },
    "llama-3b": {
        "label": "Llama 3.2 3B Instruct",
        "repo": "lmstudio-community/Llama-3.2-3B-Instruct-GGUF",
        "file": "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        "size_gb": 2.02,
    },
    "gemma3-4b": {
        "label": "Gemma 3 4B Instruct",
        "repo": "bartowski/google_gemma-3-4b-it-GGUF",
        "file": "google_gemma-3-4b-it-Q4_K_M.gguf",
        "size_gb": 2.49,
    },
    "qwen3-4b": {
        "label": "Qwen3 4B Instruct",
        "repo": "lmstudio-community/Qwen3-4B-Instruct-2507-GGUF",
        "file": "Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
        "size_gb": 2.50,
    },
}
# Tested on French and English notes, lectures and meetings: Qwen3 4B kept the most facts (88%) and always
# followed the requested format; Gemma 3 4B is close (85%) and ~30% faster; Llama 1B is fast but loses
# ~40% of the facts and often breaks the format.
DEFAULT_MODEL = "qwen3-4b"

# Whisper speech-to-text sizes (faster-whisper / CTranslate2 format, int8 on CPU).
# Bigger = more accurate (especially for languages other than English) but slower.
WHISPER_SIZES = {"tiny": 0.08, "base": 0.15, "small": 0.48, "large-v3-turbo": 1.62}  # approx. download size in GB
# large-v3-turbo: 0.9% word errors on noisy French vs 7.4% for small and 18% for base. It runs ~3x faster than
# real time on an 8-core CPU, and recordings are transcribed while they're made, so the wait stays short.
DEFAULT_WHISPER = "large-v3-turbo"

# Spoken language for Whisper. "auto" guesses from the audio, which often fails on short clips.
SPOKEN_LANGUAGES = {"auto": "Detect automatically", "fr": "French", "en": "English", "es": "Spanish",
                    "de": "German", "it": "Italian", "pt": "Portuguese", "nl": "Dutch"}


def model_path(key: str) -> Path:
    return MODELS_DIR / LLM_MODELS[key]["file"]


def model_url(key: str) -> str:
    m = LLM_MODELS[key]
    return f"{HF_ENDPOINT}/{m['repo']}/resolve/main/{m['file']}"


def whisper_path(size: str) -> Path:
    return WHISPER_DIR / size
