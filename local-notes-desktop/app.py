"""Desktop window for Local Notes.

The interface is plain HTML/CSS/JS (ui/ folder) shown in a native window by pywebview.
JavaScript calls the methods of `Api` below through `window.pywebview.api.<method>()`,
and Python pushes live updates back with `window.onBackend(event, data)`.
"""

import json
import logging
import threading
import time

import webview

from local_notes import config
from local_notes.asr import LiveTranscriber, Recorder, Transcriber, list_microphones
from local_notes.download import download_llm
from local_notes.llm import Summarizer, gpu_offload_supported

log = logging.getLogger("local_notes")


def _safe(fn, *args):
    """Return {"ok": True, ...} or {"ok": False, "error": "..."} so the UI never hangs on an exception."""
    try:
        data = fn(*args) or {}
        return {"ok": True, **data}
    except Exception as e:  # shown to the user in the window
        log.exception("Error in %s", getattr(fn, "__name__", fn))
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


class Api:
    def __init__(self):
        # Attributes starting with "_" are not exposed to JavaScript.
        self._window = None
        self._summarizer = Summarizer()
        self._transcriber = Transcriber()
        self._recorder = Recorder()
        self._live = None  # LiveTranscriber while a recording is running

    # ---------- helpers ----------
    def _emit(self, event: str, data):
        if self._window:
            self._window.evaluate_js(f"window.onBackend({json.dumps(event)}, {json.dumps(data)})")

    # ---------- state ----------
    def _get_state(self):
        sample = config.SAMPLES_DIR / "meeting.txt"
        return {
            "models": [
                {"key": k, "label": m["label"], "size_gb": m["size_gb"], "downloaded": config.model_path(k).exists()}
                for k, m in config.LLM_MODELS.items()
            ],
            "default_model": config.DEFAULT_MODEL,
            "loaded": self._summarizer.model_key,
            "whisper": [
                {"size": s, "size_gb": gb, "downloaded": self._transcriber.is_downloaded(s)}
                for s, gb in config.WHISPER_SIZES.items()
            ],
            "default_whisper": config.DEFAULT_WHISPER,
            "spoken_languages": config.SPOKEN_LANGUAGES,
            **self._microphones(),
            "gpu": gpu_offload_supported(),
            "models_dir": str(config.MODELS_DIR),
            "sample": sample.read_text(encoding="utf-8") if sample.exists() else "",
        }

    @staticmethod
    def _microphones():
        try:
            return list_microphones()
        except Exception as e:  # no audio stack: the window still opens, Record shows the error
            log.warning("Could not list microphones: %s", e)
            return {"microphones": [], "default_microphone": ""}

    # ---------- language model ----------
    def _download_model(self, key: str):
        last = [0.0]

        def progress(done, total):
            now = time.time()
            if now - last[0] > 0.25 or done == total:
                last[0] = now
                self._emit("download", {"key": key, "done": done, "total": total})

        download_llm(key, progress)
        return {"key": key}

    def _load_model(self, key: str):
        self._emit("status", {"target": "model", "text": f"Loading {config.LLM_MODELS[key]['label']}…"})
        return self._summarizer.load(key)

    def _summarize(self, text: str, style: str, language: str):
        buffer, last = [], [time.time()]

        def flush():
            if buffer:
                self._emit("token", "".join(buffer))
                buffer.clear()

        def on_token(delta):
            buffer.append(delta)
            if time.time() - last[0] > 0.05:  # batch UI updates, 20 per second max
                last[0] = time.time()
                flush()

        stats = self._summarizer.summarize(
            text, style, language,
            on_token=on_token,
            on_status=lambda s: self._emit("status", {"target": "summary", "text": s}),
        )
        flush()
        return stats

    # ---------- speech to text ----------
    def _transcribe(self, audio, whisper_size: str, spoken: str = "auto", vocabulary: str = ""):
        if not self._transcriber.is_downloaded(whisper_size):
            gb = config.WHISPER_SIZES.get(whisper_size, 0)
            self._emit("status", {"target": "asr",
                                  "text": f"Downloading Whisper {whisper_size} ({gb:.2f} GB, first time only)…"})
        self._emit("status", {"target": "asr", "text": "Transcribing…"})
        t0, last = time.time(), [0.0]

        def progress(fraction):
            if time.time() - last[0] > 0.5:
                last[0] = time.time()
                elapsed = time.time() - t0
                left = f", about {elapsed / fraction - elapsed:.0f} s left" if fraction > 0.05 else ""
                self._emit("status", {"target": "asr", "text": f"Transcribing… {fraction:.0%}{left}"})

        return self._transcriber.transcribe(audio, whisper_size, spoken, on_progress=progress, vocabulary=vocabulary)

    def _start_recording(self, microphone: str = "", whisper_size: str = config.DEFAULT_WHISPER,
                         spoken: str = "auto", vocabulary: str = ""):
        if self._live:  # a previous recording that never got stopped
            self._live.cancel()
        self._recorder.start(microphone or None)
        # Transcribe in the background while recording, so Stop only has the last few seconds left.
        self._live = LiveTranscriber(self._transcriber, self._recorder, whisper_size, spoken,
                                     on_progress=lambda s: self._emit("asr_live", {"seconds": s}),
                                     vocabulary=vocabulary)
        return {"microphone": self._recorder.device_name}

    def _stop_recording(self):
        live, self._live = self._live, None
        try:
            audio = self._recorder.stop()  # raises if the microphone recorded only silence
            if audio.size < 16000 * 0.5:
                raise ValueError("The recording is too short.")
        except Exception:
            if live:
                live.cancel()
            raise
        self._emit("status", {"target": "asr", "text": "Finishing the transcription…"})
        return live.finish()

    def _transcribe_file(self, whisper_size: str, spoken: str = "auto", vocabulary: str = ""):
        dialog = getattr(webview, "FileDialog", None)
        dialog_type = dialog.OPEN if dialog else webview.OPEN_DIALOG
        paths = self._window.create_file_dialog(
            dialog_type,
            file_types=("Audio or video (*.mp3;*.wav;*.m4a;*.ogg;*.flac;*.mp4;*.webm)", "All files (*.*)"),
        )
        if not paths:
            return {"cancelled": True}
        path = paths[0] if isinstance(paths, (list, tuple)) else paths
        return {**self._transcribe(path, whisper_size, spoken, vocabulary), "file": str(path)}

    # ---------- methods callable from JavaScript ----------
    def get_state(self):
        return _safe(self._get_state)

    def download_model(self, key: str):
        return _safe(self._download_model, key)

    def load_model(self, key: str):
        return _safe(self._load_model, key)

    def summarize(self, text: str, style: str, language: str):
        return _safe(self._summarize, text, style, language)

    def start_recording(self, microphone: str = "", whisper_size: str = config.DEFAULT_WHISPER, spoken: str = "auto",
                        vocabulary: str = ""):
        return _safe(self._start_recording, microphone, whisper_size, spoken, vocabulary)

    def stop_recording(self):
        return _safe(self._stop_recording)

    def transcribe_file(self, whisper_size: str, spoken: str = "auto", vocabulary: str = ""):
        return _safe(self._transcribe_file, whisper_size, spoken, vocabulary)

    def stop(self):
        self._summarizer.stop()
        return {"ok": True}


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    log.info("Starting Local Notes (models folder: %s)", config.MODELS_DIR)
    api = Api()
    window = webview.create_window(
        "Local Notes",
        url=str(config.UI_DIR / "index.html"),
        js_api=api,
        width=1200,
        height=820,
        min_size=(760, 560),
    )
    api._window = window
    webview.start(debug=False)


if __name__ == "__main__":
    main()
