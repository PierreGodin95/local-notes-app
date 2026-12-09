"""Speech-to-text with Whisper (faster-whisper), plus microphone recording."""

import logging
import os
import threading
import time
from typing import Callable, Optional, Union

import numpy as np

from . import config
from .download import download_whisper

log = logging.getLogger("local_notes")

SAMPLE_RATE = 16000  # Whisper expects 16 kHz mono audio
CPU_THREADS = max(4, (os.cpu_count() or 8) // 2)  # physical cores; hyper-threads don't help here


class Transcriber:
    def __init__(self):
        self._models = {}
        self._lock = threading.Lock()

    @staticmethod
    def is_downloaded(size: str) -> bool:
        return (config.whisper_path(size) / "model.bin").exists()

    def _load(self, size: str):
        from faster_whisper import WhisperModel

        if size not in self._models:
            path = download_whisper(size)  # no-op when already on disk
            # Default is 4 threads; one per physical core is ~1.4x faster on an 8-core CPU.
            self._models[size] = WhisperModel(str(path), device="cpu", compute_type="int8", cpu_threads=CPU_THREADS)
        return self._models[size]

    def transcribe(self, audio: Union[str, np.ndarray], size: str = config.DEFAULT_WHISPER,
                   language: Optional[str] = None, on_progress: Optional[Callable[[float], None]] = None,
                   vocabulary: Optional[str] = None) -> dict:
        """`audio` is a file path (mp3, wav, m4a, mp4…) or a 16 kHz float32 mono array.

        on_progress(fraction) is called as segments come out. vocabulary is a short list of names and terms
        ("Sophie, Android, RuBisCO"); in testing it halved errors on jargon. Don't pass previous transcript text
        here instead: that made Whisper skip sentences resembling it.
        """
        with self._lock:
            model = self._load(size)
            t0 = time.perf_counter()
            segments, info = model.transcribe(
                audio,
                language=None if language in (None, "", "auto") else language,
                beam_size=5,  # explore 5 hypotheses instead of greedy decoding: fewer wrong words
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 500, "speech_pad_ms": 300},  # don't clip word edges
                initial_prompt=(vocabulary or "").strip() or None,
            )
            texts = []
            for seg in segments:  # segments are generated lazily: this loop is where the work happens
                texts.append(seg.text.strip())
                if on_progress and info.duration:
                    on_progress(min(seg.end / info.duration, 1.0))
            text = " ".join(texts).strip()
            return {
                "text": text,
                "language": info.language,
                "audio_seconds": round(info.duration, 1),
                "seconds": round(time.perf_counter() - t0, 2),
            }


def _resample(audio: np.ndarray, src_rate: int, dst_rate: int = SAMPLE_RATE) -> np.ndarray:
    if src_rate == dst_rate or audio.size == 0:
        return audio.astype(np.float32)
    if src_rate % dst_rate == 0:  # 48 kHz, 32 kHz…: average each block (a simple low-pass) to avoid aliasing
        k = src_rate // dst_rate
        n = audio.size // k * k
        return audio[:n].reshape(-1, k).mean(axis=1).astype(np.float32)
    n_out = int(round(audio.size * dst_rate / src_rate))
    x_old = np.linspace(0.0, 1.0, num=audio.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


# Inputs that are not a real microphone: virtual mixers that stay silent unless their app routes audio
# into them (SteelSeries Sonar, Voicemeeter, VB-Cable…) and loopbacks that record the speakers.
_VIRTUAL = ("sonar", "voicemeeter", "vb-audio", "cable output", "stereo mix", "mixage stéréo",
            "mappeur de sons", "sound mapper", "pilote de capture audio principal", "primary sound capture")
SILENCE_PEAK = 0.002  # a real microphone always picks up more than this, even in a quiet room


def _is_virtual(name: str) -> bool:
    n = name.lower()
    return any(v in n for v in _VIRTUAL)


def _input_devices() -> list[tuple[int, dict]]:
    """Input devices of one host API, so each microphone is listed once (WASAPI on Windows)."""
    import sounddevice as sd

    devices = list(enumerate(sd.query_devices()))
    apis = sd.query_hostapis()
    preferred = next((i for i, a in enumerate(apis) if "WASAPI" in a["name"]), sd.default.hostapi)
    return [(i, d) for i, d in devices if d["hostapi"] == preferred and d["max_input_channels"] > 0]


def list_microphones() -> dict:
    """Microphone names for the UI, and which one to use by default."""
    import sounddevice as sd

    names = [d["name"] for _, d in _input_devices()]
    try:
        system_default = sd.query_devices(kind="input")["name"]
    except Exception:
        system_default = ""
    # The Windows default, unless it is a virtual device; then the first real microphone.
    default = next((n for n in names if system_default and (n.startswith(system_default) or system_default.startswith(n))
                    and not _is_virtual(n)), None)
    default = default or next((n for n in names if not _is_virtual(n)), names[0] if names else "")
    return {"microphones": names, "default_microphone": default}


def _find_device(name: Optional[str]) -> Optional[int]:
    if not name:
        return None
    return next((i for i, d in _input_devices() if d["name"] == name), None)


class Recorder:
    """Records a microphone into memory."""

    def __init__(self):
        self._stream = None
        self._frames: list[np.ndarray] = []
        self._rate = SAMPLE_RATE
        self._t0 = 0.0
        self._drained = 0  # how many frames drain() has already handed out
        self.device_name = ""

    @property
    def rate(self) -> int:
        return self._rate

    def drain(self) -> np.ndarray:
        """Audio recorded since the last call, at the device's own rate (see `rate`)."""
        end = len(self._frames)  # the callback only appends, so this slice is stable
        new = self._frames[self._drained:end]
        self._drained = end
        return np.concatenate(new) if new else np.zeros(0, dtype=np.float32)

    @property
    def recording(self) -> bool:
        return self._stream is not None

    def _callback(self, indata, frames, time_info, status):
        self._frames.append(indata[:, 0].copy())

    def start(self, microphone: Optional[str] = None):
        import sounddevice as sd

        if self.recording:
            return
        self._frames = []
        self._drained = 0
        device = _find_device(microphone)  # None = Windows default
        info = sd.query_devices(device if device is not None else sd.default.device[0])
        self.device_name = info["name"]
        try:
            self._rate = SAMPLE_RATE
            self._stream = sd.InputStream(device=device, samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                                          callback=self._callback)
        except Exception:
            # Most microphones (and all WASAPI devices) refuse 16 kHz: record at their native rate, resample after.
            self._rate = int(info["default_samplerate"])
            self._stream = sd.InputStream(device=device, samplerate=self._rate, channels=1, dtype="float32",
                                          callback=self._callback)
        self._stream.start()
        self._t0 = time.time()

    def stop(self) -> np.ndarray:
        if not self.recording:
            return np.zeros(0, dtype=np.float32)
        self._stream.stop()
        self._stream.close()
        self._stream = None
        audio = np.concatenate(self._frames) if self._frames else np.zeros(0, dtype=np.float32)
        peak = float(np.abs(audio).max()) if audio.size else 0.0
        log.info("Recorded %.1f s from %s at %d Hz, peak level %.4f",
                 audio.size / self._rate, self.device_name, self._rate, peak)
        if audio.size and peak < SILENCE_PEAK:
            raise ValueError(
                f"“{self.device_name}” recorded only silence. Pick another microphone in the list, "
                "or check Windows Settings → System → Sound → Input."
            )
        return _resample(audio, self._rate)

    def elapsed(self) -> float:
        return time.time() - self._t0 if self.recording else 0.0


class LiveTranscriber:
    """Transcribes a recording in ~30 s pieces while it is still going.

    When the user presses Stop only the last piece is left, so the wait no longer grows with the
    length of the recording (as long as Whisper runs faster than real time, which it does on CPU).
    """

    CHUNK_S = 30.0   # transcribe once this much audio is waiting
    SEARCH_S = 5.0   # cut in the quietest moment of the last 5 s of a piece, not in the middle of a word
    WINDOW_S = 0.2

    def __init__(self, transcriber: Transcriber, recorder: Recorder, size: str, language: Optional[str] = None,
                 on_progress: Optional[Callable[[float], None]] = None, vocabulary: Optional[str] = None):
        self._t = transcriber
        self._vocab = vocabulary
        self._rec = recorder
        self._size = size
        self._lang = None if language in (None, "", "auto") else language
        self._on_progress = on_progress
        self._texts: list[str] = []
        self._native = np.zeros(0, dtype=np.float32)  # audio not transcribed yet, at the device's rate
        self._done_s = 0.0
        self._error: Optional[BaseException] = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="live-transcriber", daemon=True)
        self._thread.start()

    # ---------- worker thread ----------
    def _run(self):
        try:
            with self._t._lock:
                self._t._load(self._size)  # load (or download) Whisper now, not 30 s into the recording
            while not self._stop.wait(1.0):
                self._pull()
                rate = self._rec.rate
                while self._native.size >= self.CHUNK_S * rate and not self._stop.is_set():
                    cut = self._cut_point(rate)
                    piece, self._native = self._native[:cut], self._native[cut:]
                    self._transcribe(piece, rate)
        except BaseException as e:  # re-raised in finish(), on the caller's thread
            self._error = e

    def _pull(self):
        new = self._rec.drain()
        if new.size:
            self._native = np.concatenate([self._native, new])

    def _cut_point(self, rate: int) -> int:
        start, end, win = int((self.CHUNK_S - self.SEARCH_S) * rate), int(self.CHUNK_S * rate), int(self.WINDOW_S * rate)
        tail = self._native[start:end]
        n = tail.size // win
        energy = (tail[: n * win].reshape(n, win) ** 2).mean(axis=1)
        return start + int(energy.argmin()) * win + win // 2

    def _transcribe(self, native: np.ndarray, rate: int):
        # Only the user's vocabulary as prompt, never the previous text: that made Whisper skip similar sentences.
        r = self._t.transcribe(_resample(native, rate), self._size, self._lang, vocabulary=self._vocab)
        if r["text"]:
            self._texts.append(r["text"])
            if self._lang is None:
                self._lang = r["language"]  # keep the detected language for the next pieces
        self._done_s += native.size / rate
        log.info("Live transcription: %.0f s done (%s)", self._done_s, r["language"])
        if self._on_progress:
            self._on_progress(self._done_s)

    # ---------- caller ----------
    def finish(self) -> dict:
        """Call after the recorder has stopped: transcribes what is left and returns the whole text."""
        t0 = time.perf_counter()
        self._stop.set()
        self._thread.join()  # waits for the piece in progress, if any
        if self._error:
            raise self._error
        self._pull()
        if self._native.size:
            self._transcribe(self._native, self._rec.rate)
            self._native = np.zeros(0, dtype=np.float32)
        return {
            "text": " ".join(self._texts).strip(),
            "language": self._lang or "?",
            "audio_seconds": round(self._done_s, 1),
            "seconds": round(time.perf_counter() - t0, 2),  # the wait after Stop
        }

    def cancel(self):
        self._stop.set()  # the worker exits after the piece in progress; its result is dropped
