"""Summarization with a small language model running locally through llama.cpp."""

import logging
import re
import sys
import threading
import time
from typing import Callable, Optional

from . import config

log = logging.getLogger("local_notes")
# Let llama.cpp print its loading/timing details in the terminal. Packaged windowed apps have no terminal.
VERBOSE = sys.stderr is not None

BASE_INSTRUCTIONS = (
    "You summarize notes, meetings and lectures accurately. "
    "Only use facts that appear in the text, and keep who does what exactly as in the text. "
    "Do not add a title, a preamble or a closing remark."
)

# Headings for meeting minutes, so a French summary doesn't get English section titles.
MEETING_HEADINGS = {
    "French": ("Résumé", "Décisions", "Actions à mener", "Aucune"),
    "Spanish": ("Resumen", "Decisiones", "Tareas", "Ninguna"),
    "German": ("Zusammenfassung", "Entscheidungen", "Aufgaben", "Keine"),
    "Chinese": ("摘要", "决定", "待办事项", "无"),
}


def style_instruction(style: str, language: str, words: int) -> str:
    """The format request, sized to the input: 7 bullets for a 60-word note pushes small models to pad."""
    if style == "bullets":
        n = "2 to 4" if words < 150 else "4 to 6" if words < 400 else "6 to 10"
        return (f"Summarize the text above as a list of {n} key points. Put each point on its own line, "
                "starting with '- ' followed by one short sentence. Output only the list.")
    if style == "paragraph":
        n = "2 to 3" if words < 150 else "3 to 5"
        return f"Summarize the text above in a single paragraph of {n} sentences. Do not use a list or a title."
    summary, decisions, actions, none = MEETING_HEADINGS.get(language, ("Summary", "Decisions", "Action items", "None"))
    return (
        "Write meeting minutes for the text above, using exactly this layout:\n"
        f"### {summary}\n(2 or 3 sentences; end with the date of the next meeting if one is given)\n"
        f"### {decisions}\n- (one decision per line)\n"
        f"### {actions}\n- (Person: task, with the deadline if one is given)\n"
        f"If there are no decisions or no tasks, write '- {none}' under that heading."
    )


# Common short words, to tell which language a text is in when the output language is "same as input".
# Small models told "answer in the same language" often drift to English; naming the language works.
_STOPWORDS = {
    "French": "le la les des une est et que qui pour pas dans sur avec il elle nous vous on ce cette du au".split(),
    "English": "the and is are to of in that for with on this it we you was have be not".split(),
    "Spanish": "el la los las una es y que para con por del se no lo como pero muy".split(),
    "German": "der die das und ist nicht ich wir sie mit für auf ein eine zu den dem".split(),
}


def detect_language(text: str) -> Optional[str]:
    if re.search(r"[一-鿿]", text):
        return "Chinese"
    words = re.findall(r"[a-zà-ÿ']+", text.lower())[:400]
    scores = {lang: sum(w in sw for w in words) for lang, sw in _STOPWORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] >= 3 else None

N_CTX = 8192          # context window we allocate (tokens)
MAX_OUTPUT = 700      # max tokens generated per call
CHUNK_TOKENS = 6000   # longer inputs are summarized in parts, then combined


def gpu_offload_supported() -> bool:
    """True when llama-cpp-python was built with CUDA / Metal / Vulkan."""
    try:
        import llama_cpp
        return bool(llama_cpp.llama_supports_gpu_offload())
    except Exception:
        return False


def split_text(text: str, max_chars: int) -> list[str]:
    """Split on blank lines, keeping each part under max_chars."""
    if len(text) <= max_chars:
        return [text]
    parts, current = [], ""
    for para in text.split("\n\n"):
        if current and len(current) + len(para) + 2 > max_chars:
            parts.append(current)
            current = ""
        if len(para) > max_chars:
            parts.extend(para[i:i + max_chars] for i in range(0, len(para), max_chars))
        else:
            current = f"{current}\n\n{para}" if current else para
    if current:
        parts.append(current)
    return parts


EXTRACT = "Extract the important facts, decisions and action items from this part of a longer text as terse bullets."


def build_prompt(instruction: str, language: Optional[str], text: str) -> str:
    lang = f"Write your answer in {language}." if language else "Write your answer in the same language as the text."
    # Everything goes in the user message (Gemma's chat template has no system role), and the format request
    # comes last, right before the answer: small models follow the most recent instruction best.
    return f"{BASE_INSTRUCTIONS}\n\nText:\n\"\"\"\n{text}\n\"\"\"\n\n{instruction} {lang}"


def clean_output(text: str) -> str:
    """Drop empty bullets ('- ' alone on a line) that small models sometimes start with."""
    return "\n".join(line for line in text.splitlines() if line.strip() not in ("-", "*", "•")).strip()


class Summarizer:
    def __init__(self):
        self.llm = None
        self.model_key: Optional[str] = None
        self.stop_event = threading.Event()
        self._lock = threading.Lock()  # llama.cpp contexts are not thread-safe

    def load(self, key: str, n_threads: Optional[int] = None) -> dict:
        path = config.model_path(key)
        if not path.exists():
            raise FileNotFoundError(f"{path.name} is not downloaded yet. Run: python cli.py download {key}")
        size_gb = path.stat().st_size / 1e9
        expected_gb = config.LLM_MODELS[key]["size_gb"]
        if size_gb < expected_gb * 0.95:
            raise ValueError(
                f"{path.name} is only {size_gb:.2f} GB of {expected_gb:.2f} GB: the download is incomplete. "
                f"Delete it from {config.MODELS_DIR} and download it again."
            )

        log.info("Importing llama.cpp...")
        t_import = time.perf_counter()
        from llama_cpp import Llama
        log.info("llama.cpp imported in %.2f s", time.perf_counter() - t_import)

        with self._lock:
            self.llm = None  # free the previous model before loading the next
            log.info("Loading %s (%.2f GB)...", path.name, size_gb)
            t0 = time.perf_counter()
            self.llm = Llama(
                model_path=str(path),
                n_ctx=N_CTX,
                n_gpu_layers=-1,   # offload everything if a GPU build is installed; ignored on CPU builds
                n_threads=n_threads,
                verbose=VERBOSE,
            )
            self.model_key = key
            seconds = round(time.perf_counter() - t0, 2)
            log.info("Model loaded in %s s", seconds)
            return {"model": key, "load_seconds": seconds}

    def count_tokens(self, text: str) -> int:
        return len(self.llm.tokenize(text.encode("utf-8"), add_bos=False))

    def _generate(self, prompt: str, on_token: Optional[Callable[[str], None]]) -> tuple[str, int]:
        stream = self.llm.create_chat_completion(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=MAX_OUTPUT,
            stream=True,
        )
        text, n_tokens = "", 0
        for chunk in stream:
            if self.stop_event.is_set():
                break
            delta = chunk["choices"][0]["delta"].get("content") or ""
            if delta:
                text += delta
                n_tokens += 1  # one streamed chunk = one generated token
                if on_token:
                    on_token(delta)
        return text, n_tokens

    def summarize(
        self,
        text: str,
        style: str = "bullets",
        language: str = "same",
        on_token: Optional[Callable[[str], None]] = None,
        on_status: Optional[Callable[[str], None]] = None,
    ) -> dict:
        if self.llm is None:
            raise RuntimeError("No model loaded.")
        text = text.strip()
        if not text:
            raise ValueError("The text is empty.")

        self.stop_event.clear()
        with self._lock:
            t0 = time.perf_counter()
            input_tokens = self.count_tokens(text)
            generated = 0
            material = text
            parts = [text]
            if language == "same":
                language = detect_language(text)  # None if unsure: the prompt then says "same as the text"
            words = len(text.split())

            if input_tokens > CHUNK_TOKENS:
                chars_per_token = len(text) / input_tokens
                parts = split_text(text, int(CHUNK_TOKENS * chars_per_token * 0.9))
                notes = []
                for i, part in enumerate(parts, 1):
                    if self.stop_event.is_set():
                        break
                    if on_status:
                        on_status(f"Reading part {i} of {len(parts)}…")
                    note, n = self._generate(build_prompt(EXTRACT, language, part), None)
                    notes.append(note)
                    generated += n
                material = "\n".join(notes)

            summary = ""
            if not self.stop_event.is_set():
                if on_status:
                    on_status("Writing the summary…")
                instruction = style_instruction(style, language, words)
                summary, n = self._generate(build_prompt(instruction, language, material), on_token)
                summary = clean_output(summary)
                generated += n

            seconds = time.perf_counter() - t0
            return {
                "summary": summary,
                "input_tokens": input_tokens,
                "output_tokens": generated,
                "seconds": round(seconds, 2),
                "tokens_per_second": round(generated / seconds, 1) if seconds else 0,
                "parts": len(parts),
                "stopped": self.stop_event.is_set(),
                "model": self.model_key,
            }

    def stop(self):
        self.stop_event.set()
