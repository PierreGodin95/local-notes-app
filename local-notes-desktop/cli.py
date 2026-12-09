"""Command-line tools: download models, summarize a text file, transcribe audio.

Examples
  python cli.py models
  python cli.py download llama-1b --whisper base
  python cli.py summarize samples/meeting.txt --style meeting
  python cli.py transcribe recording.m4a --summarize
  python cli.py check
"""

import argparse
import logging
import platform
import sys
import time
from pathlib import Path

from local_notes import config


def _bar(done: int, total: int):
    if total:
        pct = done / total
        filled = int(pct * 30)
        sys.stdout.write(f"\r  [{'#' * filled}{'.' * (30 - filled)}] {pct:6.1%}  {done / 1e9:.2f}/{total / 1e9:.2f} GB")
    else:
        sys.stdout.write(f"\r  {done / 1e9:.2f} GB")
    sys.stdout.flush()


def cmd_models(args):
    from local_notes.asr import Transcriber
    print(f"Models folder: {config.MODELS_DIR}\n")
    for key, m in config.LLM_MODELS.items():
        status = "downloaded" if config.model_path(key).exists() else "not downloaded"
        print(f"  {key:9} {m['label']:24} {m['size_gb']:.2f} GB   {status}")
    for size in config.WHISPER_SIZES:
        status = "downloaded" if Transcriber.is_downloaded(size) else "not downloaded"
        print(f"  whisper   {size:24} {config.WHISPER_SIZES[size]:.2f} GB   {status}")


def cmd_download(args):
    from local_notes.download import download_llm, download_whisper
    keys = list(config.LLM_MODELS) if args.model == "all" else [args.model]
    for key in keys:
        print(f"Downloading {config.LLM_MODELS[key]['label']} -> {config.model_path(key)}")
        download_llm(key, _bar)
        print("\n  done")
    if args.whisper:
        print(f"Downloading Whisper {args.whisper} -> {config.whisper_path(args.whisper)}")
        download_whisper(args.whisper)
        print("  done")


def cmd_check(args):
    """Test llama.cpp on its own, outside the window."""
    print(f"Python    {sys.version.split()[0]}  ({sys.executable})")
    print(f"Platform  {platform.platform()}")

    t0 = time.perf_counter()
    try:
        import llama_cpp
    except Exception as e:
        print(f"\nimport llama_cpp FAILED: {type(e).__name__}: {e}")
        print("Reinstall it with the pip command in README step 3:")
        print("  pip install --prefer-binary llama-cpp-python "
              "--extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu")
        sys.exit(1)
    print(f"llama_cpp {llama_cpp.__version__}  (imported in {time.perf_counter() - t0:.2f} s)")
    try:
        print(f"GPU offload supported: {bool(llama_cpp.llama_supports_gpu_offload())}")
        print(f"CPU features: {llama_cpp.llama_print_system_info().decode()}")
    except OSError as e:
        print(f"\nllama.cpp crashed in native code: {e}")
        if "0xc000001d" in str(e).lower():
            print("This is an illegal-instruction error: this llama.cpp build uses CPU instructions (often AVX-512)")
            print("that your processor does not have. Rebuild it for your CPU (needs Visual Studio C++ and CMake):")
            print('  $env:CMAKE_ARGS="-DGGML_NATIVE=ON"; pip install --force-reinstall --no-deps --no-cache-dir '
                  "--no-binary llama-cpp-python llama-cpp-python")
        sys.exit(1)

    path = config.model_path(args.model)
    expected = config.LLM_MODELS[args.model]["size_gb"]
    if not path.exists():
        print(f"\nModel file {path} is missing. Run: python cli.py download {args.model}")
        sys.exit(1)
    size = path.stat().st_size / 1e9
    status = "OK" if size >= expected * 0.95 else "INCOMPLETE"
    print(f"\nModel file {path.name}: {size:.2f} GB (expected {expected:.2f} GB)  {status}")

    from local_notes.llm import Summarizer
    s = Summarizer()
    print("\nLoading the model…", flush=True)
    info = s.load(args.model)
    print(f"Loaded in {info['load_seconds']} s")

    text = "The team moved the launch to Friday. Anna will send the slides on Thursday."
    print("\nSummarizing a test sentence…", flush=True)
    stats = s.summarize(text, "paragraph", "English")
    print(f"\n{stats['output_tokens']} tokens in {stats['seconds']} s ({stats['tokens_per_second']} tok/s)")
    print(f"Output: {stats.get('summary', '').strip()}")
    print("\nllama.cpp works.")


def _summarize(text: str, args):
    from local_notes.llm import Summarizer, gpu_offload_supported
    s = Summarizer()
    print(f"Loading {args.model} ({'GPU offload' if gpu_offload_supported() else 'CPU'})…", file=sys.stderr)
    info = s.load(args.model)
    print(f"  loaded in {info['load_seconds']} s\n", file=sys.stderr)
    stats = s.summarize(
        text, args.style, args.lang,
        on_token=lambda d: (sys.stdout.write(d), sys.stdout.flush()),
        on_status=lambda m: print(m, file=sys.stderr),
    )
    print(
        f"\n\n[{stats['model']}] {stats['input_tokens']} input tokens, {stats['output_tokens']} generated, "
        f"{stats['seconds']} s, {stats['tokens_per_second']} tok/s, {stats['parts']} part(s)",
        file=sys.stderr,
    )


def cmd_summarize(args):
    text = Path(args.file).read_text(encoding="utf-8")
    _summarize(text, args)


def cmd_transcribe(args):
    from local_notes.asr import Transcriber
    print(f"Transcribing {args.file} with Whisper {args.whisper}…", file=sys.stderr)
    r = Transcriber().transcribe(args.file, args.whisper, args.spoken, vocabulary=args.vocab)
    print(f"  {r['audio_seconds']} s of audio ({r['language']}) in {r['seconds']} s\n", file=sys.stderr)
    print(r["text"])
    if args.summarize:
        print("\n--- Summary ---\n")
        _summarize(r["text"], args)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser(description="Local Notes command-line tools")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("models", help="show which models are downloaded").set_defaults(fn=cmd_models)

    d = sub.add_parser("download", help="download a language model (and optionally Whisper)")
    d.add_argument("model", choices=[*config.LLM_MODELS, "all"])
    d.add_argument("--whisper", choices=list(config.WHISPER_SIZES), help="also download this Whisper size")
    d.set_defaults(fn=cmd_download)

    def add_llm_options(sp):
        sp.add_argument("--model", default=config.DEFAULT_MODEL, choices=list(config.LLM_MODELS))
        sp.add_argument("--style", default="bullets", choices=["bullets", "paragraph", "meeting"])
        sp.add_argument("--lang", default="same", help='"same", "English", "French", …')

    s = sub.add_parser("summarize", help="summarize a .txt file")
    s.add_argument("file")
    add_llm_options(s)
    s.set_defaults(fn=cmd_summarize)

    t = sub.add_parser("transcribe", help="transcribe an audio/video file")
    t.add_argument("file")
    t.add_argument("--whisper", default=config.DEFAULT_WHISPER, choices=list(config.WHISPER_SIZES))
    t.add_argument("--spoken", default="auto", choices=list(config.SPOKEN_LANGUAGES),
                   help="language spoken in the audio (default: detect)")
    t.add_argument("--vocab", default="", help='names and terms said in the audio, e.g. "Sophie, Android, RuBisCO"')
    t.add_argument("--summarize", action="store_true", help="also summarize the transcript")
    add_llm_options(t)
    t.set_defaults(fn=cmd_transcribe)

    c = sub.add_parser("check", help="test that llama.cpp loads the model and generates text")
    c.add_argument("--model", default=config.DEFAULT_MODEL, choices=list(config.LLM_MODELS))
    c.set_defaults(fn=cmd_check)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
