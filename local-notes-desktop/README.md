# Local Notes

A desktop app that summarizes meetings, lectures and notes **entirely on your computer**.
You record audio or paste a text, Whisper turns speech into text, and a small language model
(Llama 3.2 1B/3B or Gemma 2 2B) writes the summary through **llama.cpp**. After a one-time model
download, it works with no internet connection.

```
 Microphone / audio file ──► Whisper (faster-whisper) ──┐
                                                         ├──► llama.cpp + small LLM ──► Summary
 Pasted text ────────────────────────────────────────────┘
```

The commands below are for **Windows 10/11 in PowerShell** (the terminal VS Code opens by default).
macOS and Linux differences are at the end.

---

## 1. Install the tools (once)

| What | Why | Command (PowerShell) |
|---|---|---|
| Python 3.12 | runs the app | `winget install -e --id Python.Python.3.12` |
| VS Code | to read and run the code | `winget install -e --id Microsoft.VisualStudioCode` |
| VS Code Python extension | run/debug button, interpreter picker | `code --install-extension ms-python.python` |

Use **Python 3.11 or 3.12**. Newer versions may not have prebuilt llama.cpp packages yet, and pip
would then try to compile it.

If you install Python from python.org instead, tick **"Add python.exe to PATH"**.
Close and reopen the terminal after installing.

Windows 10/11 already include the **Edge WebView2** runtime that draws the window. If the app
says it is missing: `winget install -e --id Microsoft.EdgeWebView2Runtime`.

## 2. Open the project in VS Code

Unzip the folder, then either:

```powershell
cd path\to\local-notes-desktop
code .
```

or use **File → Open Folder…**. Open a terminal inside VS Code with **Ctrl + `**.

## 3. Create a virtual environment and install the packages

Run these in the VS Code terminal, from the project folder:

```powershell
# create an isolated Python environment in .venv
py -3.12 -m venv .venv

# activate it (your prompt will start with "(.venv)")
.\.venv\Scripts\Activate.ps1

# upgrade pip
python -m pip install --upgrade pip

# 1) llama.cpp bindings, prebuilt for CPU (no C++ compiler needed)
pip install --prefer-binary llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu

# 2) everything else
pip install -r requirements.txt
```

If activation fails with *"running scripts is disabled on this system"*, run this once, then activate again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Then tell VS Code to use this environment: **Ctrl + Shift + P → "Python: Select Interpreter" → `.venv`**.

## 4. Download the models (once, about 1 GB)

```powershell
python cli.py download llama-1b --whisper base
```

Files go into the `models\` folder. Other options:

```powershell
python cli.py models               # what is downloaded
python cli.py download gemma-2b    # Gemma 2 2B   (1.71 GB)
python cli.py download llama-3b    # Llama 3.2 3B (2.02 GB)
python cli.py download all
```

You can also skip this step: the app has a **Download** button, and Whisper downloads itself the
first time you record.

## 5. Run the app

```powershell
python app.py
```

Or press **F5** in VS Code and pick **"Run Local Notes (desktop app)"**.

In the window: **Load model → Load sample → Summarize**. Use **● Record** to dictate, or **Audio file**
to transcribe an mp3/m4a/wav/mp4.

### The offline demo

1. Start the app and load the model once.
2. Turn off Wi-Fi (the chip in the top right switches to **offline**).
3. Paste a text and press **Summarize**: the summary still appears.

## 6. Command-line tools (handy for testing and measuring)

```powershell
python cli.py summarize samples\meeting.txt --style meeting
python cli.py summarize samples\meeting.txt --model llama-3b --lang French
python cli.py transcribe my_lecture.m4a --whisper base --summarize
```

Each run prints the load time, the number of tokens, the duration and the **tokens per second**,
so you can compare 1B vs 3B or CPU vs GPU for your "measure and optimize" step.

---

## How the code is organized

```
local-notes-desktop/
├── app.py                  desktop window (pywebview) + the Api class JavaScript calls
├── cli.py                  command-line tools: models, download, summarize, transcribe
├── local_notes/
│   ├── config.py           model list (repo, file, size) and folder paths
│   ├── download.py         one-time model downloads (resumable, standard library only)
│   ├── llm.py              Summarizer: loads a GGUF model with llama.cpp, builds prompts,
│   │                       splits long texts into parts, streams tokens
│   └── asr.py              Transcriber (Whisper) and Recorder (microphone)
├── ui/
│   ├── index.html          the interface
│   ├── style.css
│   └── app.js              buttons, streaming display, calls into Python
├── samples/meeting.txt     example transcript for the demo
├── models/                 created on first download (not in git)
└── requirements.txt
```

**How Python and the interface talk.** `app.py` opens a native window showing `ui/index.html`.
JavaScript calls Python with `await window.pywebview.api.summarize(text, style, lang)`. While the
model generates, Python pushes each new piece of text back with
`window.onBackend("token", "...")`, which is why the summary appears word by word.

**Where llama.cpp comes in.** `local_notes/llm.py` creates `Llama(model_path=..., n_ctx=8192, n_gpu_layers=-1)`
and calls `create_chat_completion(..., stream=True)`. The model's own chat template (stored inside the
GGUF file) formats the prompt. Texts longer than about 6,000 tokens are summarized in parts, then
the part summaries are combined.

**Things to tweak.** Prompts and summary styles are at the top of `llm.py`. Models are in `config.py`:
any GGUF instruct model from Hugging Face works if you add an entry.

---

## Optional: use an NVIDIA GPU

The CPU build is fast enough for 1B. With an NVIDIA card and the CUDA Toolkit 12.4 installed, you can
switch to a GPU build (the chip will show **llama.cpp · GPU**):

```powershell
pip install --force-reinstall --no-cache-dir --prefer-binary llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124
```

## Optional: build a standalone .exe

```powershell
pip install pyinstaller
pyinstaller --noconfirm --windowed --name LocalNotes --add-data "ui;ui" --add-data "samples;samples" --collect-all llama_cpp --collect-all faster_whisper --collect-all ctranslate2 app.py
```

The app ends up in `dist\LocalNotes\LocalNotes.exe`. Copy your `models\` folder next to the `.exe`
(or let the app download the models). Windows SmartScreen will warn because the app is not signed:
click **More info → Run anyway**.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| "Loading…" never finishes | Look at the terminal where the app runs: it logs each step and llama.cpp prints its own details. Then close the app and run `python cli.py check`, which tests llama.cpp alone and reports the model file size, load time and speed. |
| `pip` tries to build llama-cpp-python and fails with a CMake / compiler error | Use Python 3.11 or 3.12 and the `--prefer-binary ... /whl/cpu` command above. Otherwise install **Visual Studio Build Tools** with the "Desktop development with C++" workload: `winget install Microsoft.VisualStudio.2022.BuildTools`, then retry. |
| `DLL load failed` when importing llama_cpp or ctranslate2 | Install the Visual C++ runtime: `winget install -e --id Microsoft.VCRedist.2015+.x64` |
| Downloads fail or time out (for example in mainland China) | Use a Hugging Face mirror before downloading: `$env:HF_ENDPOINT="https://hf-mirror.com"`. For pip, add `-i https://pypi.tuna.tsinghua.edu.cn/simple`. |
| Download says 401 / 403 | Some repos need a free Hugging Face account: create a token at huggingface.co/settings/tokens, then `$env:HF_TOKEN="hf_..."`. |
| Microphone error | Windows Settings → Privacy & security → Microphone → allow desktop apps. |
| Summary is slow | Use Llama 3.2 1B, close heavy apps, or try the GPU build. Speed is shown under the summary. |
| Window is blank | Install WebView2 (step 1), or run `python app.py` from the terminal to see the error. |

---

## macOS and Linux

Same steps with these differences:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

- **macOS (Apple Silicon):** install the compiler tools with `xcode-select --install`, then
  `pip install llama-cpp-python` (it builds with Metal GPU support automatically), then
  `pip install -r requirements.txt`.
- **Linux:** `sudo apt install build-essential cmake libportaudio2`, then
  `pip install --prefer-binary llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu`,
  then `pip install -r requirements.txt "pywebview[qt]"`.
- Paths use `/` instead of `\`, for example `python cli.py summarize samples/meeting.txt`.
