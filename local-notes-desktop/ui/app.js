// Front-end logic. Python methods are called with `api().<name>(...)` (they return promises),
// and Python pushes live events to `window.onBackend(event, data)`.

const $ = (id) => document.getElementById(id);
const api = () => window.pywebview.api;
const src = $("src"), out = $("out");

let state = null;        // what get_state() returned
let summaryText = "";    // streamed summary so far
let busy = false;        // a model download/load is running

// ---------- helpers ----------
function escapeHtml(s) {
  return s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}
function inline(s) { return escapeHtml(s).replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>"); }
function renderMd(md) {
  let html = "", inList = false;
  for (const raw of md.split("\n")) {
    const line = raw.trim();
    const li = line.match(/^([-*•]|\d+\.)\s+(.*)/);
    if (li) { if (!inList) { html += "<ul>"; inList = true; } html += `<li>${inline(li[2])}</li>`; continue; }
    if (/^[-*•]$/.test(line)) continue;  // an empty bullet, often the first token streamed
    if (inList) { html += "</ul>"; inList = false; }
    if (!line) continue;
    const h = line.match(/^#{1,4}\s+(.*)/);
    html += h ? `<h3>${inline(h[1])}</h3>` : `<p>${inline(line)}</p>`;
  }
  return html + (inList ? "</ul>" : "");
}
function setChip(id, cls, text) { const c = $(id); c.className = "chip " + cls; c.lastElementChild.textContent = text; }
function showError(el, msg) { el.innerHTML = `<span class="err">${escapeHtml(msg)}</span>`; }
function gb(bytes) { return (bytes / 1e9).toFixed(2); }

// ---------- events pushed from Python ----------
window.onBackend = (event, data) => {
  if (event === "token") {
    summaryText += data;
    out.innerHTML = renderMd(summaryText);
    out.scrollTop = out.scrollHeight;
  } else if (event === "status") {
    if (data.target === "asr") $("asrStatus").textContent = data.text;
    else if (data.target === "summary") $("perf").textContent = data.text;
    else $("ptext").textContent = data.text;
  } else if (event === "asr_live") {
    liveSeconds = data.seconds;  // shown by the recording timer
  } else if (event === "download") {
    const pct = data.total ? (data.done / data.total) * 100 : 0;
    $("pbar").style.width = pct.toFixed(1) + "%";
    $("ptext").textContent = `Downloading… ${gb(data.done)} / ${gb(data.total)} GB (${pct.toFixed(0)}%)`;
  }
};

// ---------- network / engine chips ----------
function updateNet() { navigator.onLine ? setChip("netChip", "warn", "online") : setChip("netChip", "ok", "offline"); }
addEventListener("online", updateNet);
addEventListener("offline", updateNet);
updateNet();

// ---------- model picker ----------
function selectedModel() { return state.models.find((m) => m.key === $("model").value); }

function refreshModelUi() {
  const m = selectedModel(), btn = $("modelBtn");
  if (busy) return;
  btn.disabled = false;
  if (!m.downloaded) {
    btn.textContent = `Download (${m.size_gb.toFixed(2)} GB)`;
    $("pbar").style.width = "0%";
    $("ptext").textContent = "One-time download. After that the model works offline.";
  } else if (state.loaded === m.key) {
    btn.textContent = "Loaded";
    btn.disabled = true;
    $("pbar").style.width = "100%";
    $("ptext").textContent = `${m.label} is ready.`;
  } else {
    btn.textContent = "Load model";
    $("pbar").style.width = "0%";
    $("ptext").textContent = state.loaded ? "Press Load model to switch." : "Downloaded. Press Load model.";
  }
  $("sumBtn").disabled = !state.loaded || state.loaded !== m.key;
}

function fillSelects() {
  const keep = $("model").value || state.loaded || state.default_model;
  $("model").innerHTML = state.models
    .map((m) => `<option value="${m.key}">${escapeHtml(m.label)}${m.downloaded ? "" : " (not downloaded)"}</option>`)
    .join("");
  $("model").value = keep;
  let savedW = null;
  try { savedW = localStorage.getItem("whisper"); } catch {}
  const keepW = [$("whisper").value, savedW].find((s) => s && state.whisper.some((w) => w.size === s))
    || state.default_whisper;
  $("whisper").innerHTML = state.whisper
    .map((w) => `<option value="${w.size}">Whisper ${w.size}${w.downloaded ? "" : ` (downloads ${Math.round(w.size_gb * 1000)} MB on first use)`}</option>`)
    .join("");
  $("whisper").value = keepW;

  // Spoken language: remembered between sessions, like the microphone.
  let savedLang = null;
  try { savedLang = localStorage.getItem("spoken"); } catch {}
  const langs = state.spoken_languages || { auto: "Detect automatically" };
  const keepL = [$("spoken").value, savedLang].find((k) => k && k in langs) || "auto";
  $("spoken").innerHTML = Object.entries(langs)
    .map(([k, label]) => `<option value="${k}">${escapeHtml(label)}</option>`).join("");
  $("spoken").value = keepL;

  // Microphone: the one picked last time (if still plugged in), else the default the backend chose.
  const mics = state.microphones || [];
  let saved = null;
  try { saved = localStorage.getItem("microphone"); } catch {}
  const keepM = [$("mic").value, saved].find((n) => n && mics.includes(n)) || state.default_microphone;
  $("mic").innerHTML = mics.length
    ? mics.map((n) => `<option value="${escapeHtml(n)}">${escapeHtml(n)}</option>`).join("")
    : `<option value="">No microphone found</option>`;
  $("mic").value = keepM || "";
}
try { $("vocab").value = localStorage.getItem("vocab") || ""; } catch {}
$("vocab").addEventListener("change", () => {
  try { localStorage.setItem("vocab", $("vocab").value); } catch {}
});
$("whisper").addEventListener("change", () => {
  try { localStorage.setItem("whisper", $("whisper").value); } catch {}
});
$("spoken").addEventListener("change", () => {
  try { localStorage.setItem("spoken", $("spoken").value); } catch {}
});
$("mic").addEventListener("change", () => {
  try { localStorage.setItem("microphone", $("mic").value); } catch {}
});

async function reloadState() {
  const r = await api().get_state();
  if (!r.ok) { showError($("ptext"), r.error); return; }
  state = r;
  fillSelects();
  refreshModelUi();
}

$("model").onchange = refreshModelUi;

$("modelBtn").onclick = async () => {
  const m = selectedModel();
  let error = null, doneMsg = null;
  busy = true;
  $("modelBtn").disabled = true;
  $("sumBtn").disabled = true;
  try {
    if (!m.downloaded) {
      $("modelBtn").textContent = "Downloading…";
      const r = await api().download_model(m.key);
      if (!r.ok) error = "Download failed: " + r.error;
      else await reloadState();
    }
    if (!error) {
      $("modelBtn").textContent = "Loading…";
      const bar = $("pbar").parentElement, t0 = Date.now();
      bar.classList.add("indeterminate");
      const tick = setInterval(() => {
        const s = Math.round((Date.now() - t0) / 1000);
        $("ptext").textContent = `Loading ${m.label}… ${s} s` +
          (s >= 30 ? " · slower than usual, look at the VS Code terminal for details" : "");
      }, 500);
      let r;
      try { r = await api().load_model(m.key); }
      finally { clearInterval(tick); bar.classList.remove("indeterminate"); }
      if (!r.ok) error = "Could not load the model: " + r.error;
      else { state.loaded = m.key; doneMsg = `${m.label} loaded in ${r.load_seconds} s. Ready, even offline.`; }
    }
  } finally {
    busy = false;
    refreshModelUi();
    if (error) showError($("ptext"), error);
    else if (doneMsg) $("ptext").textContent = doneMsg;
  }
};

// ---------- source text ----------
function updateStats() {
  const t = src.value.trim();
  const words = t ? t.split(/\s+/).length : 0;
  $("srcStats").textContent = `${words} words`;
}
src.addEventListener("input", updateStats);
$("sampleBtn").onclick = () => { src.value = state?.sample || ""; updateStats(); };
$("clearBtn").onclick = () => { src.value = ""; updateStats(); };

function appendTranscript(r) {
  src.value = (src.value.trim() ? src.value.trim() + "\n\n" : "") + r.text;
  updateStats();
  $("asrStatus").textContent = `${r.audio_seconds} s of audio (${r.language}) transcribed in ${r.seconds} s`;
  reloadState(); // the Whisper model may have just been downloaded
}

// ---------- recording ----------
let recording = false, recTimer = null, liveSeconds = 0;
const mmss = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
$("recBtn").onclick = async () => {
  const btn = $("recBtn");
  if (!recording) {
    const r = await api().start_recording($("mic").value, $("whisper").value, $("spoken").value, $("vocab").value);
    if (!r.ok) { showError($("asrStatus"), "Microphone error: " + r.error); return; }
    recording = true;
    liveSeconds = 0;
    btn.classList.add("on");
    btn.textContent = "■ Stop recording";
    const t0 = Date.now();
    recTimer = setInterval(() => {
      const s = (Date.now() - t0) / 1000;
      $("asrStatus").textContent = `Recording ${mmss(s)}` + (liveSeconds ? ` · ${mmss(liveSeconds)} already transcribed` : "");
    }, 500);
  } else {
    recording = false;
    clearInterval(recTimer);
    btn.classList.remove("on");
    btn.textContent = "● Record";
    btn.disabled = true;
    const r = await api().stop_recording();
    btn.disabled = false;
    if (!r.ok) { showError($("asrStatus"), r.error); return; }
    appendTranscript(r);
  }
};

$("fileBtn").onclick = async () => {
  $("fileBtn").disabled = true;
  const r = await api().transcribe_file($("whisper").value, $("spoken").value, $("vocab").value);
  $("fileBtn").disabled = false;
  if (!r.ok) { showError($("asrStatus"), "Transcription failed: " + r.error); return; }
  if (!r.cancelled) appendTranscript(r);
};

// ---------- summarize ----------
$("sumBtn").onclick = async () => {
  const text = src.value.trim();
  if (!text) { out.className = ""; showError(out, "Add some text first, or press Load sample."); return; }
  summaryText = "";
  out.className = "cursor";
  out.textContent = "";
  $("sumBtn").disabled = true;
  $("stopBtn").disabled = false;
  $("modelBtn").disabled = true;
  $("perf").textContent = "Working…";
  const r = await api().summarize(text, $("style").value, $("lang").value);
  out.classList.remove("cursor");
  $("stopBtn").disabled = true;
  refreshModelUi();
  if (!r.ok) { showError(out, "Summary failed: " + r.error); $("perf").textContent = "—"; return; }
  out.innerHTML = renderMd(r.summary);
  summaryText = r.summary;
  $("perf").textContent =
    `${r.seconds} s · ${r.output_tokens} tokens · ${r.tokens_per_second} tok/s` +
    (r.parts > 1 ? ` · ${r.parts} parts` : "") + (r.stopped ? " · stopped" : "");
};
$("stopBtn").onclick = () => api().stop();

$("copyBtn").onclick = async () => {
  const text = out.innerText;
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const range = document.createRange();
    range.selectNodeContents(out);
    const sel = getSelection(); sel.removeAllRanges(); sel.addRange(range);
    document.execCommand("copy");
    sel.removeAllRanges();
  }
  $("copyBtn").textContent = "Copied";
  setTimeout(() => ($("copyBtn").textContent = "Copy"), 1500);
};

// ---------- start ----------
async function init() {
  await reloadState();
  if (!state) return;
  setChip("engineChip", state.gpu ? "ok" : "warn", state.gpu ? "llama.cpp · GPU" : "llama.cpp · CPU");
  updateStats();
}
if (window.pywebview?.api) init();
else window.addEventListener("pywebviewready", init, { once: true });
