"""
MeetingAI - Graphical user interface (Gradio)
  - Upload WAV / MP3 (or record), play it back
  - Waveform + spectrogram + MFCC, with detected speech shaded
  - Choose the number of speakers (2-4) and the model (baseline / fine-tuned Whisper)
  - BONUS: "Auto Language" model - language detected per chunk, output in a chosen language
  - Searchable transcript with speaker labels and timestamps + speaker timeline
    (columns adapt to the model: detected language / original / translation)
  - Export TXT / JSON
  - Clear messages for invalid files and recordings without speech

Run (from the project folder):
    python app.py
Then open the link printed in the terminal (normally http://127.0.0.1:7860).
"""
import os
import html
import base64
import tempfile

import gradio as gr
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.audio_utils import load_audio, audio_info, plot_all, AudioError
from src.vad import detect_speech
from src.alignment import to_txt, to_json, search, fmt_time
from src.pipeline import run, NoSpeechError
from src.multilingual import TARGET_LANGS

plt.rcParams["figure.max_open_warning"] = 0

MODEL_CHOICES = {"Fine-tuned Whisper (AMI meetings)": "finetuned",
                 "Baseline Whisper (original)": "baseline",
                 "Auto Language (multilingual)": "multilingual"}
MODEL_NAMES = {"finetuned": "Fine-tuned Whisper (v5)", "baseline": "Baseline Whisper",
               "multilingual": "Auto Language"}
TARGET_CHOICES = {"Original (as spoken)": "original"}
TARGET_CHOICES.update({n.title(): n for n in TARGET_LANGS if n != "original"})
# Look of the interface: "minimal" (clean, Notion / Google style) or "gradient" (colourful)
STYLE = "minimal"

COLORS = (["#2383E2", "#D44C47", "#448361", "#CB912F", "#9065B0", "#337EA9"] if STYLE == "minimal"
          else ["#6366F1", "#EC4899", "#10B981", "#F59E0B", "#06B6D4", "#8B5CF6"])
# ---------------- images (optional) ----------------
# False: no images at all (language names as text, simple icon in the header).
# True : language images from assets/flags/<language>.png and logo from assets/logo.png
USE_IMAGES = False
ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
IMG_EXT = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
           ".svg": "image/svg+xml", ".webp": "image/webp"}


def _data_uri(path):
    with open(path, "rb") as f:
        return f"data:{IMG_EXT[os.path.splitext(path)[1].lower()]};base64,{base64.b64encode(f.read()).decode()}"


def _load_images(folder):
    """{name: data-uri} for every image in a folder (file name without extension, lower case).
    PNG/JPG/WEBP win over SVG, so a user image replaces the default flag."""
    out = {}
    if os.path.isdir(folder):
        for f in sorted(os.listdir(folder), key=lambda n: n.lower().endswith(".svg"), reverse=True):
            name, ext = os.path.splitext(f)
            if ext.lower() in IMG_EXT:
                out[name.lower()] = _data_uri(os.path.join(folder, f))
    return out


LANG_IMAGES = _load_images(os.path.join(ASSETS, "flags")) if USE_IMAGES else {}
LOGO = None if not USE_IMAGES else next((_data_uri(os.path.join(ASSETS, f)) for f in sorted(os.listdir(ASSETS))
             if os.path.splitext(f)[0].lower() == "logo" and os.path.splitext(f)[1].lower() in IMG_EXT),
            None) if os.path.isdir(ASSETS) else None


def lang_badge(lang):
    """Image of the language (assets/flags/<language>.png ...) + its name."""
    uri = LANG_IMAGES.get((lang or "").lower())
    img = f'<img class="flag" src="{uri}" alt="">' if uri else ""
    return f'{img}{html.escape(lang or "")}'


# ---------------- simple line icons (inline SVG, no emojis) ----------------
def _svg(paths, size=18):
    return (f'<svg class="ico" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">{paths}</svg>')


ICONS = {
    "mic": _svg('<rect x="9" y="3" width="6" height="11" rx="3"/><path d="M5 11a7 7 0 0 0 14 0M12 18v3"/>', 22),
    "clock": _svg('<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>'),
    "wave": _svg('<path d="M3 12h2M7 8v8M11 5v14M15 8v8M19 11v2"/>'),
    "users": _svg('<circle cx="9" cy="8" r="3.5"/><path d="M2.5 20a6.5 6.5 0 0 1 13 0"/>'
                  '<path d="M16 4.5a3.5 3.5 0 0 1 0 7M18 20a6.5 6.5 0 0 0-2.5-5.1"/>'),
    "bolt": _svg('<path d="M13 2 4 14h7l-1 8 9-12h-7z"/>'),
    "globe": _svg('<circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3a14 14 0 0 1 0 18M12 3a14 14 0 0 0 0 18"/>'),
    "doc": _svg('<path d="M14 3H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9z"/><path d="M14 3v6h6M8 13h8M8 17h5"/>', 34),
}
GRAD = "linear-gradient(135deg, #6366F1 0%, #8B5CF6 45%, #EC4899 100%)"

CSS = """
.gradio-container {max-width: 1380px !important; margin: auto;
                   background: radial-gradient(1200px 500px at 10% -10%, #eef2ff 0%, transparent 60%),
                               radial-gradient(900px 400px at 100% 0%, #fdf2f8 0%, transparent 55%);}
/* ---------- hero ---------- */
#hero {background: %(g)s; border-radius: 22px; padding: 30px 34px; color: #fff;
       box-shadow: 0 18px 40px -18px rgba(99,102,241,.65); margin: 8px 0 18px 0;}
#hero {display: block;}
#hero .top {display: flex; align-items: center; gap: 14px;}
#hero .logo {width: 48px; height: 48px; border-radius: 12px; background: rgba(255,255,255,.2);
             display: flex; align-items: center; justify-content: center;}
#hero h1 {color: #fff; font-size: 2.3em; margin: 0; letter-spacing: -.5px;}
#hero p {color: rgba(255,255,255,.9); margin: 6px 0 14px 0; font-size: 1.05em;}
#hero .chips span {display: inline-block; background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.3);
                   padding: 5px 12px; border-radius: 999px; margin: 0 6px 6px 0; font-size: .85em;}
/* ---------- panels ---------- */
.panel {border-radius: 18px !important; border: 1px solid #e9e7fd !important;
        box-shadow: 0 6px 24px -12px rgba(99,102,241,.35) !important; background: #fff !important;}
.step {font-weight: 700; font-size: .95em; margin: 2px 0 -2px 2px;
       background: %(g)s; -webkit-background-clip: text; background-clip: text; color: transparent;}
#run-btn {height: 52px; font-size: 1.1em; font-weight: 700; border: none !important; color: #fff !important;
          background: %(g)s !important; box-shadow: 0 10px 24px -10px rgba(236,72,153,.7);
          transition: transform .15s ease, box-shadow .15s ease;}
#run-btn:hover {transform: translateY(-1px); box-shadow: 0 14px 28px -10px rgba(99,102,241,.8);}
/* ---------- stat cards ---------- */
.stats {display: flex; gap: 12px; flex-wrap: wrap; margin: 0 0 8px 0;}
.stat {flex: 1 1 130px; background: #fff; border-radius: 16px; padding: 12px 14px; position: relative;
       border: 1px solid #ece9fe; box-shadow: 0 6px 18px -12px rgba(99,102,241,.45); overflow: hidden;}
.stat:before {content: ""; position: absolute; left: 0; top: 0; right: 0; height: 4px; background: var(--c);}
.stat .i {font-size: 1.3em;}
.stat .v {font-size: 1.3em; font-weight: 800; color: #1e1b4b; margin-top: 2px;}
.stat .v small {font-size: .72em; font-weight: 600; color: #8b5cf6;}
.stat .l {font-size: .8em; color: #6b7280;}
.stat.wide {flex: 2 1 240px;}
.subinfo {font-size: .86em; color: #6b7280; margin: 2px 2px 8px 2px;}
.subinfo b {color: #4338ca;}
/* ---------- transcript cards ---------- */
#transcript {max-height: 560px; overflow-y: auto; padding: 4px 6px 4px 2px;}
.utt {display: flex; gap: 12px; padding: 12px 14px; margin: 0 0 10px 0; background: #fff;
      border-radius: 14px; border: 1px solid #efedfd; border-left: 5px solid var(--c);
      box-shadow: 0 4px 14px -10px rgba(30,27,75,.35);}
.utt .meta {min-width: 118px;}
.spk {display: inline-block; color: #fff; background: var(--c); font-weight: 700; font-size: .8em;
      padding: 3px 10px; border-radius: 999px;}
.time {font-size: .78em; color: #6b7280; margin-top: 6px; font-variant-numeric: tabular-nums;}
.lang {display: inline-block; font-size: .75em; font-weight: 600; color: #4338ca; background: #eef2ff;
       padding: 2px 8px; border-radius: 999px; margin-top: 6px;}
.txt {font-size: 1.0em; line-height: 1.55; color: #111827;}
.orig {font-size: .88em; color: #6b7280; margin-top: 6px; padding-top: 6px; border-top: 1px dashed #e5e7eb;}
.orig b {color: #8b5cf6; font-weight: 600;}
mark {background: linear-gradient(120deg, #fde68a 0%, #fbcfe8 100%); padding: 0 2px; border-radius: 3px;}
.empty {text-align: center; color: #9ca3af; padding: 50px 10px; border: 2px dashed #e0e7ff; border-radius: 16px;}
.empty .big {font-size: 2.4em;}
#footer {text-align: center; color: #9ca3af; font-size: .85em; padding-top: 8px;}
.flag {display: inline-block !important; margin: 0 5px 0 0 !important; height: 12px !important; width: auto; border-radius: 2px; margin-right: 5px; vertical-align: -1px;
       box-shadow: 0 0 0 1px rgba(0,0,0,.08);}
.stat .v .flag {height: 15px !important; vertical-align: -1px;}
.stat .i {color: var(--c);}
#hero .logo img {width: 100%; height: 100%; object-fit: contain; border-radius: 10px;}
#hero .logo {color: #fff;}
.empty .ico {color: #c7d2fe;}
""".replace("%(g)s", GRAD)

CSS_MINIMAL = """
.gradio-container {max-width: 1680px !important; margin: auto; background: #ffffff;
                   padding: 0 28px !important;}
footer {display: none !important;}
/* ---------- use the whole window width ---------- */
.gradio-container, .gradio-container > .main, .gradio-container > .main > .wrap,
.gradio-container > .main > .wrap > .contain, .gradio-container > .main > .wrap > .contain > .column
    {width: 100% !important; box-sizing: border-box;}
/* ---------- two columns side by side ---------- */
#main-row {width: 100%; gap: 24px; align-items: flex-start; flex-wrap: nowrap !important;}
@media (max-width: 960px) {#main-row {flex-wrap: wrap !important;} #side {position: static !important;}}
#side {position: sticky; top: 12px; align-self: flex-start;}
#results {min-width: 0;}
#audio-in {border: none !important; box-shadow: none !important;}
#status p {margin: 2px 4px; color: #787774; font-size: .9em;}
#files {border-radius: 10px !important;}
/* ---------- search ---------- */
#query {margin-top: 10px;}
#query textarea, #query input {height: 42px !important; min-height: 42px !important;
       border-radius: 8px !important; padding: 10px 12px !important;}
#hits {text-align: right; min-height: 0;}
#hits p {margin: 4px 4px 6px 0; color: #9b9a97; font-size: .85em;}
/* ---------- figures fill the tab ---------- */
.fig {border: 1px solid #e9e9e7 !important; border-radius: 10px !important; overflow: hidden;}
.fig img {width: 100% !important; height: auto !important; object-fit: contain;}
/* ---------- talk-time bars ---------- */
.bars {border: 1px solid #e9e9e7; border-radius: 10px; padding: 14px 18px; margin-bottom: 12px;}
.sec-title {font-size: .78em; color: #9b9a97; text-transform: uppercase; letter-spacing: .06em;
            font-weight: 600; margin-bottom: 8px;}
.bar-row {display: flex; align-items: center; gap: 14px; padding: 5px 0;}
.bar-row .spk {min-width: 96px;}
.bar {flex: 1; height: 10px; background: #f1f1ef; border-radius: 99px; overflow: hidden;}
.bar div {height: 100%; background: var(--c); border-radius: 99px;}
.bar-v {min-width: 110px; text-align: right; font-size: .85em; color: #787774;
        font-variant-numeric: tabular-nums;}
/* ---------- header ---------- */
#hero {padding: 22px 4px 18px 4px; border-bottom: 1px solid #ebebea; margin-bottom: 20px;}
#hero .top {display: flex; align-items: center; gap: 14px;}
#hero .logo {width: 42px; height: 42px; border-radius: 10px; background: #f1f1ef; display: flex;
             align-items: center; justify-content: center; font-size: 22px;}
#hero h1 {font-size: 1.6em; font-weight: 700; margin: 0; color: #37352f; letter-spacing: -.3px;}
#hero p {margin: 2px 0 0 0; color: #787774; font-size: .95em;}
#hero .chips {display: none;}
/* ---------- panels ---------- */
.panel {border-radius: 10px !important; border: 1px solid #e9e9e7 !important;
        box-shadow: none !important; background: #fff !important;}
.step {font-weight: 600; font-size: .78em; text-transform: uppercase; letter-spacing: .06em;
       color: #9b9a97; margin: 4px 0 -4px 4px;}
#run-btn {height: 44px; font-size: 1em; font-weight: 600; border: none !important; color: #fff !important;
          background: #2383e2 !important; border-radius: 8px !important; box-shadow: none !important;}
#run-btn:hover {background: #0b6bcb !important;}
/* ---------- stat cards ---------- */
.stats {display: flex; gap: 10px; flex-wrap: wrap; margin: 0 0 8px 0;}
.stat {flex: 1 1 130px; background: #fff; border-radius: 10px; padding: 12px 14px;
       border: 1px solid #e9e9e7;}
.stat .i {display: none;}
.stat .l {font-size: .78em; color: #9b9a97; order: -1;}
.stat {display: flex; flex-direction: column;}
.stat .v {font-size: 1.25em; font-weight: 600; color: #37352f; margin-top: 2px;}
.stat .v small {font-size: .62em; font-weight: 500; color: #9b9a97; margin-left: 6px;}
.stat.wide {flex: 2 1 240px;}
.subinfo {font-size: .84em; color: #9b9a97; margin: 2px 2px 10px 2px;}
.subinfo b {color: #37352f; font-weight: 600;}
/* ---------- transcript rows ---------- */
#transcript {border: 1px solid #e9e9e7; border-radius: 10px; overflow: hidden !important;
             padding: 0 !important;}
#transcript .tscroll {max-height: calc(100vh - 300px); min-height: 360px; overflow-y: auto;
                      overscroll-behavior: contain;}
.utt {display: flex; gap: 16px; padding: 12px 16px; border-bottom: 1px solid #f1f1ef; background: #fff;}
.utt:last-child {border-bottom: none;}
.utt:hover {background: #fbfbfa;}
.utt .meta {min-width: 128px;}
.spk {font-weight: 600; font-size: .88em; color: var(--c);}
.spk:before {content: ""; display: inline-block; width: 8px; height: 8px; border-radius: 50%;
             background: var(--c); margin-right: 7px; vertical-align: 1px;}
.time {font-size: .78em; color: #9b9a97; margin-top: 4px; font-variant-numeric: tabular-nums;}
.lang {display: inline-block; font-size: .74em; color: #787774; background: #f1f1ef;
       padding: 1px 7px; border-radius: 4px; margin-top: 6px;}
.txt {font-size: .98em; line-height: 1.6; color: #37352f;}
.orig {font-size: .86em; color: #9b9a97; margin-top: 4px;}
.orig b {color: #787774; font-weight: 500;}
mark {background: #fbf3db; color: inherit; padding: 0 2px; border-radius: 3px;}
.empty {text-align: center; color: #9b9a97; padding: 48px 10px; min-height: 300px;
        display: flex; flex-direction: column; align-items: center; justify-content: center;}
.empty .big {font-size: 2em; opacity: .6;}
#footer {text-align: center; color: #b4b4b0; font-size: .82em; padding-top: 10px;}
.flag {display: inline-block !important; margin: 0 5px 0 0 !important; height: 11px !important; width: auto; border-radius: 2px; margin-right: 5px; vertical-align: -1px;
       box-shadow: 0 0 0 1px rgba(0,0,0,.08);}
.stat .v .flag {height: 14px !important; vertical-align: -1px;}
.stat .v .lg {margin-right: 10px; white-space: nowrap;}
#hero .logo {color: #37352f;}
#hero .logo img {width: 100%; height: 100%; object-fit: contain; border-radius: 10px;}
.empty .ico {color: #d3d1cb;}
"""

if STYLE == "minimal":
    CSS = CSS_MINIMAL
    THEME = gr.themes.Default(primary_hue="blue", neutral_hue="stone", radius_size="md",
                              font=[gr.themes.GoogleFont("Inter"), "sans-serif"])
else:
    THEME = gr.themes.Soft(primary_hue="indigo", secondary_hue="pink", neutral_hue="slate",
                           radius_size="lg", font=[gr.themes.GoogleFont("Inter"), "sans-serif"])
GR6 = int(gr.__version__.split(".")[0]) >= 6          # theme/css moved to launch() in Gradio 6


# =====================================================================
#  Helpers
# =====================================================================
def speaker_color(name):
    tail = name.split()[-1]
    return COLORS[(int(tail) - 1) % len(COLORS)] if tail.isdigit() else "#9CA3AF"


def table_for(entries, model, target):
    """Plain table view (columns depend on the model)."""
    rows = []
    for x in entries:
        row = {"Start": fmt_time(x["start"]), "End": fmt_time(x["end"]), "Speaker": x["speaker"]}
        if model == "multilingual":
            row["Detected language"] = x.get("language", "")
            if target == "original":
                row["Transcript (as spoken)"] = x.get("original") or x["text"]
            else:
                row["Original transcript"] = x.get("original", "")
                row[f"{target.title()} translation"] = x["text"]
        else:
            row["Transcript"] = x["text"]
        rows.append(row)
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["Start", "End", "Speaker", "Transcript"])


def _hl(text, query):
    """Escape the text and highlight the search query."""
    t = html.escape(text or "")
    q = (query or "").strip()
    if not q:
        return t
    import re
    return re.sub(f"({re.escape(html.escape(q))})", r"<mark>\1</mark>", t, flags=re.I)


def transcript_html(entries, model, target, query=""):
    """Transcript as coloured cards: speaker pill, time, language badge, text (+ original)."""
    if not entries:
        msg = "No lines match your search." if query else "Upload a recording and press <b>Transcribe</b>."
        return f'<div class="empty"><div class="big">{ICONS["doc"]}</div><div>{msg}</div></div>'
    out = []
    for x in entries:
        c = speaker_color(x["speaker"])
        lang = x.get("language", "English")
        badge = ""
        if model == "multilingual":
            badge = f'<div class="lang">{lang_badge(lang)}</div>'
        main = x["text"]
        extra = ""
        if model == "multilingual":
            orig = x.get("original") or ""
            if target == "original":
                main = orig or main
            elif orig and orig != main:
                extra = f'<div class="orig" dir="auto"><b>Original:</b> {_hl(orig, query)}</div>'
        out.append(
            f'<div class="utt" style="--c:{c}"><div class="meta"><span class="spk">{html.escape(x["speaker"])}</span>'
            f'<div class="time">{fmt_time(x["start"])} → {fmt_time(x["end"])}</div>{badge}</div>'
            f'<div style="flex:1"><div class="txt" dir="auto">{_hl(main, query)}</div>{extra}</div></div>')
    return f'<div class="tscroll">{"".join(out)}</div>'


def speaker_timeline(turns, total_sec):
    speakers = sorted({t[2] for t in turns},
                      key=lambda s: int(s.split()[-1]) if s.split()[-1].isdigit() else 99)
    fig, ax = plt.subplots(figsize=(13, 1.1 + 0.6 * max(1, len(speakers))))
    for i, spk in enumerate(speakers):
        ax.broken_barh([(s, e - s) for s, e, l in turns if l == spk], (i - 0.36, 0.72),
                       color=speaker_color(spk))
    ax.set_yticks(range(len(speakers)))
    ax.set_yticklabels(speakers)
    ax.set_xlim(0, total_sec)
    ax.set_xlabel("Time (s)")
    ax.invert_yaxis()
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x", alpha=.2)
    ax.tick_params(labelsize=11, length=0)
    fig.tight_layout()
    return fig


def stat(icon, value, label, color, wide=False):
    cls = "stat wide" if wide else "stat"
    return (f'<div class="{cls}" style="--c:{color}"><div class="i">{icon}</div>'
            f'<div class="v">{value}</div><div class="l">{label}</div></div>')


def _talk_time(turns):
    talk = {}
    for s, e, l in turns:
        talk[l] = talk.get(l, 0) + e - s
    return dict(sorted(talk.items()))


def stats_html(info=None, turns=()):
    """Summary cards above the results (placeholders before the first run)."""
    if info is None:
        cards = [stat("", "–", label, COLORS[i]) for i, label in
                 enumerate(["Audio length", "Speech detected", "Speakers", "Processing time"])]
        return f'<div class="stats">{"".join(cards)}</div>'
    talk = _talk_time(turns)
    cards = [stat(ICONS["clock"], fmt_time(info["audio_sec"]), "Audio length", COLORS[0]),
             stat(ICONS["wave"], fmt_time(info["speech_sec"]), "Speech detected", COLORS[1]),
             stat(ICONS["users"], len(talk), "Speakers", COLORS[2]),
             stat(ICONS["bolt"], f"{info['processing_sec']} s <small>RTF {info['real_time_factor']}</small>",
                  "Processing time", COLORS[3])]
    if info["model"] == "multilingual":
        langs = " ".join(f'<span class="lg">{lang_badge(l)}</span>'
                         for l in info.get("languages_detected", [])) or "-"
        out = info.get("target_language", "").title()
        cards.append(stat(ICONS["globe"], f"{langs} <small>→ {out}</small>", "Detected languages → output",
                          COLORS[5], wide=True))
    t = info["times_sec"]
    return (f'<div class="stats">{"".join(cards)}</div>'
            f'<div class="subinfo">Model <b>{html.escape(MODEL_NAMES.get(info["model"], info["model"]))}</b>'
            f' · VAD {t["vad"]} s · speech recognition {t["asr"]} s · speakers {t["diarization"]} s</div>')


def speakers_html(turns):
    """Talk time of every speaker as a horizontal bar (share of the total speech)."""
    talk = _talk_time(turns)
    total = sum(talk.values()) or 1
    rows = []
    for spk, sec in talk.items():
        pct = 100 * sec / total
        rows.append(f'<div class="bar-row" style="--c:{speaker_color(spk)}">'
                    f'<span class="spk">{html.escape(spk)}</span>'
                    f'<div class="bar"><div style="width:{pct:.1f}%"></div></div>'
                    f'<span class="bar-v">{fmt_time(sec)} · {pct:.0f}%</span></div>')
    return '<div class="bars"><div class="sec-title">Talk time</div>' + "".join(rows) + "</div>"


# =====================================================================
#  Callbacks
# =====================================================================
def fig_to_image(fig):
    """Matplotlib figure -> PIL image (more reliable in Gradio than gr.Plot, e.g. for mic recordings)."""
    import io
    from PIL import Image
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).copy()


def on_upload(path):
    if not path:
        return None, ""
    try:
        y, sr = load_audio(path)
    except AudioError as e:
        gr.Warning(str(e))
        return None, f"**Error:** {e}"
    segs = detect_speech(y, sr)
    i = audio_info(y, sr)
    msg = (f"**{os.path.basename(path)}** · {fmt_time(i['duration_sec'])} · mono 16 kHz · "
           f"speech: {fmt_time(sum(e - s for s, e in segs))} in {len(segs)} segments")
    if not segs:
        msg += "  \n**No speech detected in this recording.**"
    if i["duration_sec"] > 600:
        msg += "  \n*(plots show the first 10 minutes)*"
    return fig_to_image(plot_all(y, sr, speech=segs)), msg


def on_model_change(model_label):
    return gr.update(visible=MODEL_CHOICES[model_label] == "multilingual")


def on_run(path, n_speakers, model_label, target_label, progress=gr.Progress()):
    if not path:
        raise gr.Error("Please upload or record an audio file first.")
    model = MODEL_CHOICES[model_label]
    target = TARGET_CHOICES.get(target_label, "english") if model == "multilingual" else "english"
    try:
        r = run(path, int(n_speakers), model, progress=lambda f, m: progress(f, desc=m), target=target)
    except NoSpeechError as e:
        gr.Warning(str(e))
        return ([], {}, transcript_html([], model, target), table_for([], model, target),
                None, "", gr.update(value=None, visible=False), None, f"**{e}**", stats_html(), "")
    except (AudioError, FileNotFoundError, ValueError) as e:
        raise gr.Error(str(e))

    entries, (y, sr) = r["transcript"], r["audio"]
    name = os.path.splitext(os.path.basename(path))[0]
    out_dir = tempfile.mkdtemp(prefix="meetingai_")
    txt_path = os.path.join(out_dir, f"{name}_transcript.txt")
    json_path = os.path.join(out_dir, f"{name}_transcript.json")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(to_txt(entries, header=f"MeetingAI transcript - {os.path.basename(path)} ({model})"))
    with open(json_path, "w", encoding="utf-8") as f:
        f.write(to_json(entries, r["info"]))

    status = f"Done · {len(entries)} transcript lines" if entries else \
             "Speech was detected but no words were recognised."
    view = {"model": model, "target": target}
    return (entries, view, transcript_html(entries, model, target), table_for(entries, model, target),
            fig_to_image(speaker_timeline(r["turns"], len(y) / sr)), speakers_html(r["turns"]),
            gr.update(value=[txt_path, json_path], visible=True),
            fig_to_image(plot_all(y, sr, speech=r["segments"])), status, stats_html(r["info"], r["turns"]),
            f"**{len(entries)}** lines")


def on_search(query, entries, view):
    hits = search(entries or [], query)
    m, t = view.get("model", "finetuned"), view.get("target", "english")
    note = (f"**{len(hits)}** of {len(entries or [])} lines" if query else f"**{len(entries or [])}** lines") \
        if entries else ""
    return transcript_html(hits, m, t, query), table_for(hits, m, t), note


# =====================================================================
#  Layout
# =====================================================================
blocks_kw = {} if GR6 else {"theme": THEME, "css": CSS}
with gr.Blocks(title="MeetingAI", fill_width=True, **blocks_kw) as demo:
    entries_state = gr.State([])
    view_state = gr.State({})

    logo = f'<img src="{LOGO}" alt="">' if LOGO else ICONS["mic"]
    gr.HTML(f'<div id="hero"><div class="top"><div class="logo">{logo}</div><div><h1>MeetingAI</h1>'
            '<p>Turn meeting recordings into searchable transcripts: who spoke, when, and what was said.</p>'
            '</div></div><div class="chips"><span>Voice activity detection</span><span>Fine-tuned Whisper</span>'
            '<span>Speaker diarization</span><span>Auto language + translation</span>'
            '<span>TXT / JSON export</span></div></div>')

    with gr.Row(equal_height=False, elem_id="main-row"):
        # ---------------- left: input + settings + export (stays visible while scrolling) ----------------
        with gr.Column(scale=4, min_width=360, elem_id="side"):
            with gr.Group(elem_classes="panel"):
                gr.HTML('<div class="step">Recording</div>')
                audio = gr.Audio(show_label=False, type="filepath", sources=["upload", "microphone"],
                                 elem_id="audio-in")
            with gr.Group(elem_classes="panel"):
                gr.HTML('<div class="step">Settings</div>')
                n_speakers = gr.Slider(2, 4, value=4, step=1, label="Number of speakers")
                model = gr.Dropdown(list(MODEL_CHOICES), value=list(MODEL_CHOICES)[0],
                                    label="Speech recognition model")
                target = gr.Dropdown(list(TARGET_CHOICES), value="English", visible=False,
                                     label="Output language",
                                     info="The spoken language is detected automatically for every segment")
            run_btn = gr.Button("Transcribe", elem_id="run-btn")
            status = gr.Markdown(elem_id="status")
            files = gr.File(label="Download transcript (TXT / JSON)", file_count="multiple",
                            visible=False, elem_id="files")

        # ---------------- right: results ----------------
        with gr.Column(scale=9, min_width=520, elem_id="results"):
            stats = gr.HTML(stats_html())
            with gr.Tabs():
                with gr.Tab("Transcript"):
                    query = gr.Textbox(show_label=False, container=False, elem_id="query",
                                       placeholder="Search a word, a speaker or a language…")
                    hits = gr.Markdown(elem_id="hits")
                    transcript = gr.HTML(transcript_html([], "finetuned", "english"), elem_id="transcript")
                    with gr.Accordion("Table view", open=False):
                        table = gr.Dataframe(value=table_for([], "finetuned", "english"), wrap=True,
                                             interactive=False, show_label=False)
                with gr.Tab("Speakers"):
                    speakers_summary = gr.HTML(f'<div class="empty"><div class="big">{ICONS["users"]}</div>'
                                               '<div>The speaker timeline appears after <b>Transcribe</b>.</div></div>')
                    timeline = gr.Image(show_label=False, type="pil", interactive=False,
                                        elem_classes="fig")
                with gr.Tab("Audio analysis"):
                    audio_msg = gr.Markdown()
                    plots = gr.Image(show_label=False, type="pil", interactive=False, elem_classes="fig")

    gr.HTML('<div id="footer">Limitation: overlapping speech is not separated – when two people '
            'talk at the same time, the words are assigned to one speaker.</div>')

    audio.change(on_upload, inputs=audio, outputs=[plots, audio_msg])
    audio.stop_recording(on_upload, inputs=audio, outputs=[plots, audio_msg])
    model.change(on_model_change, inputs=model, outputs=target)
    run_btn.click(on_run, inputs=[audio, n_speakers, model, target],
                  outputs=[entries_state, view_state, transcript, table, timeline, speakers_summary, files,
                           plots, status, stats, hits]) \
           .then(lambda: "", outputs=query)
    query.change(on_search, inputs=[query, entries_state, view_state], outputs=[transcript, table, hits])


if __name__ == "__main__":
    launch_kw = {"theme": THEME, "css": CSS} if GR6 else {}
    demo.queue().launch(inbrowser=True, **launch_kw)