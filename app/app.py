"""LEXIA - Gradio demo (Milestone M10): upload an English PDF/TXT, ask, see the answer + evidence.

Run from the repository root:
    python app/app.py
Optional: choose the reader with an environment variable, e.g.
    $env:QA_READER = "models/reader_20k/final"; python app/app.py

The interface only calls qa.ingestion and qa.pipeline: no NLP logic lives here.
Visual identity (LEXIA brand sheet): Playfair Display + Plus Jakarta Sans,
Deep Plum Ink #292536, Muted Violet #A98BD4, Soft Lilac #C8B4E8,
Lavender White #F5F0F8, Paper White #FFFCFF. Logo files: app/assets/.
"""

import base64
import html
import json
import os
from pathlib import Path

import gradio as gr

from qa.ingestion import document_to_passages
from qa.pipeline import QuestionAnsweringPipeline
from qa.reader.inference import ExtractiveReader

READER_NAME = os.environ.get("QA_READER", "deepset/roberta-base-squad2")
THRESHOLDS_PATH = Path("configs/reader_thresholds.json")
TOP_K = int(os.environ.get("QA_TOP_K", "3"))

thresholds = json.loads(THRESHOLDS_PATH.read_text()) if THRESHOLDS_PATH.exists() else {}
THRESHOLD = thresholds.get(READER_NAME, 0.0)
print(f"Loading reader {READER_NAME} (no-answer threshold {THRESHOLD:.2f}, top-{TOP_K} passages)...")
READER = ExtractiveReader(READER_NAME)
READER_LABEL = "RoBERTa (SQuAD 2.0)" if "roberta" in READER_NAME.lower() else Path(READER_NAME).parent.name or READER_NAME

# ---------------------------------------------------------------- brand assets

ASSETS = Path(__file__).parent / "assets"


def image_data_uri(path: Path) -> str:
    """Embed a PNG directly in the HTML, so Gradio does not need to serve the file."""
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


LOGO = image_data_uri(ASSETS / "lexia_logo.png")

BRAND_HEADER = f'<div class="lx-brand"><img src="{LOGO}" alt="LEXIA"></div>'

# Plum banner with lilac waves, as on the brand sheet.
BANNER = """
<div class="lx-banner">
  <svg class="lx-waves" viewBox="0 0 900 220" preserveAspectRatio="none" aria-hidden="true">
    <defs>
      <linearGradient id="lx-w1" x1="0" y1="0" x2="1" y2="0">
        <stop offset="0" stop-color="#C8B4E8" stop-opacity="0.05"/>
        <stop offset="1" stop-color="#C8B4E8" stop-opacity="0.55"/></linearGradient>
      <linearGradient id="lx-w2" x1="0" y1="0" x2="1" y2="0">
        <stop offset="0" stop-color="#A98BD4" stop-opacity="0.0"/>
        <stop offset="1" stop-color="#A98BD4" stop-opacity="0.45"/></linearGradient>
    </defs>
    <path d="M0,170 C220,120 380,230 600,150 C720,105 820,90 900,60 L900,220 L0,220 Z" fill="url(#lx-w2)"/>
    <path d="M0,200 C260,150 450,215 650,175 C760,152 840,130 900,118 L900,220 L0,220 Z" fill="url(#lx-w1)"/>
    <path d="M420,0 C560,60 700,40 900,0" fill="none" stroke="#C8B4E8" stroke-opacity="0.35" stroke-width="1.5"/>
  </svg>
  <div class="lx-banner-text">
    <div class="lx-kicker"><span class="lx-spark">✦</span> Extractive question answering</div>
    <h1>The Meaning <em>Revealed.</em></h1>
    <p>Ask anything about your document. LEXIA quotes the exact answer from the text,
       shows the passage that proves it &mdash; and tells you when the document does not say.</p>
  </div>
</div>
"""

STEPS = """
<div class="lx-steps">
  <div class="lx-step"><span>1</span>Upload a PDF or TXT</div>
  <div class="lx-step"><span>2</span>Ask in plain English</div>
  <div class="lx-step"><span>3</span>Read the answer and its evidence</div>
</div>
"""

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,500;0,600;1,500&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

:root, .dark {
  --lx-plum: #292536; --lx-plum-2: #3D3352; --lx-violet: #A98BD4; --lx-violet-deep: #7A5FAE;
  --lx-lilac: #C8B4E8; --lx-lavender: #F5F0F8; --lx-paper: #FFFCFF; --lx-line: #E7DEF1; --lx-muted: #6E6680;
  /* keep Gradio's own components light even when the computer is in dark mode */
  --body-background-fill: #F5F0F8; --background-fill-primary: #FFFCFF; --background-fill-secondary: #FBF8FD;
  --block-background-fill: #FFFCFF; --input-background-fill: #FFFCFF; --body-text-color: #292536;
  --body-text-color-subdued: #6E6680; --block-label-text-color: #6E6680; --border-color-primary: #E7DEF1;
  --block-border-color: #E7DEF1; --color-accent: #A98BD4; --block-label-background-fill: #FFFCFF;
}
html, body, gradio-app, .gradio-container, .main, .wrap, .contain { background: var(--lx-lavender) !important; }
.gradio-container, .gradio-container * { font-family: 'Plus Jakarta Sans', sans-serif; color-scheme: light; }
.gradio-container { max-width: 1240px !important; margin: 0 auto !important; padding: 28px 20px !important; }
footer { display: none !important; }

/* window shell */
#lx-shell { background: var(--lx-paper); border: 1px solid var(--lx-line); border-radius: 24px;
            box-shadow: 0 24px 60px rgba(41, 37, 54, 0.10); overflow: hidden; gap: 0 !important; min-height: 700px; }

/* sidebar */
#lx-sidebar { background: linear-gradient(180deg, var(--lx-paper) 45%, #EDE2F7 100%);
              border-right: 1px solid var(--lx-line); padding: 24px 16px !important; gap: 6px !important;
              justify-content: flex-start !important; }
#lx-sidebar > *, #lx-sidebar .html-container { flex: 0 0 auto !important; padding: 0 !important; min-height: 0 !important; }
.lx-brand { padding: 0 6px 18px; }
.lx-brand img { width: 176px; height: auto; display: block; }
#lx-new { height: 44px !important; min-height: 0 !important; flex: 0 0 auto !important;
          background: linear-gradient(135deg, var(--lx-violet), var(--lx-violet-deep)) !important;
          color: #fff !important; border: none !important; border-radius: 12px !important; font-weight: 600 !important;
          box-shadow: 0 6px 16px rgba(122, 95, 174, 0.28) !important; }
#lx-new:hover { filter: brightness(1.05); }
.lx-nav-label { font-size: 11px; font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase;
                color: var(--lx-muted); padding: 20px 8px 6px; }
.lx-history { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 4px; }
.lx-history li { font-size: 13px; color: var(--lx-plum); padding: 8px 10px; border-radius: 10px; background: #FBF7FE;
                 border: 1px solid #F0E8F8; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.lx-history .lx-dot { display: inline-block; width: 7px; height: 7px; border-radius: 50%; margin-right: 8px; }
.lx-empty { font-size: 13px; color: var(--lx-muted); padding: 2px 8px; font-style: italic; }
.lx-chips { display: flex; flex-wrap: wrap; gap: 6px; padding: 0 4px; }
.lx-chip { font-size: 12px; color: var(--lx-plum); background: #F3ECFA; border: 1px solid #E6DAF3;
           padding: 4px 10px; border-radius: 999px; }
.lx-chip b { font-weight: 600; }
.lx-sidebar-foot { font-family: 'Playfair Display', serif !important; font-style: italic; color: var(--lx-violet-deep);
                   font-size: 15px; padding: 28px 8px 0; }

/* main area */
#lx-main { padding: 28px 34px !important; gap: 18px !important; }
#lx-main .html-container { padding: 0 !important; }

.lx-banner { position: relative; overflow: hidden; border-radius: 20px; padding: 30px 34px 34px;
             background: linear-gradient(120deg, var(--lx-plum) 0%, var(--lx-plum-2) 55%, #5B4685 100%); }
.lx-waves { position: absolute; inset: 0; width: 100%; height: 100%; }
.lx-banner-text { position: relative; }
.lx-kicker { color: var(--lx-lilac); font-size: 12px; font-weight: 600; letter-spacing: 0.12em; text-transform: uppercase; }
.lx-spark { color: #fff; margin-right: 4px; }
.lx-banner h1 { font-family: 'Playfair Display', serif !important; font-weight: 500; font-size: 42px; line-height: 1.1;
                color: #fff !important; margin: 10px 0 10px; }
.lx-banner h1 em { font-family: 'Playfair Display', serif !important; color: var(--lx-lilac); }
.lx-banner p { color: #DCD0EE !important; font-size: 15px; line-height: 1.6; margin: 0; max-width: 600px; }

.lx-steps { display: flex; gap: 10px; flex-wrap: wrap; }
.lx-step { display: flex; align-items: center; gap: 10px; font-size: 13px; font-weight: 500; color: var(--lx-plum);
           background: var(--lx-paper); border: 1px solid var(--lx-line); border-radius: 999px; padding: 6px 14px 6px 6px; }
.lx-step span { display: inline-grid; place-items: center; width: 24px; height: 24px; border-radius: 50%;
                background: #EFE6F9; color: var(--lx-violet-deep); font-weight: 700; font-size: 12px; }

/* upload zone */
#lx-upload { border: 1.5px dashed var(--lx-lilac) !important; border-radius: 18px !important;
             background: linear-gradient(180deg, #FCF9FE, #F7F1FC) !important; box-shadow: none !important; }
#lx-upload, #lx-upload * { color: var(--lx-plum) !important; }
#lx-upload button, #lx-upload .wrap, #lx-upload table, #lx-upload tr, #lx-upload td, #lx-upload tbody,
#lx-upload .file-preview, #lx-upload .file-preview-holder { background: transparent !important; width: 100%; }
#lx-upload svg { color: var(--lx-violet-deep) !important; stroke: var(--lx-violet-deep) !important; }
#lx-upload label, #lx-upload [data-testid="block-label"] { display: none !important; }
.lx-status { display: flex; align-items: center; gap: 10px; font-size: 13.5px; color: var(--lx-plum);
             background: #F1F9F3; border: 1px solid #D6EEDD; border-radius: 12px; padding: 9px 14px; }
.lx-status.err { background: #FBEFF2; border-color: #F1D3DB; }
.lx-status .lx-ico { font-weight: 700; color: #2F6B43; }
.lx-status.err .lx-ico { color: #8A3D55; }

/* question bar */
#lx-ask-bar { background: var(--lx-paper); border: 1px solid #DDCFEE; border-radius: 999px;
              padding: 6px 6px 6px 20px !important; align-items: center !important; gap: 8px !important;
              box-shadow: 0 10px 28px rgba(169, 139, 212, 0.22); }
#lx-question, #lx-question > *, #lx-question textarea, #lx-question input {
              border: none !important; background: transparent !important; box-shadow: none !important; }
#lx-question textarea { font-size: 15.5px !important; color: var(--lx-plum) !important; }
#lx-ask { min-width: 48px !important; max-width: 48px !important; height: 48px !important; border-radius: 50% !important;
          padding: 0 !important; font-size: 20px !important; color: #fff !important; border: none !important;
          background: linear-gradient(135deg, var(--lx-violet), var(--lx-plum)) !important; }

/* answer card */
.lx-card { background: var(--lx-paper); border: 1px solid var(--lx-line); border-radius: 20px; padding: 24px 26px;
           box-shadow: 0 8px 24px rgba(41, 37, 54, 0.05); }
.lx-card.ok { border-top: 4px solid var(--lx-violet); }
.lx-card.none { border-top: 4px solid #D9A3B3; }
.lx-badge { display: inline-flex; align-items: center; gap: 8px; font-size: 12.5px; font-weight: 600;
            padding: 6px 12px; border-radius: 999px; margin-bottom: 14px; }
.lx-badge.ok { background: #E6F4EA; color: #2F6B43; }
.lx-badge.none { background: #F6E9EE; color: #8A3D55; }
.lx-label { font-size: 11px; font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase;
            color: var(--lx-muted); margin: 0 0 6px; }
.lx-answer { font-family: 'Playfair Display', serif !important; font-size: 32px; color: var(--lx-plum);
             margin: 0 0 22px; line-height: 1.2; }
.lx-none-text { font-family: 'Playfair Display', serif !important; font-size: 24px; color: var(--lx-plum); margin: 0 0 6px; }
.lx-none-hint { color: var(--lx-muted); font-size: 14px; margin: 0 0 18px; }
.lx-passage { font-family: 'Playfair Display', serif !important; font-style: italic; font-size: 16.5px; line-height: 1.8;
              color: #4A4458; background: #F9F5FC; border-left: 4px solid var(--lx-violet); border-radius: 0 14px 14px 0;
              padding: 14px 18px; margin: 0; }
.lx-passage mark { background: linear-gradient(transparent 50%, #DCCAF3 50%); color: var(--lx-plum);
                   font-style: normal; font-weight: 700; padding: 0 2px; font-family: 'Plus Jakarta Sans', sans-serif !important; }
.lx-meta { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; margin-top: 16px; }
.lx-meter { flex: 0 0 120px; height: 6px; border-radius: 99px; background: #EEE6F6; overflow: hidden; margin: 0 6px; }
.lx-meter span { display: block; height: 100%; border-radius: 99px;
                 background: linear-gradient(90deg, var(--lx-lilac), var(--lx-violet-deep)); }
.lx-placeholder { text-align: center; padding: 34px 26px; }
.lx-placeholder .lx-big { font-family: 'Playfair Display', serif !important; font-size: 22px; color: var(--lx-plum); margin: 0 0 6px; }
.lx-placeholder p { color: var(--lx-muted); font-size: 14px; margin: 0; }
"""

# Always open the light design (Gradio would otherwise follow the computer's dark mode).
FORCE_LIGHT = """
<script>
  const url = new URL(window.location);
  if (url.searchParams.get("__theme") !== "light") {
    url.searchParams.set("__theme", "light");
    window.location.replace(url);
  }
</script>
"""

# ---------------------------------------------------------------- html builders


def status_html(text: str, ok: bool) -> str:
    icon = "✓" if ok else "!"
    return f'<div class="lx-status {"ok" if ok else "err"}"><span class="lx-ico">{icon}</span>{html.escape(text)}</div>'


def history_html(history: list[dict]) -> str:
    if not history:
        return '<div class="lx-empty">Your questions will appear here.</div>'
    items = "".join(
        f'<li title="{html.escape(h["question"])}"><span class="lx-dot" '
        f'style="background:{"#7DBF8E" if h["answered"] else "#D98C9A"}"></span>{html.escape(h["question"])}</li>'
        for h in reversed(history[-8:])
    )
    return f'<ul class="lx-history">{items}</ul>'


def confidence_meter(confidence: float, threshold: float) -> str:
    """Visual only: how far the score is above (or below) the threshold, squashed to 0-100%."""
    fill = max(4, min(100, 50 + 8 * (confidence - threshold)))
    return f'<div class="lx-meter"><span style="width:{fill:.0f}%"></span></div>'


def result_html(result: dict) -> str:
    passage = result["passage"]
    text = passage["context"]
    meta = (
        f'<div class="lx-meta"><span class="lx-chip">Page <b>{passage["page"]}</b></span>'
        f'<span class="lx-chip">Confidence <b>{result["confidence"]:.2f}</b></span>'
        f'{confidence_meter(result["confidence"], result["threshold"])}'
        f'<span class="lx-chip">Threshold <b>{result["threshold"]:.2f}</b></span></div>'
    )
    if not result["is_answer"]:
        return (
            '<div class="lx-card none"><div class="lx-badge none">○ No reliable answer found</div>'
            '<p class="lx-none-text">This document does not seem to answer that.</p>'
            '<p class="lx-none-hint">The closest passage is shown below, in case it helps you rephrase.</p>'
            f'<p class="lx-label">Closest passage</p><blockquote class="lx-passage">{html.escape(text)}</blockquote>'
            f"{meta}</div>"
        )
    start, end = result["start_char"], result["end_char"]
    highlighted = f"{html.escape(text[:start])}<mark>{html.escape(text[start:end])}</mark>{html.escape(text[end:])}"
    return (
        '<div class="lx-card ok"><div class="lx-badge ok">✓ Reliable answer found</div>'
        f'<p class="lx-label">Answer</p><p class="lx-answer">{html.escape(result["answer"])}</p>'
        f'<p class="lx-label">Supporting passage</p><blockquote class="lx-passage">“{highlighted}”</blockquote>'
        f"{meta}</div>"
    )


def message_card(title: str, text: str) -> str:
    return f'<div class="lx-card lx-placeholder"><p class="lx-big">{html.escape(title)}</p><p>{html.escape(text)}</p></div>'


PLACEHOLDER = message_card("Your answer will appear here", "with the exact passage of the document that supports it.")

# ---------------------------------------------------------------- event handlers


def load_document(file_path):
    """Read + segment + index the uploaded file. Returns (pipeline for this session, status html)."""
    if file_path is None:
        return None, ""
    try:
        passages = document_to_passages(file_path)
    except ValueError as error:
        return None, status_html(str(error), ok=False)
    pipeline = QuestionAnsweringPipeline(READER, threshold=THRESHOLD, top_k=TOP_K)
    pipeline.index(passages)
    pages = len({p["page"] for p in passages})
    name = Path(file_path).name
    page_word = "page" if pages == 1 else "pages"
    passage_word = "passage" if len(passages) == 1 else "passages"
    return pipeline, status_html(f"{name} is ready — {pages} {page_word}, {len(passages)} {passage_word} indexed.", ok=True)


def answer_question(pipeline, question, history):
    """Returns (result html, updated history, history html)."""
    if pipeline is None:
        return message_card("No document yet", "Upload a PDF or TXT file first."), history, history_html(history)
    if not question or not question.strip():
        return message_card("No question yet", "Type a question about your document."), history, history_html(history)
    result = pipeline.ask(question.strip())
    history = history + [{"question": question.strip(), "answered": result["is_answer"]}]
    return result_html(result), history, history_html(history)


def new_search():
    """Clear the document, the question and the answer (history is kept)."""
    return None, None, "", "", PLACEHOLDER


# ---------------------------------------------------------------- layout

with gr.Blocks(title="LEXIA — The Meaning Revealed") as demo:
    pipeline_state = gr.State(None)  # the indexed document of this browser session
    history_state = gr.State([])

    with gr.Row(elem_id="lx-shell", equal_height=True):
        with gr.Column(scale=0, min_width=240, elem_id="lx-sidebar"):
            gr.HTML(BRAND_HEADER)
            new_button = gr.Button("＋  New Search", elem_id="lx-new")
            gr.HTML('<div class="lx-nav-label">History</div>')
            history_view = gr.HTML(history_html([]))
            gr.HTML('<div class="lx-nav-label">Settings</div>')
            gr.HTML(
                f'<div class="lx-chips"><span class="lx-chip">Reader <b>{html.escape(READER_LABEL)}</b></span>'
                f'<span class="lx-chip">Retriever <b>BM25</b></span>'
                f'<span class="lx-chip">Top <b>{TOP_K}</b> passages</span>'
                f'<span class="lx-chip">Threshold <b>{THRESHOLD:.2f}</b></span></div>'
                '<div class="lx-sidebar-foot">The Meaning Revealed.</div>'
            )

        with gr.Column(scale=1, elem_id="lx-main"):
            gr.HTML(BANNER)
            gr.HTML(STEPS)
            document = gr.File(
                label="Upload your document (PDF or TXT)", show_label=False, file_types=[".pdf", ".txt"],
                type="filepath", elem_id="lx-upload", height=140,
            )
            status = gr.HTML()
            with gr.Row(elem_id="lx-ask-bar"):
                question = gr.Textbox(
                    show_label=False, container=False, scale=1, elem_id="lx-question",
                    placeholder="Ask a question about your document…",
                )
                ask = gr.Button("→", scale=0, elem_id="lx-ask")
            answer = gr.HTML(PLACEHOLDER)

    document.upload(load_document, inputs=document, outputs=[pipeline_state, status])
    for trigger in (ask.click, question.submit):
        trigger(answer_question, inputs=[pipeline_state, question, history_state],
                outputs=[answer, history_state, history_view])
    new_button.click(new_search, outputs=[pipeline_state, document, question, status, answer])

if __name__ == "__main__":
    demo.launch(
        css=CSS,
        head=FORCE_LIGHT,
        theme=gr.themes.Base(primary_hue="purple", neutral_hue="slate"),
        favicon_path=str(ASSETS / "lexia_mark.png"),  # LEXIA mark in the browser tab
    )
