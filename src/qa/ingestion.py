"""Reading user documents: PDF or TXT -> clean text -> passages (Milestone M9).

Only text-based PDFs are supported: a scanned PDF has no text layer (OCR is out of scope).
Passages never cross pages, so every answer can be shown with its page number.
"""

from __future__ import annotations

import re
from pathlib import Path

from qa.segmentation import segment_document


def read_document_pages(path: str | Path) -> list[dict]:
    """[{"page": 1, "text": ...}, ...]; a TXT file is one page."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".txt":
        return [{"page": 1, "text": path.read_text(encoding="utf-8", errors="replace")}]
    if suffix == ".pdf":
        import pymupdf

        with pymupdf.open(path) as document:
            return [{"page": number, "text": page.get_text("text")} for number, page in enumerate(document, start=1)]
    raise ValueError(f"unsupported file type '{suffix}': use .pdf or .txt")


def clean_extracted_text(text: str) -> str:
    """Undo typical PDF extraction damage.

    "infor-\\nmation" -> "information"   (word hyphenated at a line break)
    single line breaks -> spaces         (PDF lines are layout, not sentences)
    blank lines are kept                 (they mark paragraphs)
    """
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n", "\n\n", text)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    return text.strip()


def document_to_passages(path: str | Path, target_words: int = 120, max_words: int = 150) -> list[dict]:
    """Passages for the retriever: [{"passage_id", "context", "page"}]."""
    passages = []
    for page in read_document_pages(path):
        text = clean_extracted_text(page["text"])
        if not text:
            continue
        for passage in segment_document(text, target_words, max_words):
            passages.append({
                "passage_id": f"page{page['page']}_p{passage['passage_index']}",
                "context": passage["text"],
                "page": page["page"],
            })
    if not passages:
        raise ValueError("No text found in this document. Is it a scanned PDF? (OCR is not supported.)")
    return passages
