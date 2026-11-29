"""Tests for M8 (pipeline) and M9 (document ingestion), with a fake reader: offline and fast."""

import pytest

from qa.ingestion import clean_extracted_text, document_to_passages, read_document_pages
from qa.pipeline import QuestionAnsweringPipeline, combine_reader_outputs
from qa.preprocessing import LexicalPreprocessingConfig
from qa.retrieval.bm25 import Bm25Retriever

PREP = LexicalPreprocessingConfig(stopwords=frozenset({"the", "was", "when", "in", "is", "of", "what"}))


class FakeReader:
    """Answers with the first 4-digit number in the passage; no number = 'no answer'."""

    def read(self, questions, contexts):
        import re

        outputs = []
        for context in contexts:
            match = re.search(r"\d{4}", context)
            if match:
                outputs.append({"answer": match.group(), "start_char": match.start(), "end_char": match.end(),
                                "span_score": 10.0, "null_score": 2.0})
            else:
                outputs.append({"answer": "", "start_char": None, "end_char": None,
                                "span_score": 1.0, "null_score": 5.0})
        return outputs


PASSAGES = [
    {"passage_id": "a", "context": "Artificial intelligence was founded as a discipline in 1956.", "page": 1},
    {"passage_id": "b", "context": "Paris is the capital of France.", "page": 2},
]


def make_pipeline(threshold=0.0, top_k=2):
    pipeline = QuestionAnsweringPipeline(FakeReader(), threshold, top_k, lambda: Bm25Retriever(PREP))
    pipeline.index(PASSAGES)
    return pipeline


def test_pipeline_returns_answer_with_its_passage_and_page():
    result = make_pipeline().ask("When was artificial intelligence founded?")
    assert result["is_answer"] and result["answer"] == "1956"
    assert result["passage"]["page"] == 1
    assert result["passage"]["context"][result["start_char"] : result["end_char"]] == "1956"


def test_pipeline_abstains_below_threshold():
    # score_diff = 10 - 2 = 8 for the passage with a year: a threshold of 9 must reject it
    assert not make_pipeline(threshold=9.0).ask("When was artificial intelligence founded?")["is_answer"]


def test_combine_uses_best_span_and_lowest_null_score():
    outputs = [
        {"answer": "", "span_score": 1.0, "null_score": 5.0},
        {"answer": "1956", "span_score": 10.0, "null_score": 2.0},
    ]
    best = combine_reader_outputs(outputs)
    assert best["answer"] == "1956" and best["passage_rank"] == 1 and best["score_diff"] == 8.0


def test_clean_extracted_text_fixes_pdf_line_breaks():
    raw = "Artificial intel-\nligence was\nfounded in 1956.\n\nNew paragraph."
    assert clean_extracted_text(raw) == "Artificial intelligence was founded in 1956.\n\nNew paragraph."


def test_txt_document_becomes_passages(tmp_path):
    path = tmp_path / "doc.txt"
    path.write_text("Artificial intelligence was founded in 1956. Paris is in France.", encoding="utf-8")
    pages = read_document_pages(path)
    assert len(pages) == 1 and pages[0]["page"] == 1
    try:
        passages = document_to_passages(path)
    except LookupError:
        pytest.skip("NLTK Punkt model not available (no internet)")
    assert passages[0]["page"] == 1 and "1956" in passages[0]["context"]


def test_pdf_pages_keep_their_numbers(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    document = pymupdf.open()
    for text in ("First page about Paris.", "Second page founded in 1956."):
        document.new_page().insert_text((72, 72), text)
    path = tmp_path / "doc.pdf"
    document.save(path)
    pages = read_document_pages(path)
    assert [p["page"] for p in pages] == [1, 2]
    assert "1956" in pages[1]["text"]


def test_empty_document_is_rejected(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("   ", encoding="utf-8")
    with pytest.raises(ValueError):
        document_to_passages(path)


def test_unsupported_file_type_is_rejected(tmp_path):
    path = tmp_path / "doc.docx"
    path.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError):
        read_document_pages(path)
