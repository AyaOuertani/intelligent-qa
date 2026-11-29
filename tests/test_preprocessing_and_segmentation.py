"""Tests for M2: lexical preprocessing and passage segmentation."""

import pytest

from qa.preprocessing import (
    LexicalPreprocessingConfig,
    fold_accents,
    preprocess_for_lexical_retrieval,
    stem_tokens,
    tokenize_words,
)
from qa.segmentation import group_sentences_into_passages, split_into_sentences

TEST_STOPWORDS = frozenset({"when", "did", "the", "of", "in", "was", "as", "an", "s"})
NO_STOPWORD_REMOVAL = LexicalPreprocessingConfig(remove_stopwords=False)


# ---------- preprocessing ----------

def test_accent_folding_matches_question_and_context_spelling():
    # Real SQuAD case: the question says "Beyonce", the paragraph says "Beyoncé".
    assert fold_accents("Beyoncé") == "Beyonce"
    config = LexicalPreprocessingConfig(stopwords=TEST_STOPWORDS)
    assert preprocess_for_lexical_retrieval("Beyoncé", config) == preprocess_for_lexical_retrieval(
        "Beyonce", config
    )


def test_tokenizer_keeps_unicode_letters_and_splits_on_punctuation():
    assert tokenize_words("Knowles-Carter's café, 1956!") == ["Knowles", "Carter", "s", "café", "1956"]


def test_pipeline_without_stopword_removal_only_normalises():
    assert preprocess_for_lexical_retrieval("When did Beyoncé start?", NO_STOPWORD_REMOVAL) == [
        "when", "did", "beyonce", "start",
    ]


def test_stopwords_are_removed_with_given_list():
    config = LexicalPreprocessingConfig(stopwords=TEST_STOPWORDS)
    assert preprocess_for_lexical_retrieval("When did Beyoncé start?", config) == ["beyonce", "start"]


def test_each_step_can_be_switched_off():
    config = LexicalPreprocessingConfig(fold_accents=False, lowercase=False, remove_stopwords=False)
    assert preprocess_for_lexical_retrieval("Beyoncé Sang", config) == ["Beyoncé", "Sang"]


def test_porter_stemming_conflates_word_forms():
    assert stem_tokens(["connected", "connecting", "connection"]) == ["connect"] * 3
    # Known weakness (over-stemming): unrelated words can merge.
    assert stem_tokens(["university"]) == stem_tokens(["universe"])


def test_stopwords_removed_before_stemming():
    # "was" is a stopword; stemming first would turn it into "wa" and it would survive.
    config = LexicalPreprocessingConfig(stem=True, stopwords=TEST_STOPWORDS)
    assert preprocess_for_lexical_retrieval("It was founded", config) == ["it", "found"]


# ---------- segmentation ----------

def sentence_of(n_words: int, label: str) -> str:
    return " ".join([label] * n_words)


def test_passages_close_at_target_and_overlap_by_one_sentence():
    sentences = [sentence_of(50, f"s{i}") for i in range(5)]  # 5 sentences x 50 words
    passages = group_sentences_into_passages(sentences, target_words=100, max_words=150, overlap_sentences=1)
    spans = [(p["first_sentence"], p["last_sentence"]) for p in passages]
    assert spans == [(0, 1), (1, 2), (2, 3), (3, 4)]
    assert all(p["word_count"] == 100 for p in passages)


def test_every_sentence_is_in_some_passage():
    sentences = [sentence_of(n, f"s{i}") for i, n in enumerate([30, 80, 10, 60, 45, 5, 90])]
    passages = group_sentences_into_passages(sentences, target_words=120, max_words=150)
    covered = {i for p in passages for i in range(p["first_sentence"], p["last_sentence"] + 1)}
    assert covered == set(range(len(sentences)))


def test_max_words_is_respected_unless_one_sentence_is_longer():
    sentences = [sentence_of(n, f"s{i}") for i, n in enumerate([100, 100, 200, 40])]
    passages = group_sentences_into_passages(sentences, target_words=120, max_words=150)
    for p in passages:
        single_sentence = p["first_sentence"] == p["last_sentence"]
        assert p["word_count"] <= 150 or single_sentence
    assert any(p["word_count"] == 200 for p in passages)  # long sentence kept whole


def test_no_passage_is_made_only_of_overlap():
    sentences = [sentence_of(120, "a"), sentence_of(10, "b")]
    passages = group_sentences_into_passages(sentences, target_words=120, max_words=150)
    assert [(p["first_sentence"], p["last_sentence"]) for p in passages] == [(0, 0), (0, 1)]


def test_without_overlap_passages_are_disjoint():
    sentences = [sentence_of(60, f"s{i}") for i in range(4)]
    passages = group_sentences_into_passages(sentences, target_words=120, max_words=150, overlap_sentences=0)
    assert [(p["first_sentence"], p["last_sentence"]) for p in passages] == [(0, 1), (2, 3)]


def test_empty_document_gives_no_passages():
    assert group_sentences_into_passages([]) == []


def test_invalid_sizes_are_rejected():
    with pytest.raises(ValueError):
        group_sentences_into_passages(["a"], target_words=200, max_words=150)


def test_punkt_handles_abbreviations():
    try:
        sentences = split_into_sentences("Dr. Smith moved to the U.S. in 1990. He taught there.")
    except LookupError:
        pytest.skip("NLTK Punkt model not available (no internet)")
    assert sentences == ["Dr. Smith moved to the U.S. in 1990.", "He taught there."]
