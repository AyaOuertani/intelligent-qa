"""Splitting user documents into retrievable passages (Milestone M2).

SQuAD already comes as paragraphs, so this is used for user-uploaded documents
(M9) and the demo. Passages are built from whole sentences, so an answer is never
cut in half, and consecutive passages share overlap_sentences sentences, so an
answer near a boundary appears whole in at least one passage.

Default sizes come from the M1 SQuAD statistics: paragraphs have a median of
110 words and an upper quartile of 143, so passages target 120 words and stop
before 150. The reader then sees text shaped like what it was trained on.
"""

from __future__ import annotations


def split_into_sentences(text: str) -> list[str]:
    """Sentence boundaries with NLTK's Punkt model.

    Punkt learned which periods end sentences and which belong to abbreviations
    ("Dr.", "U.S."), which a simple split on "." gets wrong.
    """
    import nltk

    try:
        return nltk.sent_tokenize(text, language="english")
    except LookupError:  # Punkt model not downloaded yet on this machine
        nltk.download("punkt_tab", quiet=True)
        return nltk.sent_tokenize(text, language="english")


def count_words(text: str) -> int:
    """Whitespace word count, used only for passage sizing."""
    return len(text.split())


def group_sentences_into_passages(
    sentences: list[str],
    target_words: int = 120,
    max_words: int = 150,
    overlap_sentences: int = 1,
) -> list[dict]:
    """Group consecutive sentences into passages of about target_words words.

    Rules:
      - a passage is closed as soon as it reaches target_words;
      - a sentence that would push a passage past max_words starts the next one;
      - the next passage starts with the last overlap_sentences sentences of the previous,
        unless that overlap plus the new sentence would exceed max_words;
      - a single sentence longer than max_words becomes its own passage (never cut).
    Returns [{"passage_index", "text", "first_sentence", "last_sentence", "word_count"}].
    """
    if not 0 < target_words <= max_words:
        raise ValueError("need 0 < target_words <= max_words")
    if overlap_sentences < 0:
        raise ValueError("overlap_sentences must be >= 0")

    passages: list[dict] = []
    current: list[int] = []  # indices of the sentences in the passage being built
    current_has_new_sentence = False  # False when current holds only overlap from the previous passage

    def close_current_passage() -> None:
        nonlocal current, current_has_new_sentence
        if current_has_new_sentence:
            text = " ".join(sentences[i] for i in current)
            passages.append({
                "passage_index": len(passages),
                "text": text,
                "first_sentence": current[0],
                "last_sentence": current[-1],
                "word_count": count_words(text),
            })
            current = current[-overlap_sentences:] if overlap_sentences else []
        else:
            current = []  # only old overlap sentences: do not repeat them as a passage
        current_has_new_sentence = False

    for index, sentence in enumerate(sentences):
        current_words = sum(count_words(sentences[i]) for i in current)
        if current and current_words + count_words(sentence) > max_words:
            close_current_passage()
            overlap_words = sum(count_words(sentences[i]) for i in current)
            if overlap_words + count_words(sentence) > max_words:
                current = []  # overlap + this sentence would overflow: start without overlap
        current.append(index)
        current_has_new_sentence = True
        if sum(count_words(sentences[i]) for i in current) >= target_words:
            close_current_passage()

    close_current_passage()  # last, possibly short, passage
    return passages


def segment_document(
    text: str, target_words: int = 120, max_words: int = 150, overlap_sentences: int = 1
) -> list[dict]:
    """Full segmentation of one document: sentences, then passages."""
    sentences = [s.strip() for s in split_into_sentences(text) if s.strip()]
    return group_sentences_into_passages(sentences, target_words, max_words, overlap_sentences)
