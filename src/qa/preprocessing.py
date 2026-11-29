from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

from qa.stopwords import load_english_stopwords

# One token = a run of Unicode letters or digits. [^\W_] means "a word character
# that is not an underscore", so "é" and "ß" are kept, punctuation splits tokens.
TOKEN_PATTERN = re.compile(r"[^\W_]+")


@dataclass(frozen=True)
class LexicalPreprocessingConfig:
    """Switches for each optional step; Experiment A compares combinations of them.

    frozen=True makes a config immutable and hashable, so it can be logged
    and used as a dictionary key when comparing results.
    """

    fold_accents: bool = True
    lowercase: bool = True
    remove_stopwords: bool = True
    stem: bool = False
    stopwords: frozenset[str] | None = None  # None = NLTK English list


def normalise_unicode(text: str) -> str:
    """NFKC turns visually equivalent characters into one standard form."""
    return unicodedata.normalize("NFKC", text)


def fold_accents(text: str) -> str:
    """Remove diacritics: 'Beyoncé' -> 'Beyonce'.

    NFKD splits 'é' into 'e' + a combining accent mark; we then drop the marks.
    Users often type names without accents, so folding helps exact-word matching.
    """
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def tokenize_words(text: str) -> list[str]:
    """Split into runs of letters/digits: "U.S. in 1956!" -> ["U", "S", "in", "1956"]."""
    return TOKEN_PATTERN.findall(text)


@lru_cache(maxsize=1)
def _porter_stemmer():
    from nltk.stem import PorterStemmer  # rule-based: needs no download

    return PorterStemmer()


def stem_tokens(tokens: list[str]) -> list[str]:
    """Porter stemming: strip suffixes by rules ('connected', 'connecting' -> 'connect')."""
    stemmer = _porter_stemmer()
    return [stemmer.stem(token) for token in tokens]


def preprocess_for_lexical_retrieval(
    text: str, config: LexicalPreprocessingConfig = LexicalPreprocessingConfig()
) -> list[str]:
    """Turn raw text into the token list that TF-IDF / BM25 index and match."""
    text = normalise_unicode(text)
    if config.fold_accents:
        text = fold_accents(text)
    if config.lowercase:
        text = text.lower()
    tokens = tokenize_words(text)
    if config.remove_stopwords:
        stopwords = config.stopwords if config.stopwords is not None else load_english_stopwords()
        tokens = [token for token in tokens if token not in stopwords]
    if config.stem:
        tokens = stem_tokens(tokens)
    return tokens
