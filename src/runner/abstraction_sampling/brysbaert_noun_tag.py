"""
Heuristic English noun detection for Brysbaert-like word lists (no hand-tagged POS in sheet).

- **Single token** (no whitespace): treat as noun if WordNet has ≥1 ``NOUN`` synset; else fall back to
  NLTK ``pos_tag`` and accept ``NN``, ``NNS``, ``NNP``, ``NNPS``.
- **Phrase** (whitespace in ``Word``): ``word_tokenize`` + ``pos_tag``; noun if any token is tagged as
  one of those noun tags (ignores punctuation-only tokens).

Requires NLTK data (downloaded on first use): wordnet, punkt, averaged_perceptron_tagger_eng.
"""

from __future__ import annotations

from functools import lru_cache
from typing import FrozenSet

NOUN_TAGS: FrozenSet[str] = frozenset({"NN", "NNS", "NNP", "NNPS"})

_nltk_ready = False


def ensure_nltk_data() -> None:
    global _nltk_ready
    if _nltk_ready:
        return
    import nltk

    bundles = (
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
    )
    for path, name in bundles:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)
    _nltk_ready = True


@lru_cache(maxsize=131072)
def is_noun_english(surface: str) -> bool:
    """True if *surface* is classified as (containing) an English noun under the heuristic above."""
    s = str(surface).strip()
    if not s:
        return False
    if any(ch.isspace() for ch in s):
        return _phrase_has_noun_tag(s)
    return _single_token_noun(s.lower())


def _single_token_noun(lower: str) -> bool:
    ensure_nltk_data()
    from nltk import pos_tag
    from nltk.corpus import wordnet as wn

    if wn.synsets(lower, pos=wn.NOUN):
        return True
    tag = pos_tag([lower])[0][1]
    return tag in NOUN_TAGS


def _phrase_has_noun_tag(text: str) -> bool:
    ensure_nltk_data()
    from nltk import pos_tag, word_tokenize

    tokens = word_tokenize(text)
    if not tokens:
        return False
    tags = pos_tag(tokens)
    for tok, tag in tags:
        if not any(c.isalpha() for c in tok):
            continue
        if tag in NOUN_TAGS:
            return True
    return False


def parse_is_noun_cell(value) -> bool:
    """Excel / Python cell → bool for filtering."""
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(int(value) == 1)
    s = str(value).strip().lower()
    if s in {"1", "true", "yes", "y"}:
        return True
    if s in {"0", "false", "no", "n", ""}:
        return False
    try:
        return int(float(s)) == 1
    except ValueError:
        return False
