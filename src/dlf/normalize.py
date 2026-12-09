"""Text normalization and noise-phrase removal for marketplace listings."""

from __future__ import annotations

import re
import unicodedata


_WHITESPACE_RE = re.compile(r"\s+")
_EMPTY_PARENS_RE = re.compile(r"\(\s*\)|\[\s*\]")
_SEPARATORS_RE = re.compile(r"[|;,()\[\]/+]+")
_DASH_BETWEEN_WORDS_RE = re.compile(r"(?<!\d)-|-(?!\d)")


def strip_emojis(text: str) -> str:
    """Remove emoji and decorative symbols while keeping standard text."""
    kept: list[str] = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat in {"So", "Sk", "Cf", "Cc"}:
            kept.append(" ")
        else:
            kept.append(ch)
    return "".join(kept)


def normalize_raw(text: str) -> str:
    """Apply NFKC normalization, lowercasing, emoji stripping, and whitespace collapse."""
    if not text:
        return ""
    norm = unicodedata.normalize("NFKC", str(text)).lower()
    norm = strip_emojis(norm)
    return _WHITESPACE_RE.sub(" ", norm).strip()


def _phrase_to_regex(phrase: str) -> re.Pattern[str]:
    """Convert a noise phrase into a punctuation- and whitespace-tolerant regex."""
    tokens = re.findall(r"[a-z0-9%]+", phrase.lower())
    if not tokens:
        return re.compile(r"(?!)")
    sep = r"[\s|,\-+:/]*"
    pattern = sep.join(re.escape(tok) for tok in tokens)
    return re.compile(rf"(?<!\w){pattern}(?!\w)")


def strip_noise_phrases(text: str, noise_phrases: tuple[str, ...]) -> str:
    """Remove marketplace boilerplate phrases in a case- and punctuation-tolerant way."""
    if not text or not noise_phrases:
        return text
    result = text
    ordered = sorted(set(noise_phrases), key=len, reverse=True)
    for phrase in ordered:
        result = _phrase_to_regex(phrase).sub(" ", result)
    result = _EMPTY_PARENS_RE.sub(" ", result)
    return _WHITESPACE_RE.sub(" ", result).strip()


def clean_punctuation(text: str) -> str:
    """Replace punctuation separators with spaces while preserving decimal numbers."""
    if not text:
        return ""
    cleaned = _SEPARATORS_RE.sub(" ", text)
    cleaned = _DASH_BETWEEN_WORDS_RE.sub(" ", cleaned)
    # Remove stray trailing/leading punctuation on tokens except decimal dots
    cleaned = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def normalize_text(text: str, noise_phrases: tuple[str, ...] = ()) -> str:
    """Full normalization pipeline: NFKC, lowercase, emoji strip, noise strip, punctuation clean."""
    raw = normalize_raw(text)
    no_noise = strip_noise_phrases(raw, noise_phrases)
    return clean_punctuation(no_noise)
