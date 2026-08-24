"""Nettoyage et préparation des textes."""

from __future__ import annotations

import html
import re
import unicodedata


def remove_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(char for char in normalized if not unicodedata.combining(char))


def clean_text(text: str) -> str:
    """Nettoyage volontairement simple et reproductible."""
    if not isinstance(text, str):
        return ""

    text = html.unescape(text)
    text = text.lower()
    text = remove_accents(text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[’']", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
