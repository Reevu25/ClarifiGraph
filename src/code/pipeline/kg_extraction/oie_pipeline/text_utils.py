"""
Shared text helpers used across the pipeline:

  - clean_text()              : Unicode/HTML/whitespace normalization for raw stories
  - ENTITY_BLACKLIST          : pronouns/quantifiers that must never be entities
  - _has_negation_conflict()  : guards relation merges (NOT_X vs X, antonyms)
"""

import html
import re
import unicodedata


# ── Pronoun / quantifier blacklist (used by triple cleaning) ──────────────────
ENTITY_BLACKLIST = {
    "i", "he", "she", "it", "they", "we", "you", "me", "him", "her",
    "none", "nothing", "anything", "everything", "something",
    "everyone", "someone", "nobody", "lot", "lots", "many", "some",
    "all", "few", "much", "more", "less", "other", "others",
}


# ── Negation / antonym guards (used by relation canonicalization) ─────────────
NEGATION_PREFIXES = [
    "NOT_", "NO_", "UN_", "NEVER_", "LACKS_", "WITHOUT_",
    "ANTI_", "NON_", "DIS_", "COUNTER_", "MIS_", "FAILED_TO_",
    "REFUSED_TO_", "UNABLE_TO_", "STOPPED_",
]

ANTONYM_PAIRS = [
    ("LOVES", "HATES"), ("TRUSTS", "DISTRUSTS"),
    ("SUPPORTS", "OPPOSES"), ("ACCEPTS", "REJECTS"),
    ("STARTS", "ENDS"), ("OPENS", "CLOSES"),
    ("CREATES", "DESTROYS"), ("JOINS", "LEAVES"),
    ("ALLOWS", "FORBIDS"), ("AGREES", "DISAGREES"),
    ("BEFORE", "AFTER"), ("APPEARS", "DISAPPEARS"),
]


def _has_negation_conflict(rel_a, rel_b):
    a, b = rel_a.upper(), rel_b.upper()
    for prefix in NEGATION_PREFIXES:
        if a.startswith(prefix):
            stem = a[len(prefix):]
            if stem == b or b.endswith(stem):
                return True
        if b.startswith(prefix):
            stem = b[len(prefix):]
            if stem == a or a.endswith(stem):
                return True
    for pa, pb in ANTONYM_PAIRS:
        if (pa in a and pb in b) or (pb in a and pa in b):
            return True
    return False


def clean_text(text: str) -> str:
    """Normalize raw story text before it enters the pipeline."""

    # ── 1. HTML entities ─────────────────────────────────────────────────────
    text = html.unescape(text)

    # ── 2. Unicode normalization (NFKC collapses space variants & ligatures) ─
    text = unicodedata.normalize('NFKC', text)

    # ── 3. Invisible / control characters ────────────────────────────────────
    text = re.sub(r'[​‌‍﻿]', '', text)         # zero-width
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)   # control (keep \n \t)

    # ── 4. Quote normalization (curly -> straight) ───────────────────────────
    text = text.replace('‘', "'").replace('’', "'")
    text = text.replace('“', '"').replace('”', '"')
    text = text.replace('‚', "'").replace('„', '"')

    # ── 5. Dash normalization ────────────────────────────────────────────────
    text = re.sub(r'—', ' - ', text)   # em dash -> spaced hyphen
    text = re.sub(r'–', '-', text)     # en dash -> hyphen

    # ── 6. Ellipsis & repeated punctuation ───────────────────────────────────
    text = text.replace('…', '...')
    text = re.sub(r'\.{4,}', '...', text)
    text = re.sub(r'!{2,}', '!', text)
    text = re.sub(r'\?{2,}', '?', text)

    # ── 7. Line endings -> Unix ──────────────────────────────────────────────
    text = text.replace('\r\n', '\n').replace('\r', '\n')

    # ── 8. Whitespace normalization ──────────────────────────────────────────
    text = re.sub(r'[ \t]+', ' ', text)
    text = '\n'.join(line.strip() for line in text.split('\n'))
    text = re.sub(r'\n{3,}', '\n\n', text)

    return text.strip()
