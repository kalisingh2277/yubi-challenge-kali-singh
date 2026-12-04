"""Text normalisation shared by the classifier and the rule detectors.

ASR output is lower-cased, unpunctuated and noisy, and collections calls in India
are frequently code-switched (Hinglish). Normalisation therefore:
  * folds unicode (NFKC) and case,
  * maps currency / percent symbols to words so "₹4,500" and "4500 rupees" share features,
  * collapses every number to a single placeholder token so the model learns
    *structure* ("overdue by 0 days") instead of memorising amounts.
"""

from __future__ import annotations

import re
import unicodedata

_NUM = re.compile(r"\d+(?:[.,]\d+)*")
_NON_WORD = re.compile(r"[^a-z0-9%\s']+")
_WS = re.compile(r"\s+")


def fold(text: str) -> str:
    return unicodedata.normalize("NFKC", text).lower()


def normalize_for_model(text: str) -> str:
    t = fold(text)
    t = t.replace("₹", " rupees ").replace("%", " percent ")
    t = re.sub(r"\brs\.?(?=\s|\d)", " rupees ", t)
    t = re.sub(r"\binr\b", " rupees ", t)
    t = _NUM.sub(" 0 ", t)
    t = _NON_WORD.sub(" ", t)
    return _WS.sub(" ", t).strip()
