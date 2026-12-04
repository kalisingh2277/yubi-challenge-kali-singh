"""ASR-style corruption: casing/punctuation loss, fillers, word drops, character typos.

Tokens containing digits are never altered, so amounts and identifiers stay
ground-truth-correct while the surrounding language gets noisy.
"""

from __future__ import annotations

import random
import re

FILLERS = ["uh", "umm", "you know", "like", "matlab", "haan", "actually", "so"]
_STRIP = re.compile(r"[,!?;:\"()]")


def _typo(word: str, rng: random.Random) -> str:
    i = rng.randrange(1, len(word) - 1)
    op = rng.random()
    if op < 0.33:
        return word[:i] + word[i + 1] + word[i] + word[i + 2 :]
    if op < 0.66:
        return word[:i] + word[i + 1 :]
    return word[:i] + word[i] + word[i:]


def asr_noise(text: str, rng: random.Random, strength: float = 1.0) -> str:
    words = text.split()
    out: list[str] = []
    for w in words:
        numeric = any(ch.isdigit() for ch in w)
        if not numeric and len(words) > 4 and rng.random() < 0.03 * strength:
            continue
        if not numeric and len(w) > 4 and rng.random() < 0.05 * strength:
            w = _typo(w, rng)
        out.append(w)
        if rng.random() < 0.04 * strength:
            out.append(rng.choice(FILLERS))
    s = " ".join(out)
    if rng.random() < 0.75:
        s = _STRIP.sub("", s.lower())
        s = re.sub(r"\.(\s|$)", r"\1", s)
    return s
