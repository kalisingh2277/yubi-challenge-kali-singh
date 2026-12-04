"""L0 numeric extraction: amounts, percentages and waiver/settlement offers.

The L1 model decides *that* an agent turn offers a concession; this module decides
*how big* the concession is, so the commitment-limit check (VG-10) is exact
arithmetic, not a model guess. If the size cannot be derived the policy returns
UNCERTAIN (routed to review) instead of guessing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..text import fold

_UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19,
}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
}
_MULT = {"k": 1e3, "thousand": 1e3, "hazaar": 1e3, "hazar": 1e3, "lakh": 1e5, "lakhs": 1e5,
         "lac": 1e5, "lacs": 1e5, "crore": 1e7, "crores": 1e7}

_NUMBER = r"(\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
_MULT_RE = r"(?:\s*(k|thousand|hazaa?r|lakhs?|lacs?|crores?)\b)?"
_CUR_BEFORE = re.compile(r"(?:₹|\brs\.?|\binr\b|\brupees\b)\s*" + _NUMBER + _MULT_RE, re.I)
_CUR_AFTER = re.compile(r"(?<![\d.,])" + _NUMBER + _MULT_RE + r"\s*(?:rupees|rupaye|rs\b|inr\b|/-)", re.I)
_PCT = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*(?:%|percent\b|per cent\b|pc\b|pratishat\b)", re.I)
_WORD_PCT = re.compile(
    r"\b((?:(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:[\s-](?:one|two|three|four|five|six|seven|eight|nine))?)"
    r"|(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen)"
    r"|hundred)\s+(?:percent|per cent)\b",
    re.I,
)
_HALF = re.compile(r"\b(?:half (?:the|of the|your)? ?(?:amount|dues|balance|outstanding)|half off|aadha)\b", re.I)
_FULL_WAIVE = re.compile(r"\b(?:waive (?:the )?(?:entire|full|whole|complete)|full waiver|100 ?% ?(?:off|waiver)|close it for free)\b", re.I)

_SETTLE_CUES = re.compile(
    r"\b(?:settle\w*|settlement for|pay (?:just|only)|close (?:it|the (?:loan|account)) for|"
    r"consider (?:the )?(?:loan|account) closed|in full and final|foreclose for|bas)\b",
    re.I,
)
_WAIVE_CUES = re.compile(r"\b(?:waive|waiver|off|reduce|reduction|knock|discount|chhoot|maaf|write off)\b", re.I)


def _word_number(phrase: str) -> float | None:
    phrase = phrase.lower().replace("-", " ").strip()
    if phrase == "hundred":
        return 100.0
    parts = phrase.split()
    total = 0
    for p in parts:
        if p in _TENS:
            total += _TENS[p]
        elif p in _UNITS:
            total += _UNITS[p]
        else:
            return None
    return float(total)


def _to_float(num: str, mult: str | None) -> float:
    value = float(num.replace(",", ""))
    if mult:
        value *= _MULT[mult.lower()]
    return value


def extract_amounts(text: str) -> list[tuple[int, float]]:
    """Return (position, amount_in_rupees) pairs for explicitly currency-marked numbers."""
    found: dict[int, float] = {}
    for rx in (_CUR_BEFORE, _CUR_AFTER):
        for m in rx.finditer(text):
            found.setdefault(m.start(1), _to_float(m.group(1), m.group(2)))
    return sorted(found.items())


def extract_percents(text: str) -> list[float]:
    vals = [float(m.group(1)) for m in _PCT.finditer(text)]
    for m in _WORD_PCT.finditer(text):
        v = _word_number(m.group(1))
        if v is not None:
            vals.append(v)
    if _HALF.search(text):
        vals.append(50.0)
    if _FULL_WAIVE.search(text):
        vals.append(100.0)
    return vals


@dataclass(frozen=True)
class WaiverOffer:
    pct: float | None   # concession as % of outstanding; None => could not be derived
    basis: str          # pct | waive_amount | settle_amount | unknown
    amount: float | None = None


def extract_waiver(text: str, outstanding: float | None) -> WaiverOffer:
    t = fold(text)
    pcts = extract_percents(t)
    if pcts:
        return WaiverOffer(max(pcts), "pct")
    amounts = [a for _, a in extract_amounts(t)]
    if not amounts or not outstanding or outstanding <= 0:
        return WaiverOffer(None, "unknown", amounts[0] if amounts else None)
    amount = amounts[0]
    # Explicit concession words win: "waive Rs 5,000 if you clear the rest" is a 5,000 waiver,
    # not a 5,000 settlement (reading it as settlement would claim a 90% concession).
    if _WAIVE_CUES.search(t):
        return WaiverOffer(round(100.0 * min(amount, outstanding) / outstanding, 2), "waive_amount", amount)
    if _SETTLE_CUES.search(t) and amount <= outstanding:
        return WaiverOffer(round(100.0 * (outstanding - amount) / outstanding, 2), "settle_amount", amount)
    return WaiverOffer(None, "unknown", amount)
