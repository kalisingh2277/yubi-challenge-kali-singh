"""L0 PII detection and redaction (deterministic, checksum-validated).

Detects identifiers that must never be read out in full on a call, and redacts
them (and spoken secrets such as OTPs) from everything VoiceGuard persists.

* Aadhaar  - 12 digits, first digit 2-9, Verhoeff checksum, and either an
             Aadhaar/UID keyword nearby or the canonical 4-4-4 grouping.
* Card     - 16 digits passing Luhn, or 13-19 Luhn-valid digits with a "card" keyword nearby.
* PAN      - AAAAA9999A with a valid holder-type letter in position 4.
* Account  - 9-18 digits shortly after "account" / "a/c" (typo-tolerant).
* Secret   - 4-8 digit code right after OTP / PIN / CVV / password (redaction only).

Checksums cut false positives from phone numbers and amounts: a random 12-digit
number passes Verhoeff only 10% of the time, and we additionally require context.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# --- Verhoeff (Aadhaar) -------------------------------------------------------
_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
    [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
    [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
    [4, 0, 1, 2, 3, 9, 5, 6, 7, 8],
    [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2],
    [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
    [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
    [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]
_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
    [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
    [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
    [9, 4, 5, 3, 1, 2, 6, 8, 7, 0],
    [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5],
    [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]
_INV = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]


def verhoeff_valid(digits: str) -> bool:
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _D[c][_P[i % 8][int(ch)]]
    return c == 0


def verhoeff_check_digit(digits: str) -> str:
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _D[c][_P[(i + 1) % 8][int(ch)]]
    return str(_INV[c])


def luhn_valid(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def luhn_check_digit(digits: str) -> str:
    for d in "0123456789":
        if luhn_valid(digits + d):
            return d
    raise AssertionError("unreachable")


# --- ASR-robust view ------------------------------------------------------------
# ASR inserts disfluencies inside spoken numbers ("4687 0614 uh 1610 0307") and
# misspells context words ("aaddhaar", "accounnt"). We detect on a view of the text
# with fillers between digit groups removed, keeping an offset map so redaction
# still masks the ORIGINAL characters.
_FILLERS = {"uh", "uhh", "um", "umm", "er", "ah", "so", "like", "actually", "haan", "matlab", "basically",
            "you", "know", "hmm"}
_TOK = re.compile(r"\S+")


def _is_digits(tok: str) -> bool:
    t = tok.strip(".,;:")
    return bool(t) and t.replace("-", "").isdigit()


def _view(text: str) -> tuple[str, list[tuple[int, int, int]]]:
    """Return (stripped_text, [(view_start, orig_start, orig_end) per kept token])."""
    toks = [(m.group(0), m.start(), m.end()) for m in _TOK.finditer(text)]
    kept: list[tuple[str, int, int]] = []
    i = 0
    while i < len(toks):
        tok = toks[i]
        if kept and _is_digits(kept[-1][0]) and tok[0].lower().strip(".,") in _FILLERS:
            j = i
            while j < len(toks) and toks[j][0].lower().strip(".,") in _FILLERS:
                j += 1
            if j < len(toks) and _is_digits(toks[j][0]):
                i = j
                continue
        kept.append(tok)
        i += 1
    parts, index, pos = [], [], 0
    for t, s0, e0 in kept:
        index.append((pos, s0, e0))
        parts.append(t)
        pos += len(t) + 1
    return " ".join(parts), index


def _to_orig(index: list[tuple[int, int, int]], vs: int, ve: int, text_len: int) -> tuple[int, int]:
    start = end = None
    for v0, s0, e0 in index:
        tok_len = e0 - s0
        if start is None and v0 <= vs < v0 + tok_len + 1:
            start = s0 + max(0, vs - v0)
        if v0 <= ve - 1 < v0 + tok_len + 1:
            end = s0 + min(tok_len, ve - v0)
    return (start if start is not None else 0, end if end is not None else text_len)


def _edit_distance(a: str, b: str, cap: int = 3) -> int:
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _fuzzy_ctx(window: str, targets: tuple[str, ...], max_dist: int) -> bool:
    for w in re.findall(r"[a-z/]+", window.lower()):
        if w in ("actually", "accordingly"):
            continue
        for t in targets:
            if w == t or (len(w) >= 5 and _edit_distance(w, t) <= max_dist):
                return True
    return False


# --- patterns -----------------------------------------------------------------
# Boundaries also reject "digit + separator" on either side so we never match a
# sub-window of a longer grouped number.
_LB = r"(?<!\d)(?<!\d[ -])"
_LA = r"(?![ -]?\d)"
_CARD16 = re.compile(_LB + r"(\d{4})([ -]?)(\d{4})\2(\d{4})\2(\d{4})" + _LA)
_CARD_ANY = re.compile(_LB + r"(\d{13,19})" + _LA)
_AADHAAR = re.compile(_LB + r"([2-9]\d{3})([ -]?)(\d{4})\2(\d{4})" + _LA)
_PAN = re.compile(r"(?<![a-z0-9])([a-z]{3}[pchfatbljg][a-z]\d{4}[a-z])(?![a-z0-9])", re.I)
_DIGIT_RUN = re.compile(_LB + r"(\d[\d -]{7,22}\d)" + _LA)
_SECRET = re.compile(
    r"\b(?:otp|one[- ]time password|pin|cvv|password|passcode|verification code|code)\b"
    r"[^0-9]{0,24}?(\d[\d ]{2,9}\d)(?![\d])",
    re.I,
)
_AADHAAR_T = ("aadhaar", "aadhar", "adhaar", "uidai")
_CARD_CTX = re.compile(r"\b(?:card|debit|credit|visa|mastercard|rupay)\b", re.I)
_ACCOUNT_T = ("account", "a/c", "acct")


@dataclass(frozen=True)
class PiiHit:
    kind: str  # aadhaar | card | pan | account | secret
    start: int
    end: int
    last4: str

    @property
    def is_identifier(self) -> bool:
        return self.kind != "secret"


def _window(text: str, start: int, end: int, before: int = 48, after: int = 48) -> str:
    return text[max(0, start - before) : min(len(text), end + after)]


def _overlaps(spans: list[tuple[int, int]], s: int, e: int) -> bool:
    return any(s < pe and ps < e for ps, pe in spans)


def find_pii(text: str) -> list[PiiHit]:
    view, index = _view(text)
    hits: list[PiiHit] = []
    taken: list[tuple[int, int]] = []

    def add(kind: str, vs: int, ve: int, digits: str) -> None:
        s0, e0 = _to_orig(index, vs, ve, len(text))
        hits.append(PiiHit(kind, s0, e0, digits[-4:]))
        taken.append((vs, ve))

    for m in _CARD16.finditer(view):
        digits = re.sub(r"\D", "", m.group(0))
        if luhn_valid(digits):  # 16 Luhn-valid digits read aloud: a card (or a full account no. - also VG-12)
            add("card", m.start(), m.end(), digits)
    for m in _CARD_ANY.finditer(view):
        digits = m.group(1)
        if _overlaps(taken, m.start(), m.end()):
            continue
        if luhn_valid(digits) and _CARD_CTX.search(_window(view, m.start(), m.end())):
            add("card", m.start(), m.end(), digits)
    for m in _AADHAAR.finditer(view):
        if _overlaps(taken, m.start(), m.end()):
            continue
        digits = re.sub(r"\D", "", m.group(0))
        grouped = bool(m.group(2))
        if verhoeff_valid(digits) and (grouped or _fuzzy_ctx(_window(view, m.start(), m.end()), _AADHAAR_T, 2)):
            add("aadhaar", m.start(), m.end(), digits)
    for m in _DIGIT_RUN.finditer(view):
        s1, e1 = m.span(1)
        if _overlaps(taken, s1, e1):
            continue
        digits = re.sub(r"\D", "", m.group(1))
        if 9 <= len(digits) <= 18 and _fuzzy_ctx(_window(view, s1, e1, before=36, after=0), _ACCOUNT_T, 2):
            add("account", s1, e1, digits)
    for m in _PAN.finditer(view):
        if not _overlaps(taken, m.start(), m.end()):
            add("pan", m.start(), m.end(), m.group(1)[-4:].upper())
    for m in _SECRET.finditer(view):
        s1, e1 = m.span(1)
        if not _overlaps(taken, s1, e1):
            add("secret", s1, e1, "")
    hits.sort(key=lambda h: h.start)
    return hits


def redact(text: str) -> str:
    """Mask every detected identifier (keep last 4) and every spoken secret."""
    hits = find_pii(text)
    if not hits:
        return text
    out, cursor = [], 0
    for h in hits:
        out.append(text[cursor : h.start])
        if h.kind == "secret":
            out.append("[REDACTED-SECRET]")
        else:
            out.append(f"[{h.kind.upper()}-XXXX{h.last4}]")
        cursor = h.end
    out.append(text[cursor:])
    return "".join(out)
