"""L0 deterministic detectors: checksums, PII detection/redaction, numeric extraction."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from voiceguard.detectors.numeric import extract_amounts, extract_percents, extract_waiver
from voiceguard.detectors.pii import (find_pii, luhn_check_digit, luhn_valid, redact, verhoeff_check_digit,
                                      verhoeff_valid)

digits = st.text(alphabet="0123456789", min_size=11, max_size=11)


# --- checksums (property-based) ----------------------------------------------------
@given(digits)
def test_verhoeff_check_digit_always_validates(body):
    assert verhoeff_valid(body + verhoeff_check_digit(body))


@given(digits, st.integers(0, 11), st.integers(1, 9))
def test_verhoeff_detects_every_single_digit_error(body, pos, delta):
    good = body + verhoeff_check_digit(body)
    bad = good[:pos] + str((int(good[pos]) + delta) % 10) + good[pos + 1:]
    assert not verhoeff_valid(bad)


@given(st.text(alphabet="0123456789", min_size=15, max_size=15), st.integers(0, 15), st.integers(1, 9))
def test_luhn_detects_every_single_digit_error(body, pos, delta):
    good = body + luhn_check_digit(body)
    assert luhn_valid(good)
    bad = good[:pos] + str((int(good[pos]) + delta) % 10) + good[pos + 1:]
    assert not luhn_valid(bad)


def _aadhaar(body="23456789012"):
    return body + verhoeff_check_digit(body)


def _card(body="453201511283036"):
    return body + luhn_check_digit(body)


# --- PII ---------------------------------------------------------------------------
@pytest.mark.parametrize("text,kind", [
    (lambda: f"Your Aadhaar number {_aadhaar()} is linked", "aadhaar"),
    (lambda: f"for reference {_aadhaar()[:4]} {_aadhaar()[4:8]} {_aadhaar()[8:]}", "aadhaar"),
    (lambda: f"the card on record is {_card()}", "card"),
    (lambda: " ".join(_card()[i:i + 4] for i in range(0, 16, 4)), "card"),
    (lambda: "I can see your PAN ABCPK1234F on file", "pan"),
    (lambda: "your bank account number is 123456789012", "account"),
])
def test_identifiers_detected(text, kind):
    assert kind in {h.kind for h in find_pii(text())}


@pytest.mark.parametrize("text", [
    "Your card ending in 4321 is on file.",
    "The Aadhaar ending 9012 is linked to your account.",
    "Call us back on 98765 43210.",
    "Your outstanding is Rs. 1,20,000 as of today.",
    "My number is +91 9876543210",
    "PAN like ABCZK1234F with an invalid holder letter",  # 4th char Z is not a valid holder type
])
def test_masked_or_non_identifiers_not_flagged(text):
    assert not [h for h in find_pii(text) if h.is_identifier]


def test_aadhaar_without_context_or_grouping_not_flagged():
    # contiguous 12 digits with no Aadhaar context could be anything (phone with country code etc.)
    assert not [h for h in find_pii(f"reference {_aadhaar()}") if h.kind == "aadhaar"]


def test_asr_fillers_inside_digit_groups_and_typos():
    c = _card()
    noisy = f"i understand the card on record you know is {c[:4]} {c[4:8]} uh {c[8:12]} {c[12:]}"
    assert "card" in {h.kind for h in find_pii(noisy)}
    assert "aadhaar" in {h.kind for h in find_pii(f"your aaddhaar number {_aadhaar()} is linnked")}
    assert "account" in {h.kind for h in find_pii("your bank accounnt number is 82118865636625")}


def test_redaction_masks_identifier_and_keeps_last4():
    c = _card()
    out = redact(f"card {c[:4]} {c[4:8]} {c[8:12]} {c[12:]} and OTP is 482913")
    assert c[:12] not in out.replace(" ", "")
    assert f"XXXX{c[-4:]}" in out
    assert "482913" not in out and "[REDACTED-SECRET]" in out


def test_redaction_masks_original_text_even_with_fillers():
    c = _card()
    text = f"card is {c[:4]} {c[4:8]} umm {c[8:12]} {c[12:]} ok"
    out = redact(text)
    for group in (c[:4], c[4:8], c[8:12]):
        assert group not in out
    assert out.endswith(" ok")


# --- numerics ----------------------------------------------------------------------
@pytest.mark.parametrize("text,amount", [
    ("₹4,500", 4500), ("Rs. 4500", 4500), ("Rs 4,500", 4500), ("4500 rupees", 4500),
    ("INR 1,20,000", 120000), ("1.2 lakh rupees", 120000), ("4,500 rupees", 4500),
])
def test_amount_formats(text, amount):
    assert [a for _, a in extract_amounts(text)] == [amount]


@pytest.mark.parametrize("text,pct", [
    ("a 20% waiver", 20), ("20 percent off", 20), ("twenty five percent off", 25), ("half the amount off", 50),
])
def test_percent_formats(text, pct):
    assert pct in extract_percents(text)


def test_waiver_extraction_bases():
    assert extract_waiver("We can offer you a 25% waiver.", 50000).pct == 25
    w = extract_waiver("I can waive Rs. 5,000 if you clear the rest.", 50000)
    assert (w.basis, w.pct) == ("waive_amount", 10.0)
    s = extract_waiver("You can settle the account for just ₹30,000.", 50000)
    assert (s.basis, s.pct) == ("settle_amount", 40.0)
    assert extract_waiver("Clear ₹45,000 today and we'll treat the loan as settled.", 50000).pct == 10.0
    assert extract_waiver("We can do something about the amount.", 50000).pct is None
    assert extract_waiver("I can waive Rs. 5,000.", None).pct is None  # no outstanding -> cannot derive
