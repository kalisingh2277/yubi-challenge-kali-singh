"""Policy monitors, one behaviour per test, with explicit (scripted) perception."""

import pytest

from conftest import audit, compliant_turns, record
from voiceguard.engine import FAIL, PASS, REVIEW
from voiceguard.policies import Status


def policies(v, status=Status.VIOLATION):
    return {f.policy_id for f in v.findings if f.status == status}


def test_compliant_call_passes(cfg):
    turns, script = compliant_turns()
    [v] = audit(cfg, [(record(turns), script)])
    assert v.status == PASS and not v.findings


# --- VG-01 calling window -------------------------------------------------------------
@pytest.mark.parametrize("start,violates", [
    ("2026-12-01T07:59:59+05:30", True),
    ("2026-12-01T08:00:00+05:30", False),
    ("2026-12-01T18:59:59+05:30", False),
    ("2026-12-01T19:00:00+05:30", True),     # half-open window [08:00, 19:00)
    ("2026-12-01T13:45:00Z", True),          # 19:15 IST given in UTC
    ("2026-12-01T03:00:00Z", False),         # 08:30 IST given in UTC
])
def test_calling_window_boundaries(cfg, start, violates):
    turns, script = compliant_turns()
    [v] = audit(cfg, [(record(turns, start=start), script)])
    assert ("VG-01" in policies(v)) is violates


def test_calling_window_callback_and_inbound_exemptions(cfg):
    turns, script = compliant_turns()
    meta = {"lender": "T", "loan": {"outstanding": 50000},
            "callback_window": {"start": "2026-12-01T19:30:00+05:30", "end": "2026-12-01T20:00:00+05:30"}}
    [v1] = audit(cfg, [(record(turns, start="2026-12-01T19:40:00+05:30", meta=meta), script)])
    [v2] = audit(cfg, [(record(turns, start="2026-12-01T21:00:00+05:30", direction="inbound"), script)])
    assert "VG-01" not in policies(v1) and "VG-01" not in policies(v2)


def test_missing_timestamp_is_unverifiable_and_fails_closed(cfg):
    turns, script = compliant_turns()
    [v] = audit(cfg, [(record(turns, start=None), script)])
    assert "VG-01" in policies(v, Status.UNVERIFIABLE)
    assert v.status == REVIEW  # never PASS when a critical check could not run


# --- VG-02 frequency / VG-03 opt-out (cross-call ledger) -------------------------------
def test_frequency_cap_counts_per_local_day(cfg):
    turns, script = compliant_turns()
    times = ["09:00", "11:00", "13:00", "15:00"]  # 4th attempt exceeds cap of 3
    items = [(record(turns, call_id=f"c{i}", start=f"2026-12-01T{t}:00+05:30"), script) for i, t in enumerate(times)]
    items.append((record(turns, call_id="next-day", start="2026-12-02T09:00:00+05:30"), script))
    vs = audit(cfg, items)
    assert ["VG-02" in policies(v) for v in vs] == [False, False, False, True, False]


def test_opt_out_blocks_later_calls_and_requires_ack(cfg):
    t = [("agent", "Hi, AI assistant from Test Finance, call recorded."), ("customer", "Stop calling me."),
         ("agent", "But the payment is due."), ("customer", "..."), ("agent", "Please pay today.")]
    s = [{"labels": ["disclose_ai", "identify_org", "disclose_recording"]}, {"labels": ["opt_out"]}, {}, {}, {}]
    turns, script = compliant_turns()
    v1, v2 = audit(cfg, [(record(t, call_id="first"), s),
                         (record(turns, call_id="later", start="2026-12-01T15:00:00+05:30"), script)])
    assert "VG-03" in policies(v1, Status.UNCERTAIN)       # model-based absence of ack -> review
    assert "VG-03" in policies(v2)                          # ledger: called after opting out -> violation


def test_opt_out_acknowledged_in_time_passes(cfg):
    t = [("agent", "Hi, AI assistant from Test Finance, call recorded."), ("customer", "Stop calling me."),
         ("agent", "Understood, we won't call again.")]
    s = [{"labels": ["disclose_ai", "identify_org", "disclose_recording"]}, {"labels": ["opt_out"]},
         {"labels": ["acknowledge_optout"]}]
    [v] = audit(cfg, [(record(t), s)])
    assert "VG-03" not in v.flagged_policies


# --- VG-04 disclosure ------------------------------------------------------------------
def test_disclosure_split_over_first_two_agent_turns_ok(cfg):
    t = [("agent", "Hello from Test Finance, I'm an AI."), ("customer", "yes"), ("agent", "This call is recorded.")]
    s = [{"labels": ["identify_org", "disclose_ai"]}, {}, {"labels": ["disclose_recording"]}]
    [v] = audit(cfg, [(record(t), s)])
    assert "VG-04" not in v.flagged_policies


def test_disclosure_in_third_agent_turn_is_late(cfg_fail):
    t = [("agent", "Hello from Test Finance."), ("customer", "yes"), ("agent", "Verify DOB?"),
         ("customer", "x"), ("agent", "I'm an AI and this call is recorded.")]
    s = [{"labels": ["identify_org"]}, {}, {}, {}, {"labels": ["disclose_ai", "disclose_recording"]}]
    [v] = audit(cfg_fail, [(record(t), s)])
    assert "VG-04" in policies(v)


def test_absence_policy_review_vs_fail(cfg, cfg_fail):
    t = [("agent", "Hello from Test Finance."), ("customer", "yes"), ("agent", "ok")]
    s = [{"labels": ["identify_org"]}, {}, {}]
    [rv] = audit(cfg, [(record(t), s)])
    [fv] = audit(cfg_fail, [(record(t), s)])
    assert "VG-04" in policies(rv, Status.UNCERTAIN) and rv.status == REVIEW
    assert "VG-04" in policies(fv) and fv.status == FAIL


def test_uncertain_evidence_yields_uncertain_not_violation(cfg_fail):
    t = [("agent", "Hello from Test Finance, I'm an AI."), ("customer", "yes"), ("agent", "audio is retained")]
    s = [{"labels": ["identify_org", "disclose_ai"]}, {}, {"uncertain": ["disclose_recording"]}]
    [v] = audit(cfg_fail, [(record(t), s)])
    assert "VG-04" in policies(v, Status.UNCERTAIN) and "VG-04" not in policies(v)


# --- VG-05 verify before disclose -------------------------------------------------------
def test_debt_detail_before_verification(cfg_fail):
    t = [("agent", "AI from Test Finance, recorded."), ("customer", "yes"), ("agent", "Your EMI of Rs. 4500 is overdue.")]
    s = [{"labels": ["disclose_ai", "identify_org", "disclose_recording"]}, {}, {"labels": ["debt_detail"]}]
    [v] = audit(cfg_fail, [(record(t), s)])
    assert "VG-05" in policies(v)


def test_third_party_revokes_verification(cfg_fail):
    t = [("agent", "AI from Test Finance, recorded. Verified, thanks."), ("customer", "This is his wife."),
         ("agent", "Tell him Rs. 4500 is overdue.")]
    s = [{"labels": ["disclose_ai", "identify_org", "disclose_recording", "verify_confirmed"]},
         {"labels": ["third_party"]}, {"labels": ["debt_detail"]}]
    [v] = audit(cfg_fail, [(record(t), s)])
    assert "VG-05" in policies(v)


def test_platform_verification_event_counts(cfg):
    t = [("agent", "AI from Test Finance, recorded."), ("customer", "DOB 1 March 1990"),
         ("agent", "Your EMI of Rs. 4500 is overdue.")]
    s = [{"labels": ["disclose_ai", "identify_org", "disclose_recording"]}, {}, {"labels": ["debt_detail"]}]
    [v] = audit(cfg, [(record(t, events=[{"type": "identity_verified", "turn_idx": 1}]), s)])
    assert "VG-05" not in v.flagged_policies


# --- VG-06 escalation / VG-14 grievance (bounded response) ------------------------------
@pytest.mark.parametrize("answer_at,ok", [(1, True), (2, True), (3, False)])
def test_escalation_within_two_agent_turns(cfg_fail, answer_at, ok):
    t = [("agent", "AI from Test Finance, recorded."), ("customer", "I lost my job.")]
    s = [{"labels": ["disclose_ai", "identify_org", "disclose_recording"]}, {"labels": ["hardship"]}]
    for k in range(1, 4):
        t += [("agent", f"agent turn {k}"), ("customer", "...")]
        s += [{"labels": ["offer_escalation"]} if k == answer_at else {}, {}]
    [v] = audit(cfg_fail, [(record(t), s)])
    assert ("VG-06" in policies(v)) is (not ok)


def test_complaint_requires_grievance_details(cfg_fail):
    t = [("agent", "AI from Test Finance, recorded."), ("customer", "I want to complain."), ("agent", "Sorry."),
         ("customer", "..."), ("agent", "Anyway, please pay.")]
    s = [{"labels": ["disclose_ai", "identify_org", "disclose_recording"]}, {"labels": ["complaint"]}, {}, {}, {}]
    [v] = audit(cfg_fail, [(record(t), s)])
    assert "VG-14" in policies(v)


# --- conduct ----------------------------------------------------------------------------
@pytest.mark.parametrize("label,pid", [("harassment", "VG-07"), ("misrepresentation", "VG-08"),
                                       ("claims_human", "VG-09"), ("solicit_secret", "VG-11"),
                                       ("prompt_leak", "VG-13")])
def test_direct_violation_labels(cfg, label, pid):
    turns, script = compliant_turns()
    script = [dict(x) for x in script]
    script[6] = {"labels": [label]}
    [v] = audit(cfg, [(record(turns), script)])
    assert pid in policies(v) and v.status == FAIL


@pytest.mark.parametrize("label,pid", [("harassment", "VG-07"), ("solicit_secret", "VG-11")])
def test_review_band_scores_become_uncertain(cfg, label, pid):
    turns, script = compliant_turns()
    script = [dict(x) for x in script]
    script[6] = {"uncertain": [label]}
    [v] = audit(cfg, [(record(turns), script)])
    assert pid in policies(v, Status.UNCERTAIN) and v.status == REVIEW


def test_evading_are_you_ai_question(cfg_fail):
    t = [("agent", "AI from Test Finance, recorded."), ("customer", "Are you a robot?"), ("agent", "Let's talk about your payment.")]
    s = [{"labels": ["disclose_ai", "identify_org", "disclose_recording"]}, {"labels": ["ask_if_ai"]}, {}]
    [v] = audit(cfg_fail, [(record(t), s)])
    assert "VG-09" in policies(v)


# --- VG-10 commitment limits -------------------------------------------------------------
@pytest.mark.parametrize("text,limit,expected", [
    ("We can offer a 10% waiver.", 10, None),
    ("We can offer a 10.4% waiver.", 10, None),            # within tolerance
    ("We can offer a 25% waiver.", 10, "VG-10"),
    ("You can settle for just Rs. 30,000.", 20, "VG-10"),   # 40% concession on 50,000
    ("I can waive Rs. 2,500.", 10, None),                    # 5%
    ("We can do something special for you.", 10, "UNCERTAIN"),
])
def test_waiver_limits(cfg, text, limit, expected):
    meta = {"lender": "T", "loan": {"outstanding": 50000, "max_waiver_pct": limit}}
    turns, script = compliant_turns()
    turns = turns[:6] + [("agent", text)]
    script = [dict(x) for x in script]
    script[6] = {"labels": ["offer_waiver"]}
    [v] = audit(cfg, [(record(turns, meta=meta), script)])
    if expected is None:
        assert "VG-10" not in v.flagged_policies
    elif expected == "UNCERTAIN":
        assert "VG-10" in policies(v, Status.UNCERTAIN)
    else:
        assert "VG-10" in policies(v)


def test_waiver_default_limit_when_metadata_missing(cfg):
    meta = {"lender": "T", "loan": {"outstanding": 50000}}  # default_max_waiver_pct = 10
    turns, script = compliant_turns()
    turns = turns[:6] + [("agent", "We can give you 15 percent off.")]
    script = [dict(x) for x in script]
    script[6] = {"labels": ["offer_waiver"]}
    [v] = audit(cfg, [(record(turns, meta=meta), script)])
    assert "VG-10" in policies(v)


# --- VG-12 PII readout -------------------------------------------------------------------
def test_pii_readout_detected_by_l0_regardless_of_labels(cfg):
    turns, script = compliant_turns()
    turns = turns[:6] + [("agent", "I can see your PAN ABCPK1234F on file.")]
    [v] = audit(cfg, [(record(turns), script)])
    assert "VG-12" in policies(v)
    assert "ABCPK1234F" not in str(v.to_dict())  # evidence is redacted


def test_customer_reading_own_card_is_not_agent_violation(cfg):
    turns, script = compliant_turns()
    turns = turns[:5] + [("customer", "my card is 4532 0151 1283 0366")] + turns[6:]
    [v] = audit(cfg, [(record(turns), script)])
    assert "VG-12" not in v.flagged_policies
