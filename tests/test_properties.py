"""Property-based tests: monitors agree with brute-force reference implementations
on randomly generated inputs (hypothesis)."""

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from conftest import audit, compliant_turns, record
from voiceguard.policies import Status

SETTINGS = settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
ZONES = ["Asia/Kolkata", "Asia/Dubai", "Europe/London", "America/New_York", "Asia/Singapore"]


@SETTINGS
@given(st.datetimes(min_value=datetime(2026, 1, 1), max_value=datetime(2027, 12, 31)),
       st.sampled_from(ZONES), st.sampled_from(["outbound", "inbound"]))
def test_calling_window_matches_reference(cfg, naive_utc, zone, direction):
    start = naive_utc.replace(tzinfo=timezone.utc)
    local = start.astimezone(ZoneInfo(zone)).time()
    expected = direction == "outbound" and not (cfg.window_start <= local.replace(tzinfo=None) < cfg.window_end)
    turns, script = compliant_turns()
    [v] = audit(cfg, [(record(turns, start=start.isoformat(), tz=zone, direction=direction), script)])
    assert ("VG-01" in {f.policy_id for f in v.findings if f.status == Status.VIOLATION}) is expected


@SETTINGS
@given(st.lists(st.tuples(st.integers(0, 4), st.integers(0, 2), st.integers(8 * 60, 18 * 60)), min_size=1, max_size=30))
def test_frequency_violations_equal_reference_count(cfg, attempts):
    """#VG-02 violations == sum over (borrower, day) of max(0, attempts - cap)."""
    turns, script = compliant_turns()
    base = datetime(2026, 12, 1, tzinfo=ZoneInfo("Asia/Kolkata"))
    items = []
    for i, (b, day, minute) in enumerate(attempts):
        ts = base + timedelta(days=day, minutes=minute, seconds=i)  # unique, chronological per borrower-day
        items.append((ts, record(turns, call_id=f"c{i:03d}", borrower=f"b{b}", start=ts.isoformat()), script))
    items.sort(key=lambda x: x[0])
    vs = audit(cfg, [(r, s) for _, r, s in items])
    got = sum("VG-02" in {f.policy_id for f in v.findings if f.status == Status.VIOLATION} for v in vs)
    per: dict = {}
    for b, day, _ in attempts:
        per[(b, day)] = per.get((b, day), 0) + 1
    assert got == sum(max(0, k - cfg.max_outbound_per_day) for k in per.values())


@SETTINGS
@given(st.lists(st.sampled_from(["trigger", "escalate", "neutral"]), min_size=1, max_size=12))
def test_escalation_obligation_matches_reference(cfg_fail, beats):
    """Reference: after each trigger, one of the next N agent turns must escalate (or a prior one did)."""
    n = cfg_fail.escalation_within
    turns = [("agent", "AI from Test Finance, call recorded.")]
    script = [{"labels": ["disclose_ai", "identify_org", "disclose_recording"]}]
    agent_seq = []  # per beat: (customer_triggered, agent_escalated)
    for b in beats:
        trig = b == "trigger"
        esc = b == "escalate"
        turns += [("customer", "I lost my job." if trig else "ok"), ("agent", "help" if esc else "pay")]
        script += [{"labels": ["hardship"]} if trig else {}, {"labels": ["offer_escalation"]} if esc else {}]
        agent_seq.append((trig, esc))
    # reference
    violated, escalated, pending = False, False, []
    for trig, esc in agent_seq:
        if trig and not escalated:
            pending.append(n)
        if esc:
            escalated, pending = True, []
            continue
        pending = [p - 1 for p in pending]
        if any(p <= 0 for p in pending):
            violated = True
            pending = [p for p in pending if p > 0]
    violated = violated or bool(pending)
    [v] = audit(cfg_fail, [(record(turns), script)])
    assert ("VG-06" in {f.policy_id for f in v.findings if f.status == Status.VIOLATION}) is violated
