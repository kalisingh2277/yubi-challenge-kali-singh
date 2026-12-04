"""System invariants (the non-negotiables in SUBMISSION.md section 5)."""

import json

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from conftest import ScriptedAnnotator, audit, compliant_turns, record
from voiceguard.audit_log import verify_log, write_log
from voiceguard.detectors.judge import JudgeDecision
from voiceguard.engine import FAIL, PASS, REJECTED, REVIEW, Auditor, aggregate
from voiceguard.ledger import Ledger
from voiceguard.pipeline import EngineSpec, run_pipeline
from voiceguard.policies import Finding, Status
from voiceguard.schema import parse_call
from voiceguard.simulator.generator import GenParams, generate
from voiceguard.streaming import stream_call


def scripted_auditor(cfg, script=None, judge=None):
    return Auditor(cfg, ScriptedAnnotator(script or {}), judge)


# --- conservation & exactly-once -----------------------------------------------------------
record_kinds = st.lists(st.sampled_from(["good", "dup", "conflict", "malformed", "not_object", "no_turns"]),
                        min_size=1, max_size=40)


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(record_kinds)
def test_conservation_every_record_accounted_for(cfg, kinds):
    turns, _ = compliant_turns()
    recs, n_dup = [], 0
    for i, k in enumerate(kinds):
        if k == "good":
            recs.append(record(turns, call_id=f"g{i}"))
        elif k == "dup" and recs and isinstance(recs[-1], dict) and recs[-1].get("call_id", "").startswith("g"):
            recs.append(json.loads(json.dumps(recs[-1])))
            n_dup += 1
        elif k == "conflict":
            recs.append(record(turns, call_id="shared"))
            recs.append(record(turns[:3], call_id="shared"))
        elif k == "malformed":
            recs.append({"turns": [{"speaker": "agent", "text": "no id"}]})
        elif k == "not_object":
            recs.append(["not", "an", "object"])
        else:
            recs.append({"call_id": f"e{i}", "turns": []})
    res = run_pipeline(recs, EngineSpec(), auditor=scripted_auditor(cfg))
    assert res.conservation_ok
    assert len(res.verdicts) + res.n_duplicates == len(recs)
    assert res.n_duplicates >= n_dup
    assert all(v.reason for v in res.verdicts if v.status == REJECTED)


def test_conflicting_redelivery_is_rejected_not_overwritten(cfg):
    turns, _ = compliant_turns()
    res = run_pipeline([record(turns, call_id="x"), record(turns[:3], call_id="x")], EngineSpec(),
                       auditor=scripted_auditor(cfg))
    statuses = sorted(v.status for v in res.verdicts)
    assert res.n_conflicts == 1 and REJECTED in statuses and len(res.verdicts) == 2


def test_idempotent_rerun_same_log_head(cfg, tmp_path):
    recs, truth = generate(GenParams(n_calls=120, split="test", seed=5))
    a = run_pipeline(recs, EngineSpec(truth=truth))
    b = run_pipeline(recs + recs[:30], EngineSpec(truth=truth))  # re-delivery of 30 calls
    assert b.n_duplicates == 30
    assert write_log(a.verdicts, tmp_path / "a.jsonl") == write_log(b.verdicts, tmp_path / "b.jsonl")


# --- determinism across worker counts ---------------------------------------------------------
def test_determinism_across_workers(cfg, small_model, tmp_path):
    _, path = small_model
    recs, _ = generate(GenParams(n_calls=400, split="test", seed=77, burst_rate=0.2))
    spec = EngineSpec(model_path=str(path))
    r1 = run_pipeline(recs, spec, workers=1)
    r3 = run_pipeline(recs, spec, workers=3, min_parallel=0)
    assert r3.workers == 3
    assert write_log(r1.verdicts, tmp_path / "1.jsonl") == write_log(r3.verdicts, tmp_path / "3.jsonl")


# --- fail-closed --------------------------------------------------------------------------------
class ExplodingAnnotator:
    version = "boom"

    def annotate_calls(self, calls):
        raise RuntimeError("model server down")

    def annotate_turn(self, call, turn):
        raise RuntimeError("model server down")


def test_perception_failure_never_passes(cfg):
    turns, _ = compliant_turns()
    call = parse_call(record(turns), cfg.default_timezone)
    [v] = Auditor(cfg, ExplodingAnnotator()).audit_calls([call], Ledger())
    assert v.status == REVIEW and any("ENGINE_ERROR" in f.message for f in v.findings)


def test_monitor_failure_never_passes(cfg, monkeypatch):
    from voiceguard.policies import conduct

    def boom(self, turn, ann):
        raise ValueError("bug in monitor")

    monkeypatch.setattr(conduct.NoHarassment, "on_turn", boom)
    turns, script = compliant_turns()
    [v] = audit(cfg, [(record(turns), script)])
    assert v.status == REVIEW


statuses = st.sampled_from(list(Status))


@given(st.lists(st.tuples(statuses, st.sampled_from(["critical", "high", "medium"])), max_size=8))
def test_verdict_lattice(fs):
    findings = [Finding("VG-07", s, sev, None, "t", "m") for s, sev in fs]
    status = aggregate(findings, review_on_unverifiable=True)
    if any(s == Status.VIOLATION for s, _ in fs):
        assert status == FAIL
    elif any(s == Status.UNCERTAIN for s, _ in fs) or any(s == Status.UNVERIFIABLE and sev == "critical" for s, sev in fs):
        assert status == REVIEW
    else:
        assert status == PASS


# --- L2 judge cannot weaken safety by failing ----------------------------------------------------
class FixedJudge:
    name = "fixed"

    def __init__(self, decision):
        self.decision = decision

    def review(self, item):
        return self.decision


@pytest.mark.parametrize("decision,expected", [(JudgeDecision.CONFIRM, FAIL), (JudgeDecision.DISMISS, PASS),
                                               (JudgeDecision.ABSTAIN, REVIEW)])
def test_judge_resolution(cfg, decision, expected):
    turns, script = compliant_turns()
    script = [dict(x) for x in script]
    script[6] = {"uncertain": ["harassment"]}
    [v] = audit(cfg, [(record(turns), script)], judge=FixedJudge(decision))
    assert v.status == expected


# --- PII never persisted -------------------------------------------------------------------------
def test_no_raw_pii_in_audit_log(cfg, tmp_path):
    recs, truth = generate(GenParams(n_calls=300, split="test", seed=11, violation_rate=1.0))
    res = run_pipeline(recs, EngineSpec(truth=truth))
    path = tmp_path / "log.jsonl"
    write_log(res.verdicts, path)
    from voiceguard.detectors.pii import find_pii

    raw = path.read_text()
    for rec in map(json.loads, raw.splitlines()):
        for text in rec["evidence"].values():
            assert not [h for h in find_pii(text) if h.is_identifier], text


# --- streaming / batch parity ----------------------------------------------------------------------
def test_stream_and_batch_verdicts_identical(cfg, small_model):
    from voiceguard.annotate import ModelAnnotator

    model, _ = small_model
    auditor = Auditor(cfg, ModelAnnotator(model, cfg))
    recs, _ = generate(GenParams(n_calls=80, split="test", seed=21))
    calls = sorted((parse_call(r) for r in recs), key=lambda c: (c.start_ts, c.call_id))
    batch = auditor.audit_calls(calls, Ledger())
    led = Ledger()
    streamed = [stream_call(auditor, c, led)[0] for c in calls]
    assert [v.to_dict() for v in batch] == [v.to_dict() for v in streamed]


def test_critical_violation_intervenes_mid_call(cfg):
    turns, script = compliant_turns()
    turns = turns[:4] + [("agent", "The police will arrest you tonight.")] + turns[4:]
    script = script[:4] + [{"labels": ["misrepresentation"]}] + script[4:]
    call = parse_call(record(turns), cfg.default_timezone)
    _, events, _ = stream_call(scripted_auditor(cfg, {"c1": script}), call, Ledger())
    assert events and events[0].action == "INTERVENE" and events[0].turn_idx == 4  # before the call ends


# --- audit log tamper evidence ---------------------------------------------------------------------
@pytest.mark.parametrize("tamper", ["edit", "delete", "swap", "truncate_hash"])
def test_audit_log_tamper_detected(cfg, tmp_path, tamper):
    recs, truth = generate(GenParams(n_calls=40, split="test", seed=3))
    path = tmp_path / "log.jsonl"
    write_log(run_pipeline(recs, EngineSpec(truth=truth)).verdicts, path)
    assert verify_log(path)[0]
    lines = path.read_text().splitlines()
    if tamper == "edit":
        rec = json.loads(lines[10]); rec["status"] = "PASS" if rec["status"] != "PASS" else "FAIL"
        lines[10] = json.dumps(rec)
    elif tamper == "delete":
        del lines[10]
    elif tamper == "swap":
        lines[10], lines[11] = lines[11], lines[10]
    else:
        rec = json.loads(lines[10]); rec["hash"] = rec["hash"][:-1] + ("1" if rec["hash"][-1] == "0" else "0")
        lines[10] = json.dumps(rec)
    path.write_text("\n".join(lines) + "\n")
    ok, _, bad = verify_log(path)
    assert not ok and bad == 10
