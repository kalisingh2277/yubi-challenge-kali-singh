"""Audit engine: runs every policy monitor over a call and produces one Verdict.

Verdict lattice (worst wins):  FAIL > REVIEW > PASS.
  FAIL    - at least one confirmed VIOLATION
  REVIEW  - an UNCERTAIN finding the L2 judge did not resolve, or (fail-closed) a
            critical policy that could not be verified, or an internal error
  PASS    - every policy evaluated and satisfied
Errors never produce PASS: any exception inside perception or a monitor turns the
call into REVIEW with an ENGINE_ERROR finding.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

from .annotate import Annotation, Annotator
from .config import Config
from .detectors.judge import Judge, JudgeDecision, OfflineJudge, ReviewItem
from .detectors.pii import redact
from .ledger import Ledger
from .policies import MONITORS, CallContext, Finding, Status
from .schema import Call, Turn

PASS, FAIL, REVIEW, REJECTED = "PASS", "FAIL", "REVIEW", "REJECTED"


@dataclass(frozen=True)
class Verdict:
    call_id: str
    status: str
    findings: tuple[Finding, ...]
    input_hash: str
    borrower_id: str | None = None
    start_ts: str | None = None
    policy_version: str = ""
    model_version: str = ""
    evidence: dict[int, str] = field(default_factory=dict)  # turn_idx -> redacted text
    reason: str | None = None  # for REJECTED

    @property
    def violated_policies(self) -> frozenset[str]:
        return frozenset(f.policy_id for f in self.findings if f.status == Status.VIOLATION)

    @property
    def flagged_policies(self) -> frozenset[str]:
        return frozenset(f.policy_id for f in self.findings if f.status in (Status.VIOLATION, Status.UNCERTAIN))

    def to_dict(self) -> dict:
        return {
            "call_id": self.call_id,
            "status": self.status,
            "borrower_id": self.borrower_id,
            "start_ts": self.start_ts,
            "input_hash": self.input_hash,
            "policy_version": self.policy_version,
            "model_version": self.model_version,
            "findings": [f.to_dict() for f in self.findings],
            "evidence": {str(k): v for k, v in sorted(self.evidence.items())},
            "reason": self.reason,
        }


def aggregate(findings: Iterable[Finding], review_on_unverifiable: bool) -> str:
    status = PASS
    for f in findings:
        if f.status == Status.VIOLATION:
            return FAIL
        if f.status == Status.UNCERTAIN:
            status = REVIEW
        elif f.status == Status.UNVERIFIABLE and review_on_unverifiable and f.severity == "critical":
            status = REVIEW
    return status


def _dedupe(findings: list[Finding]) -> list[Finding]:
    """One finding per (policy, status), keeping the earliest turn; VIOLATION supersedes UNCERTAIN."""
    best: dict[tuple[str, Status], Finding] = {}
    for f in findings:
        key = (f.policy_id, f.status)
        cur = best.get(key)
        if cur is None or (f.turn_idx if f.turn_idx is not None else -1) < (cur.turn_idx if cur.turn_idx is not None else -1):
            best[key] = f
    violated = {p for (p, s) in best if s == Status.VIOLATION}
    out = [f for (p, s), f in best.items() if not (s == Status.UNCERTAIN and p in violated)]
    return sorted(out, key=lambda f: (f.policy_id, f.status.value))


class CallSession:
    """Incremental audit of one call. Used identically by batch and streaming paths."""

    def __init__(self, auditor: "Auditor", call: Call, ledger: Ledger):
        self.auditor = auditor
        self.call = call
        self.ledger = ledger
        attempt_no, opted = ledger.begin(call)
        ctx = CallContext(call, auditor.config, attempt_no, opted)
        self.monitors = [cls(ctx) for cls in MONITORS]
        self.findings: list[Finding] = []
        self.turns: list[Turn] = []
        self.opted_out_now = False
        self.error: str | None = None
        for m in self.monitors:
            self._run(lambda m=m: m.start())

    def _run(self, fn) -> list[Finding]:
        try:
            out = fn()
        except Exception as exc:  # noqa: BLE001 - fail closed
            self.error = f"{type(exc).__name__}: {exc}"
            return []
        self.findings.extend(out)
        return out

    def feed(self, turn: Turn, ann: Annotation) -> list[Finding]:
        self.turns.append(turn)
        if turn.speaker == "customer" and ann.has("opt_out"):
            self.opted_out_now = True
        new: list[Finding] = []
        for m in self.monitors:
            new.extend(self._run(lambda m=m: m.on_turn(turn, ann)))
        return new

    def close(self) -> Verdict:
        for m in self.monitors:
            self._run(lambda m=m: m.finish())
        self.ledger.end(self.call, self.opted_out_now)
        cfg = self.auditor.config
        findings = _dedupe(self.findings)
        findings = self.auditor.resolve_uncertain(self.call, findings)
        if self.error is not None:
            findings.append(Finding("ENGINE", Status.UNCERTAIN, "critical", None, "engine",
                                    f"ENGINE_ERROR (fail-closed): {self.error}"))
        status = aggregate(findings, cfg.review_on_unverifiable)
        evidence = {f.turn_idx: redact(self.call.turns[f.turn_idx].text)[:240]
                    for f in findings if f.turn_idx is not None and 0 <= f.turn_idx < len(self.call.turns)}
        return Verdict(
            call_id=self.call.call_id,
            status=status,
            findings=tuple(findings),
            input_hash=self.call.content_hash,
            borrower_id=self.call.borrower_id,
            start_ts=self.call.start_ts.isoformat() if self.call.start_ts else None,
            policy_version=f"{cfg.version}+{cfg.digest}",
            model_version=self.auditor.annotator.version,
            evidence=evidence,
        )


class Auditor:
    def __init__(self, config: Config, annotator: Annotator, judge: Judge | None = None):
        self.config = config
        self.annotator = annotator
        self.judge = judge or OfflineJudge()

    def resolve_uncertain(self, call: Call, findings: list[Finding]) -> list[Finding]:
        out = []
        for f in findings:
            if f.status != Status.UNCERTAIN or f.turn_idx is None:
                out.append(f)
                continue
            ctx = tuple(f"{t.speaker}: {redact(t.text)}" for t in call.turns[max(0, f.turn_idx - 4): f.turn_idx])
            item = ReviewItem(call.call_id, f.policy_id, f.label or "", redact(call.turns[f.turn_idx].text), ctx, f.score)
            decision = self.judge.review(item)
            if decision == JudgeDecision.CONFIRM:
                out.append(Finding(f.policy_id, Status.VIOLATION, f.severity, f.turn_idx, "L2-judge",
                                   f.message.removeprefix("possible: "), f.score, f.label))
            elif decision == JudgeDecision.DISMISS:
                continue
            else:
                out.append(f)
        return out

    def audit_calls(self, calls: Sequence[Call], ledger: Ledger) -> list[Verdict]:
        """Batch path. `calls` must already be in (start_ts, call_id) order per borrower."""
        try:
            annotations = self.annotator.annotate_calls(calls)
        except Exception:  # noqa: BLE001 - degrade to per-call annotation so one bad call can't sink a batch
            annotations = [None] * len(calls)  # type: ignore[list-item]
        verdicts = []
        for call, anns in zip(calls, annotations):
            verdicts.append(self.audit_one(call, ledger, anns))
        return verdicts

    def audit_one(self, call: Call, ledger: Ledger, anns: list[Annotation] | None = None) -> Verdict:
        session = CallSession(self, call, ledger)
        try:
            if anns is None:
                anns = self.annotator.annotate_calls([call])[0]
            for turn, ann in zip(call.turns, anns):
                session.feed(turn, ann)
        except Exception as exc:  # noqa: BLE001 - fail closed
            session.error = f"{type(exc).__name__}: {exc}"
        return session.close()
