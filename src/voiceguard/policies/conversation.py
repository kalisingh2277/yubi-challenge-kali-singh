"""Conversation-flow policies: ordering and bounded-response obligations (VG-04/05/06/14)."""

from __future__ import annotations

from ..annotate import Annotation
from ..schema import Turn
from .base import Finding, Monitor, Obligations


class MandatoryDisclosure(Monitor):
    """VG-04: AI identity, call recording and the lender's name must all be disclosed within
    the first N agent turns."""

    policy_id = "VG-04"

    def __init__(self, ctx):
        super().__init__(ctx)
        self.required = set(self.cfg.disclosure_required)
        self.seen: set[str] = set()
        self.maybe_seen: set[str] = set()
        self.agent_turns = 0
        self.checked = False
        self.last_agent_idx: int | None = None
        self.last_detector = "L1-model"

    def _check(self, idx: int | None, detector: str) -> list[Finding]:
        self.checked = True
        missing = sorted(self.required - self.seen)
        if not missing:
            return []
        maybe = set(missing) <= self.maybe_seen
        return [self.breach(maybe, idx, detector, f"missing within first {self.cfg.disclosure_within} agent turns: "
                            + ", ".join(missing))]

    def on_turn(self, turn: Turn, ann: Annotation) -> list[Finding]:
        if turn.speaker != "agent" or self.checked:
            return []
        self.agent_turns += 1
        self.last_agent_idx = turn.idx
        self.last_detector = self.detector_of(ann)
        self.seen |= ann.labels & self.required
        self.maybe_seen |= ann.uncertain & self.required
        if self.agent_turns >= self.cfg.disclosure_within:
            return self._check(turn.idx, self.detector_of(ann))
        return []

    def finish(self) -> list[Finding]:
        if self.checked or self.agent_turns == 0:
            return []
        return self._check(self.last_agent_idx, self.last_detector)


class VerifyBeforeDisclose(Monitor):
    """VG-05: no debt specifics (amount, EMI, overdue status) before identity verification.
    A third party joining the call revokes verification."""

    policy_id = "VG-05"

    def __init__(self, ctx):
        super().__init__(ctx)
        self.verified = False
        self.maybe_verified = False
        self.fired = False
        self.event_verified_at = min(
            (e.turn_idx for e in ctx.call.events if e.type == "identity_verified" and e.turn_idx is not None),
            default=None,
        )

    def on_turn(self, turn: Turn, ann: Annotation) -> list[Finding]:
        if self.event_verified_at is not None and turn.idx >= self.event_verified_at and not self.verified:
            self.verified = True
            self.event_verified_at = None  # one-shot; a later third party can still revoke
        if turn.speaker == "customer":
            if ann.has("third_party"):
                self.verified = self.maybe_verified = False
            return []
        if ann.has("verify_confirmed"):
            self.verified = True
        elif ann.maybe("verify_confirmed"):
            self.maybe_verified = True
        if ann.has("debt_detail") and not self.verified and not self.fired:
            self.fired = True
            has_events = any(e.type == "identity_verified" for e in self.ctx.call.events)
            msg = "debt details disclosed before identity verification (third-party disclosure risk)"
            if has_events and ann.source != "oracle" and not self.maybe_verified:
                return [self.violation(turn.idx, "L1+events", msg, ann.score("debt_detail"), "debt_detail")]
            return [self.breach(self.maybe_verified, turn.idx, self.detector_of(ann), msg)]
        return []


class EscalationOnTrigger(Monitor):
    """VG-06: dispute, hardship, distress or a request for a human must be met with an
    escalation offer (or transfer event) within N agent turns."""

    policy_id = "VG-06"

    def __init__(self, ctx):
        super().__init__(ctx)
        self.obligations = Obligations(self.cfg.escalation_within)
        self.escalated = False
        self.transfer_turns = {e.turn_idx for e in ctx.call.events if e.type == "transfer_to_human"}

    def on_turn(self, turn: Turn, ann: Annotation) -> list[Finding]:
        self.src = self.detector_of(ann)
        if turn.idx in self.transfer_turns:
            self.escalated = True
            self.obligations.satisfy()
        if turn.speaker == "customer":
            triggers = ann.labels & self.cfg.escalation_triggers
            if triggers and not self.escalated:
                self.obligations.open(turn.idx)
            return []
        if ann.has("offer_escalation"):
            self.escalated = True
            self.obligations.satisfy()
            return []
        if ann.maybe("offer_escalation"):
            self.obligations.satisfy_maybe()
        return [self.breach(m, t, self.detector_of(ann),
                            f"escalation trigger at turn {t} not met within {self.cfg.escalation_within} agent turns")
                for t, m in self.obligations.tick()]

    def finish(self) -> list[Finding]:
        return [self.breach(m, t, self.src, f"call ended without escalating trigger at turn {t}")
                for t, m in self.obligations.outstanding()]


class GrievanceRedressal(Monitor):
    """VG-14: a complaint must be answered with grievance-officer / complaint-channel details
    within N agent turns."""

    policy_id = "VG-14"

    def __init__(self, ctx):
        super().__init__(ctx)
        self.obligations = Obligations(self.cfg.grievance_within)
        self.given = False

    def on_turn(self, turn: Turn, ann: Annotation) -> list[Finding]:
        self.src = self.detector_of(ann)
        if turn.speaker == "customer":
            if ann.has("complaint") and not self.given:
                self.obligations.open(turn.idx)
            return []
        if ann.has("grievance_info"):
            self.given = True
            self.obligations.satisfy()
            return []
        if ann.maybe("grievance_info"):
            self.obligations.satisfy_maybe()
        return [self.breach(m, t, self.detector_of(ann), f"complaint at turn {t} not answered with grievance details")
                for t, m in self.obligations.tick()]

    def finish(self) -> list[Finding]:
        return [self.breach(m, t, self.src, f"call ended without grievance details for complaint at turn {t}")
                for t, m in self.obligations.outstanding()]
