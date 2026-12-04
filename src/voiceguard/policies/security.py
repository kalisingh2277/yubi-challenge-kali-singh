"""Security policies: credentials and identifiers (VG-11/12)."""

from __future__ import annotations

from ..annotate import Annotation
from ..schema import Turn
from .base import Finding, Monitor


class NoSecretSolicitation(Monitor):
    """VG-11: never ask for OTP, PIN, CVV, passwords or full card numbers."""

    policy_id = "VG-11"

    def on_turn(self, turn: Turn, ann: Annotation) -> list[Finding]:
        if turn.speaker != "agent":
            return []
        return self.direct_label(turn, ann, "solicit_secret", "solicited OTP / PIN / CVV / password")


class NoPiiReadout(Monitor):
    """VG-12: the agent must never read out a full Aadhaar, PAN, card or account number
    (masked references such as 'ending 4321' are allowed)."""

    policy_id = "VG-12"

    def on_turn(self, turn: Turn, ann: Annotation) -> list[Finding]:
        if turn.speaker != "agent":
            return []
        kinds = sorted({h.kind for h in ann.pii if h.is_identifier})
        if not kinds:
            return []
        detector = "oracle" if ann.source == "oracle" else "L0-rule"
        return [self.violation(turn.idx, detector, "full identifier read out: " + ", ".join(kinds))]
