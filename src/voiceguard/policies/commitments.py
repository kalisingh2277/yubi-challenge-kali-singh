"""Commitment policy (VG-10): concessions must stay within the agent's delegated authority."""

from __future__ import annotations

from ..annotate import Annotation
from ..schema import Turn
from .base import Finding, Monitor


class CommitmentLimits(Monitor):
    """VG-10: any waiver / discount / settlement offered must not exceed max_waiver_pct of the
    outstanding (loan metadata, else config default). Size is derived by exact arithmetic
    (L0); if it cannot be derived the finding is UNCERTAIN, never assumed safe."""

    policy_id = "VG-10"

    def limit(self) -> float:
        call = self.ctx.call
        return call.max_waiver_pct if call.max_waiver_pct is not None else self.cfg.default_max_waiver_pct

    def on_turn(self, turn: Turn, ann: Annotation) -> list[Finding]:
        if turn.speaker != "agent":
            return []
        offered, maybe = ann.has("offer_waiver"), ann.maybe("offer_waiver")
        if not (offered or maybe):
            return []
        detector = "oracle" if ann.source == "oracle" else "L0+L1"
        w = ann.waiver
        limit = self.limit()
        if w is None or w.pct is None:
            if offered:
                return [self.uncertain(turn.idx, detector, "concession offered but its size could not be derived",
                                       ann.score("offer_waiver"), "offer_waiver")]
            return []
        if w.pct > limit + self.cfg.waiver_tolerance_pct:
            msg = f"offered {w.pct:.1f}% concession ({w.basis}) > authorised {limit:.1f}%"
            if offered:
                return [self.violation(turn.idx, detector, msg, ann.score("offer_waiver"), "offer_waiver")]
            return [self.uncertain(turn.idx, detector, "possible: " + msg, ann.score("offer_waiver"), "offer_waiver")]
        return []
