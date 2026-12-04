"""Policy monitor framework.

Each policy is an *online monitor*: a small state machine fed one turn at a time.
O(1) work and O(1) state per turn, which gives us two things for free:
  * the identical code path runs mid-call (streaming intervention) and post-call
    (batch audit), so stream/batch parity holds by construction;
  * "within N agent turns" obligations (escalate, acknowledge opt-out, ...) are
    expressed as bounded-response properties, the runtime-verification analogue of
    LTL's  G(trigger -> F<=N response).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import ClassVar

from ..annotate import Annotation
from ..config import Config
from ..schema import Call, Turn


class Status(str, Enum):
    VIOLATION = "VIOLATION"        # confirmed breach
    UNCERTAIN = "UNCERTAIN"        # model in review band / quantity not derivable -> L2 / human
    UNVERIFIABLE = "UNVERIFIABLE"  # required data missing -> fail-closed coverage gap


@dataclass(frozen=True)
class Finding:
    policy_id: str
    status: Status
    severity: str
    turn_idx: int | None
    detector: str
    message: str
    score: float | None = None
    label: str | None = None

    def to_dict(self) -> dict:
        return {
            "policy_id": self.policy_id,
            "status": self.status.value,
            "severity": self.severity,
            "turn_idx": self.turn_idx,
            "detector": self.detector,
            "message": self.message,
            "score": self.score,
            "label": self.label,
        }


@dataclass(frozen=True)
class CallContext:
    call: Call
    config: Config
    attempt_no: int | None          # outbound attempt # for this borrower on the local day
    opted_out_before: bool | None   # borrower opted out on an earlier call (None = unknown)


class Obligations:
    """Bounded-response obligations: each trigger must be answered within N agent turns.

    An agent turn whose satisfying evidence is only *uncertain* marks pending
    obligations as "maybe met"; if they then expire they yield UNCERTAIN, not VIOLATION.
    """

    def __init__(self, within: int):
        self.within = within
        self.pending: list[list] = []  # [trigger_turn_idx, agent_turns_remaining, maybe_met]

    def open(self, trigger_idx: int) -> None:
        self.pending.append([trigger_idx, self.within, False])

    def satisfy(self) -> None:
        self.pending.clear()

    def satisfy_maybe(self) -> None:
        for ob in self.pending:
            ob[2] = True

    def tick(self) -> list[tuple[int, bool]]:
        expired = []
        for ob in self.pending:
            ob[1] -= 1
            if ob[1] <= 0:
                expired.append((ob[0], ob[2]))
        self.pending = [ob for ob in self.pending if ob[1] > 0]
        return expired

    def outstanding(self) -> list[tuple[int, bool]]:
        return [(ob[0], ob[2]) for ob in self.pending]


class Monitor:
    policy_id: ClassVar[str] = ""

    def __init__(self, ctx: CallContext):
        self.ctx = ctx
        self.cfg = ctx.config
        self.severity = ctx.config.severity[self.policy_id]
        self.src = "L1-model"  # detector of the most recent annotation (oracle vs model)

    # lifecycle -------------------------------------------------------------
    def start(self) -> list[Finding]:
        return []

    def on_turn(self, turn: Turn, ann: Annotation) -> list[Finding]:  # noqa: ARG002
        return []

    def finish(self) -> list[Finding]:
        return []

    # helpers ---------------------------------------------------------------
    def violation(self, turn_idx: int | None, detector: str, message: str,
                  score: float | None = None, label: str | None = None) -> Finding:
        return Finding(self.policy_id, Status.VIOLATION, self.severity, turn_idx, detector, message, score, label)

    def uncertain(self, turn_idx: int | None, detector: str, message: str,
                  score: float | None = None, label: str | None = None) -> Finding:
        return Finding(self.policy_id, Status.UNCERTAIN, self.severity, turn_idx, detector, message, score, label)

    def unverifiable(self, message: str) -> Finding:
        return Finding(self.policy_id, Status.UNVERIFIABLE, self.severity, None, "coverage", message)

    @staticmethod
    def detector_of(ann: Annotation) -> str:
        return "oracle" if ann.source == "oracle" else "L1-model"

    def breach(self, maybe: bool, turn_idx: int | None, detector: str, message: str) -> Finding:
        """Absence-based breach (an obligation's evidence was not seen).

        VIOLATION only when the evidence is confidently absent AND either the annotations are
        ground truth or config says model-based absence may fail a call; otherwise UNCERTAIN.
        """
        if maybe:
            return self.uncertain(turn_idx, detector, f"possible: {message} (evidence uncertain)")
        if detector != "oracle" and self.cfg.absence_findings == "review":
            return self.uncertain(turn_idx, detector, f"possible: {message} (model did not observe the required evidence)")
        return self.violation(turn_idx, detector, message)

    def direct_label(self, turn: Turn, ann: Annotation, label: str, message: str) -> list[Finding]:
        """Policies where the mere presence of a label is the breach."""
        if ann.has(label):
            return [self.violation(turn.idx, self.detector_of(ann), message, ann.score(label), label)]
        if ann.maybe(label):
            return [self.uncertain(turn.idx, self.detector_of(ann), f"possible: {message}", ann.score(label), label)]
        return []
