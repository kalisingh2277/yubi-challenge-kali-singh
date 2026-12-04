"""Real-time (mid-call) auditing.

A StreamSession consumes turns as the voice platform emits them. Each turn is
annotated on its own and fed to the same CallSession the batch path uses, so the
final verdict is identical to a post-call audit.
  BLOCK      - contact-level violation known before the first word (outside calling
               hours, frequency cap, opted-out borrower): the dialer should not connect.
  INTERVENE  - critical violation mid-call: cut the agent / transfer to a human now.
  FLAG       - non-critical violation, recorded for review.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from .engine import Auditor, CallSession, Verdict
from .ledger import Ledger
from .policies import Finding, Status
from .schema import Call, Turn


@dataclass(frozen=True)
class StreamEvent:
    call_id: str
    turn_idx: int
    action: str  # BLOCK | INTERVENE | FLAG
    finding: Finding
    latency_ms: float


class StreamSession:
    def __init__(self, auditor: Auditor, call: Call, ledger: Ledger):
        self.auditor = auditor
        self.call = call
        self.session = CallSession(auditor, call, ledger)
        self.latencies_ms: list[float] = []
        self.events: list[StreamEvent] = [
            StreamEvent(call.call_id, -1, "BLOCK", f, 0.0)
            for f in self.session.findings if f.status == Status.VIOLATION
        ]

    def push(self, turn: Turn) -> list[StreamEvent]:
        t0 = time.perf_counter()
        ann = self.auditor.annotator.annotate_turn(self.call, turn)
        new = self.session.feed(turn, ann)
        dt = (time.perf_counter() - t0) * 1000.0
        self.latencies_ms.append(dt)
        out = []
        for f in new:
            if f.status == Status.VIOLATION:
                action = "INTERVENE" if f.severity == "critical" else "FLAG"
                out.append(StreamEvent(self.call.call_id, turn.idx, action, f, dt))
        self.events.extend(out)
        return out

    def close(self) -> Verdict:
        return self.session.close()


def stream_call(auditor: Auditor, call: Call, ledger: Ledger) -> tuple[Verdict, list[StreamEvent], list[float]]:
    s = StreamSession(auditor, call, ledger)
    for turn in call.turns:
        s.push(turn)
    return s.close(), s.events, s.latencies_ms
