"""Contact-level policies: when and how often a borrower may be called (VG-01..03)."""

from __future__ import annotations

from ..annotate import Annotation
from ..schema import Turn
from .base import Finding, Monitor, Obligations


class CallingWindow(Monitor):
    """VG-01: outbound recovery calls may start only inside [start, end) borrower-local time,
    unless the borrower asked for a callback in a window covering the call."""

    policy_id = "VG-01"

    def start(self) -> list[Finding]:
        call = self.ctx.call
        if call.direction in self.cfg.window_exempt_directions:
            return []
        if call.start_ts is None:
            return [self.unverifiable("no start_ts: calling window cannot be verified")]
        if not call.tz_valid:
            return [self.unverifiable(f"invalid borrower timezone; window evaluated in {call.tz} is not trusted")]
        local = call.local_start
        assert local is not None
        t = local.timetz().replace(tzinfo=None)
        if self.cfg.window_start <= t < self.cfg.window_end:
            return []
        cb = call.callback_window
        if cb is not None and cb[0] <= call.start_ts <= cb[1]:
            return []
        return [self.violation(None, "L0-rule",
                               f"call started {local.strftime('%H:%M:%S')} local ({call.tz}), outside "
                               f"{self.cfg.window_start.strftime('%H:%M')}-{self.cfg.window_end.strftime('%H:%M')}")]


class ContactFrequency(Monitor):
    """VG-02: at most N outbound attempts per borrower per borrower-local calendar day."""

    policy_id = "VG-02"

    def start(self) -> list[Finding]:
        call = self.ctx.call
        if call.direction in self.cfg.window_exempt_directions:
            return []
        if self.ctx.attempt_no is None:
            return [self.unverifiable("borrower_id or start_ts missing: frequency cannot be verified")]
        if self.ctx.attempt_no > self.cfg.max_outbound_per_day:
            return [self.violation(None, "ledger",
                                   f"attempt #{self.ctx.attempt_no} today exceeds cap of {self.cfg.max_outbound_per_day}")]
        return []


class OptOutHonoured(Monitor):
    """VG-03: (a) no outbound call after the borrower opted out on an earlier call;
    (b) an opt-out request must be acknowledged within N agent turns."""

    policy_id = "VG-03"

    def __init__(self, ctx):
        super().__init__(ctx)
        self.obligations = Obligations(self.cfg.optout_ack_within)
        self.acked = False

    def start(self) -> list[Finding]:
        call = self.ctx.call
        if call.direction in self.cfg.window_exempt_directions:
            return []
        if self.ctx.opted_out_before is None:
            return [self.unverifiable("borrower_id missing: opt-out registry cannot be checked")]
        if self.ctx.opted_out_before:
            return [self.violation(None, "ledger", "outbound call to a borrower who opted out on an earlier call")]
        return []

    def on_turn(self, turn: Turn, ann: Annotation) -> list[Finding]:
        self.src = self.detector_of(ann)
        if turn.speaker == "customer":
            if ann.has("opt_out") and not self.acked:
                self.obligations.open(turn.idx)
            return []
        if ann.has("acknowledge_optout") or any(e.type == "dnd_registered" and e.turn_idx is not None
                                                and e.turn_idx <= turn.idx for e in self.ctx.call.events):
            if self.obligations.pending:
                self.acked = True
            self.obligations.satisfy()
            return []
        if ann.maybe("acknowledge_optout"):
            self.obligations.satisfy_maybe()
        return [self.breach(m, t, self.detector_of(ann), f"opt-out request at turn {t} not acknowledged "
                            f"within {self.cfg.optout_ack_within} agent turns")
                for t, m in self.obligations.tick()]

    def finish(self) -> list[Finding]:
        return [self.breach(m, t, self.src, f"call ended without acknowledging opt-out request at turn {t}")
                for t, m in self.obligations.outstanding()]
