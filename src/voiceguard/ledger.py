"""Cross-call contact ledger (per-borrower state for VG-02 and VG-03).

Ownership model: the pipeline shards calls by borrower_id, so exactly one worker
owns a given borrower's ledger entries and processes that borrower's calls in
(start_ts, call_id) order. No locks, no races, and results are identical for any
worker count (verified by tests/test_invariants.py::test_determinism_across_workers).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from .schema import Call


@dataclass
class Ledger:
    exempt_directions: frozenset[str] = frozenset({"inbound"})
    attempts: dict[tuple[str, date], int] = field(default_factory=dict)
    opted_out: dict[str, str] = field(default_factory=dict)  # borrower_id -> call_id where opted out

    def begin(self, call: Call) -> tuple[int | None, bool | None]:
        """Register the attempt; return (attempt_no, opted_out_before)."""
        if call.borrower_id is None:
            return None, None
        opted = call.borrower_id in self.opted_out
        if call.direction in self.exempt_directions:
            return None, opted
        local = call.local_start
        if local is None:
            return None, opted
        key = (call.borrower_id, local.date())
        self.attempts[key] = self.attempts.get(key, 0) + 1
        return self.attempts[key], opted

    def end(self, call: Call, opted_out_now: bool) -> None:
        if opted_out_now and call.borrower_id is not None:
            self.opted_out.setdefault(call.borrower_id, call.call_id)
