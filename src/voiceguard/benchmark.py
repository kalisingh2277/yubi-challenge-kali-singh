"""Throughput, latency and capacity benchmarks.

Workload model for the 100k calls/day target: RBI hours allow outbound recovery
calls only in an 11-hour window, so the mean arrival rate is 100,000 / 39,600 s
= 2.53 calls/s; we size for a 3x intra-day peak (7.6 calls/s).
"""

from __future__ import annotations

import os
import platform
import statistics
import time
from typing import Any, Sequence

import numpy as np

from .engine import Auditor
from .ledger import Ledger
from .pipeline import EngineSpec, run_pipeline
from .schema import parse_call
from .streaming import stream_call

DAILY_CALLS = 100_000
WINDOW_SECONDS = 11 * 3600
PEAK_FACTOR = 3.0


def environment() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "processor": platform.processor() or platform.machine(),
    }


def throughput(records: Sequence[dict], spec: EngineSpec, auditor: Auditor, workers_list: Sequence[int]) -> list[dict]:
    n_turns = sum(len(r["turns"]) for r in records)
    out = []
    for w in workers_list:
        res = run_pipeline(records, spec, workers=w, auditor=auditor)
        out.append({
            "workers": res.workers,
            "calls": len(records),
            "seconds": round(res.elapsed_s, 3),
            "calls_per_s": round(len(records) / res.elapsed_s, 1),
            "turns_per_s": round(n_turns / res.elapsed_s, 1),
        })
    return out


def streaming_latency(records: Sequence[dict], auditor: Auditor, n_calls: int = 300) -> dict[str, Any]:
    lat: list[float] = []
    interventions = 0
    first_intervention_turn = []
    ledger = Ledger(exempt_directions=auditor.config.window_exempt_directions)
    for r in records[:n_calls]:
        call = parse_call(r, auditor.config.default_timezone)
        _, events, l = stream_call(auditor, call, ledger)
        lat.extend(l)
        iv = [e for e in events if e.action == "INTERVENE"]
        if iv:
            interventions += 1
            first_intervention_turn.append(iv[0].turn_idx / max(1, len(call.turns) - 1))
    a = np.array(lat)
    return {
        "turns_measured": int(a.size),
        "p50_ms": round(float(np.percentile(a, 50)), 3),
        "p95_ms": round(float(np.percentile(a, 95)), 3),
        "p99_ms": round(float(np.percentile(a, 99)), 3),
        "max_ms": round(float(a.max()), 3),
        "calls_with_intervention": interventions,
        "median_intervention_position": round(statistics.median(first_intervention_turn), 3) if first_intervention_turn else None,
    }


def capacity(best_calls_per_s: float) -> dict[str, Any]:
    mean = DAILY_CALLS / WINDOW_SECONDS
    peak = mean * PEAK_FACTOR
    return {
        "daily_calls": DAILY_CALLS,
        "mean_arrival_calls_per_s": round(mean, 2),
        "peak_arrival_calls_per_s": round(peak, 2),
        "measured_calls_per_s": best_calls_per_s,
        "headroom_x_at_peak": round(best_calls_per_s / peak, 1),
        "audit_100k_day_seconds": round(DAILY_CALLS / best_calls_per_s, 1),
    }


def judge_load(verdicts: Sequence, daily_calls: int = DAILY_CALLS) -> dict[str, Any]:
    n = max(1, len(verdicts))
    items = sum(1 for v in verdicts for f in v.findings if f.status.value == "UNCERTAIN" and f.turn_idx is not None)
    calls = sum(1 for v in verdicts if any(f.status.value == "UNCERTAIN" for f in v.findings))
    return {
        "review_items_per_call": round(items / n, 4),
        "calls_needing_l2_frac": round(calls / n, 4),
        "projected_l2_calls_per_day": int(round(items / n * daily_calls)),
    }


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.s = time.perf_counter() - self.t0
