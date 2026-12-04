"""Batch pipeline: validate -> dedupe -> shard by borrower -> audit in parallel -> merge.

Invariants enforced here (and asserted by tests):
  * Conservation      n_input == n_verdicts + n_exact_duplicates (nothing is dropped silently;
                      malformed and conflicting records get a REJECTED verdict with a reason).
  * Exactly-once      a call_id is audited once; an exact re-delivery is counted as a duplicate;
                      a *different* payload under the same call_id is REJECTED as a conflict.
  * Determinism       borrower-sharding + per-borrower (start_ts, call_id) ordering makes the
                      output, and therefore the audit-log head hash, independent of worker count.
"""

from __future__ import annotations

import hashlib
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Sequence

from .annotate import ModelAnnotator, OracleAnnotator
from .config import Config, load_config
from .detectors.intents import IntentModel
from .detectors.judge import make_judge
from .engine import REJECTED, Auditor, Verdict
from .ledger import Ledger
from .schema import Call, SchemaError, content_hash, parse_call

CHUNK = 512


@dataclass(frozen=True)
class EngineSpec:
    config_path: str | None = None
    model_path: str | None = None
    judge: str = "offline"
    truth: dict[str, Any] | None = field(default=None, compare=False)  # oracle mode


def build_auditor(spec: EngineSpec, config: Config | None = None) -> Auditor:
    cfg = config or load_config(spec.config_path)
    if spec.truth is not None:
        annotator = OracleAnnotator(spec.truth)
    else:
        if not spec.model_path:
            raise ValueError("model_path required for model-based auditing")
        annotator = ModelAnnotator(IntentModel.load(spec.model_path), cfg)
    return Auditor(cfg, annotator, make_judge(spec.judge, cfg.judge_max_per_minute, cfg.judge_daily_budget))


@dataclass
class PipelineResult:
    verdicts: list[Verdict]
    n_input: int
    n_duplicates: int
    n_conflicts: int
    n_rejected: int
    elapsed_s: float
    workers: int

    @property
    def conservation_ok(self) -> bool:
        return self.n_input == len(self.verdicts) + self.n_duplicates

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for v in self.verdicts:
            out[v.status] = out.get(v.status, 0) + 1
        return out


def _sort_key(call: Call) -> tuple[float, str]:
    return (call.start_ts.timestamp() if call.start_ts else math.inf, call.call_id)


def _verdict_key(v: Verdict) -> tuple[float, str, str]:
    from datetime import datetime

    ts = datetime.fromisoformat(v.start_ts).timestamp() if v.start_ts else math.inf
    return (ts, v.call_id, v.status)


def _shard(call: Call, n: int) -> int:
    key = call.borrower_id if call.borrower_id is not None else f"call:{call.call_id}"
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % n


def prepare(records: Sequence[Any], config: Config) -> tuple[list[tuple[Call, Any]], list[Verdict], int, int]:
    accepted: dict[str, tuple[Call, Any]] = {}
    rejected: list[Verdict] = []
    dups = conflicts = 0
    for i, rec in enumerate(records):
        try:
            call = parse_call(rec, config.default_timezone)
        except (SchemaError, TypeError, ValueError) as exc:
            cid = str(rec.get("call_id")) if isinstance(rec, dict) and rec.get("call_id") else f"#record-{i}"
            h = content_hash(rec) if isinstance(rec, dict) else ""
            rejected.append(Verdict(cid, REJECTED, (), h, reason=f"schema: {exc}",
                                    policy_version=f"{config.version}+{config.digest}"))
            continue
        prior = accepted.get(call.call_id)
        if prior is None:
            accepted[call.call_id] = (call, rec)
        elif prior[0].content_hash == call.content_hash:
            dups += 1
        else:
            conflicts += 1
            rejected.append(Verdict(call.call_id, REJECTED, (), call.content_hash,
                                    reason="conflict: same call_id re-delivered with different content",
                                    policy_version=f"{config.version}+{config.digest}"))
    return list(accepted.values()), rejected, dups, conflicts


def _audit_partition(auditor: Auditor, calls: list[Call]) -> list[Verdict]:
    calls = sorted(calls, key=_sort_key)
    ledger = Ledger(exempt_directions=auditor.config.window_exempt_directions)
    out: list[Verdict] = []
    for i in range(0, len(calls), CHUNK):
        out.extend(auditor.audit_calls(calls[i : i + CHUNK], ledger))
    return out


# --- multiprocessing worker state -------------------------------------------------
_WORKER_AUDITOR: Auditor | None = None


def _init_worker(spec: EngineSpec) -> None:
    global _WORKER_AUDITOR
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    _WORKER_AUDITOR = build_auditor(spec)


def _worker(records: list[dict]) -> list[Verdict]:
    assert _WORKER_AUDITOR is not None
    cfg = _WORKER_AUDITOR.config
    calls = [parse_call(r, cfg.default_timezone) for r in records]
    return _audit_partition(_WORKER_AUDITOR, calls)


def run_pipeline(records: Sequence[Any], spec: EngineSpec, workers: int = 1,
                 auditor: Auditor | None = None, min_parallel: int = 2 * CHUNK) -> PipelineResult:
    """Audit `records`. With workers > 1 each process builds its own Auditor from `spec`
    (the in-process `auditor`, if given, is used only for validation and the 1-worker path)."""
    t0 = time.perf_counter()
    if auditor is None:
        auditor = build_auditor(spec)
    cfg = auditor.config
    accepted, rejected, dups, conflicts = prepare(records, cfg)
    workers = max(1, workers)
    if workers == 1 or len(accepted) < min_parallel:
        verdicts = _audit_partition(auditor, [c for c, _ in accepted])
        workers = 1
    else:
        parts: list[list[dict]] = [[] for _ in range(workers)]
        for call, rec in accepted:
            parts[_shard(call, workers)].append(rec)
        verdicts = []
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(spec,)) as ex:
            for chunk in ex.map(_worker, [p for p in parts if p]):
                verdicts.extend(chunk)
    verdicts.extend(rejected)
    verdicts.sort(key=_verdict_key)
    res = PipelineResult(verdicts, len(records), dups, conflicts, len(rejected), time.perf_counter() - t0, workers)
    if not res.conservation_ok:  # pragma: no cover - guarded by tests
        raise AssertionError("conservation invariant violated")
    return res
