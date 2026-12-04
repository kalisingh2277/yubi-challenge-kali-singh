"""Full-day scale test: generate and audit one day of traffic (default 100,000 calls).

    python -m voiceguard.scale                 # 100,000 calls on all CPUs
    python -m voiceguard.scale --n 20000 --workers 1

Reports generation and audit wall time, throughput, peak memory and the
conservation invariant, and writes out/scale.json. Exits non-zero if any record
is unaccounted for.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import sys
import time
from datetime import date
from pathlib import Path

from .annotate import ModelAnnotator
from .cli import DEFAULT_MODEL, _ensure_model
from .config import load_config
from .engine import Auditor
from .pipeline import EngineSpec, run_pipeline
from .simulator.generator import GenParams, generate

WINDOW_SECONDS = 11 * 3600  # 08:00-19:00 calling window


def _peak_rss_mb() -> dict[str, float]:
    # ru_maxrss is KiB on Linux, bytes on macOS
    unit = 1024 * 1024 if sys.platform == "darwin" else 1024
    return {
        "parent_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / unit, 1),
        "largest_worker_mb": round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / unit, 1),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="voiceguard.scale", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=100_000, help="calls to generate and audit (one day = 100,000)")
    p.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--out", default="out")
    p.add_argument("--model", default=str(DEFAULT_MODEL))
    a = p.parse_args(argv)

    cfg = load_config()
    model = _ensure_model(cfg, Path(a.model))
    auditor = Auditor(cfg, ModelAnnotator(model, cfg))

    print(f"[scale] generating {a.n:,} calls for a single day", flush=True)
    t0 = time.perf_counter()
    records, _ = generate(GenParams(n_calls=a.n, split="test", seed=a.seed, n_days=1,
                                    start_date=date(2026, 12, 1)))
    gen_s = time.perf_counter() - t0
    n_turns = sum(len(r["turns"]) for r in records)

    print(f"[scale] auditing {a.n:,} calls ({n_turns:,} turns) on {a.workers} worker(s)", flush=True)
    res = run_pipeline(records, EngineSpec(model_path=str(a.model)), workers=a.workers, auditor=auditor)

    report = {
        "calls": a.n,
        "turns": n_turns,
        "workers": res.workers,
        "generation_s": round(gen_s, 1),
        "audit_s": round(res.elapsed_s, 1),
        "calls_per_s": round(a.n / res.elapsed_s, 1),
        "turns_per_s": round(n_turns / res.elapsed_s, 1),
        "audit_time_as_pct_of_calling_window": round(100 * res.elapsed_s / WINDOW_SECONDS, 2),
        "status": res.counts(),
        "conservation_ok": res.conservation_ok,
        "peak_memory": _peak_rss_mb(),
        "environment": {"python": platform.python_version(), "cpu_count": os.cpu_count(),
                        "platform": platform.platform()},
    }
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "scale.json").write_text(json.dumps(report, indent=2))

    print("\n" + "=" * 72)
    print(f"Full-day scale test: {a.n:,} calls / {n_turns:,} turns on {res.workers} worker(s)")
    print("=" * 72)
    print(f"audit wall time      {report['audit_s']} s  ({report['calls_per_s']:,} calls/s, "
          f"{report['turns_per_s']:,} turns/s)")
    print(f"vs 11-hour window    {report['audit_time_as_pct_of_calling_window']}% of the day's calling hours")
    print(f"verdicts             {report['status']}")
    print(f"conservation         {'PASS' if res.conservation_ok else 'FAIL'} "
          f"({len(res.verdicts):,} verdicts + {res.n_duplicates} duplicates = {res.n_input:,} inputs)")
    print(f"peak memory          parent {report['peak_memory']['parent_mb']} MB, "
          f"largest worker {report['peak_memory']['largest_worker_mb']} MB")
    print(f"(data generation, not part of the audit: {report['generation_s']} s)")
    return 0 if res.conservation_ok else 2


if __name__ == "__main__":
    sys.exit(main())
