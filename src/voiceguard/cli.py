"""VoiceGuard command line.

  python -m voiceguard run            # end-to-end: train -> generate sealed eval set -> audit -> score -> bench -> dashboard
  python -m voiceguard audit --input calls.jsonl --out out/       # audit your own transcripts
  python -m voiceguard stream --input calls.jsonl --n 3           # watch mid-call interventions
  python -m voiceguard verify-log out/audit_log.jsonl             # tamper check
  python -m voiceguard train | generate | bench
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from . import __version__
from .annotate import ModelAnnotator
from .audit_log import verify_log, write_log
from .benchmark import capacity, environment, judge_load, streaming_latency, throughput
from .config import POLICY_TITLES, load_config
from .detectors.intents import IntentModel
from .detectors.judge import make_judge
from .detectors.pii import redact
from .engine import Auditor
from .evaluation import call_level, injected_consistency, intent_metrics, policy_metrics
from .ledger import Ledger
from .pipeline import EngineSpec, run_pipeline
from .schema import parse_call
from .simulator.generator import GenParams, generate
from .streaming import stream_call
from .training import train_model

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT / "artifacts" / "intent_model.joblib"


def _read_jsonl(path: str | Path) -> list[Any]:
    out = []
    with open(path, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                out.append({"__malformed_line__": i})  # becomes a REJECTED verdict, never dropped
    return out


def _write_jsonl(path: str | Path, rows: list[Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _ensure_model(cfg, model_path: Path, retrain: bool = False) -> IntentModel:
    if model_path.exists() and not retrain:
        return IntentModel.load(model_path)
    print(f"[train] fitting L1 intent model -> {model_path}", flush=True)
    t0 = time.perf_counter()
    model, stats = train_model(cfg)
    model.save(model_path)
    Path(model_path).with_suffix(".json").write_text(json.dumps(stats, indent=2))
    print(f"[train] done in {time.perf_counter() - t0:.1f}s ({stats['train_utterances']})", flush=True)
    return model


def _auditor(cfg, model: IntentModel, judge: str) -> Auditor:
    return Auditor(cfg, ModelAnnotator(model, cfg), make_judge(judge, cfg.judge_max_per_minute, cfg.judge_daily_budget))


# --- commands ------------------------------------------------------------------------
def cmd_train(a) -> int:
    _ensure_model(load_config(a.config), Path(a.model), retrain=True)
    return 0


def cmd_generate(a) -> int:
    recs, truth = generate(GenParams(n_calls=a.n, split=a.split, seed=a.seed))
    out = Path(a.out)
    _write_jsonl(out / "calls.jsonl", recs)
    _write_jsonl(out / "truth.jsonl", [{"call_id": k, **v} for k, v in truth.items()])
    print(f"wrote {len(recs)} calls to {out}")
    return 0


def cmd_audit(a) -> int:
    cfg = load_config(a.config)
    model = _ensure_model(cfg, Path(a.model))
    records = _read_jsonl(a.input)
    spec = EngineSpec(config_path=a.config, model_path=str(a.model), judge=a.judge)
    res = run_pipeline(records, spec, workers=a.workers, auditor=_auditor(cfg, model, a.judge))
    out = Path(a.out)
    _write_jsonl(out / "verdicts.jsonl", [v.to_dict() for v in res.verdicts])
    head = write_log(res.verdicts, out / "audit_log.jsonl")
    print(json.dumps({"input": res.n_input, "verdicts": len(res.verdicts), "duplicates": res.n_duplicates,
                      "conflicts": res.n_conflicts, "rejected": res.n_rejected, "status": res.counts(),
                      "seconds": round(res.elapsed_s, 2), "audit_log_head": head,
                      "conservation_ok": res.conservation_ok}, indent=2))
    return 0 if res.conservation_ok else 2


def cmd_stream(a) -> int:
    cfg = load_config(a.config)
    auditor = _auditor(cfg, _ensure_model(cfg, Path(a.model)), "offline")
    ledger = Ledger(exempt_directions=cfg.window_exempt_directions)
    shown = 0
    for rec in _read_jsonl(a.input):
        call = parse_call(rec, cfg.default_timezone)
        verdict, events, lat = stream_call(auditor, call, ledger)
        if a.only_flagged and verdict.status == "PASS":
            continue
        print(f"\n=== {call.call_id}  ({len(call.turns)} turns, mean {sum(lat) / len(lat):.2f} ms/turn)")
        for e in (e for e in events if e.action == "BLOCK"):
            print(f"  [pre-call] BLOCK {e.finding.policy_id}: {e.finding.message}")
        hits: dict[int, list[str]] = {}
        for e in events:
            hits.setdefault(e.turn_idx, []).append(f"{e.action} {e.finding.policy_id}")
        for t in call.turns:
            mark = f"   <-- {', '.join(hits[t.idx])}" if t.idx in hits else ""
            print(f"  [{t.idx:02d}] {t.speaker:8s} {redact(t.text)[:100]}{mark}")
        print(f"  verdict: {verdict.status} {sorted(verdict.flagged_policies)}")
        shown += 1
        if shown >= a.n:
            break
    return 0


def cmd_verify(a) -> int:
    ok, n, bad = verify_log(a.path)
    print(json.dumps({"ok": ok, "records": n, "first_bad_seq": bad}))
    return 0 if ok else 3


def cmd_bench(a) -> int:
    cfg = load_config(a.config)
    model = _ensure_model(cfg, Path(a.model))
    records = _read_jsonl(a.input) if a.input else generate(GenParams(n_calls=a.n, split="test", seed=4242))[0]
    auditor = _auditor(cfg, model, "offline")
    spec = EngineSpec(config_path=a.config, model_path=str(a.model))
    thr = throughput(records, spec, auditor, [1, max(1, os.cpu_count() or 1)])
    print(json.dumps({"throughput": thr, "streaming_latency": streaming_latency(records, auditor),
                      "capacity": capacity(max(r["calls_per_s"] for r in thr)), "environment": environment()}, indent=2))
    return 0


def cmd_run(a) -> int:
    """End-to-end evaluation in one command (target: < 3 minutes on a laptop)."""
    t_start = time.perf_counter()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(a.config)
    model = _ensure_model(cfg, Path(a.model), retrain=a.retrain)
    workers = max(1, os.cpu_count() or 1)
    spec = EngineSpec(config_path=a.config, model_path=str(a.model))
    auditor = _auditor(cfg, model, "offline")

    # 1) sealed evaluation set (phrasing families never used in training or tuning) + in-distribution reference
    print(f"[data] generating {a.n} sealed-test calls and {a.n // 3} in-distribution calls", flush=True)
    test_recs, test_truth = generate(GenParams(n_calls=a.n, split="test", seed=a.seed, noise_rate=0.35, noise_strength=1.5))
    ind_recs, ind_truth = generate(GenParams(n_calls=a.n // 3, split="train", seed=a.seed + 1, noise_rate=0.35, noise_strength=1.5))
    _write_jsonl(out / "eval_calls.jsonl", test_recs)
    _write_jsonl(out / "eval_truth.jsonl", [{"call_id": k, **v} for k, v in test_truth.items()])

    # 2) gold verdicts = same monitors on true labels
    gold = {v.call_id: v for v in run_pipeline(test_recs, EngineSpec(truth=test_truth)).verdicts}
    gold_ind = {v.call_id: v for v in run_pipeline(ind_recs, EngineSpec(truth=ind_truth)).verdicts}
    consistency = injected_consistency(test_truth, gold)

    # 3) audit (multi-process) + tamper-evident log
    print(f"[audit] {len(test_recs)} calls on {workers} worker(s)", flush=True)
    res = run_pipeline(test_recs, spec, workers=workers, auditor=auditor)
    res_1 = run_pipeline(test_recs, spec, workers=1, auditor=auditor)
    head = write_log(res.verdicts, out / "audit_log.jsonl")
    head_1 = write_log(res_1.verdicts, out / ".audit_log_1worker.jsonl")
    (out / ".audit_log_1worker.jsonl").unlink()
    log_ok, log_n, _ = verify_log(out / "audit_log.jsonl")
    _write_jsonl(out / "verdicts.jsonl", [v.to_dict() for v in res.verdicts])
    res_ind = run_pipeline(ind_recs, spec, workers=1, auditor=auditor)

    # 4) scoring
    print("[score] policy, call-level, intent and calibration metrics", flush=True)
    metrics = {
        "dataset": {"split": "test (sealed phrasing families)", "calls": len(test_recs), "seed": a.seed},
        "policies": policy_metrics(res.verdicts, gold),
        "call_level": call_level(res.verdicts, gold),
        "intents": intent_metrics(test_recs, test_truth, auditor.annotator, cfg.default_timezone),
        "in_distribution_reference": {"policies_micro": policy_metrics(res_ind.verdicts, gold_ind)["micro"],
                                      "call_level": call_level(res_ind.verdicts, gold_ind)},
        "generator_consistency": consistency,
        "judge_load": judge_load(res.verdicts),
    }

    # 5) benchmarks (throughput reuses the timed 1-worker and N-worker audits above)
    print("[bench] throughput, streaming latency, capacity", flush=True)
    n_turns = sum(len(r["turns"]) for r in test_recs)
    thr = [{"workers": r.workers, "calls": len(test_recs), "seconds": round(r.elapsed_s, 3),
            "calls_per_s": round(len(test_recs) / r.elapsed_s, 1), "turns_per_s": round(n_turns / r.elapsed_s, 1)}
           for r in ([res_1, res] if res.workers > 1 else [res_1])]
    bench = {"throughput": thr, "streaming_latency": streaming_latency(test_recs, auditor, n_calls=300),
             "capacity": capacity(max(r["calls_per_s"] for r in thr)), "environment": environment()}

    # 6) invariant gate (process exits non-zero if any fails)
    pp = metrics["policies"]["per_policy"]
    invariants = {
        "conservation (in == verdicts + duplicates)": res.conservation_ok,
        "audit log hash chain verifies": log_ok and log_n == len(res.verdicts),
        "determinism (1 vs N workers -> same log head)": head == head_1,
        "deterministic rules exact (VG-01, VG-02 P=R=1)": all(pp[p]["precision"] == 1.0 and pp[p]["recall"] == 1.0 for p in ("VG-01", "VG-02")),
        "every injected violation present in oracle truth": consistency["n_missing"] == 0,
        "no raw PII in audit log": _no_raw_pii(out / "audit_log.jsonl"),
    }
    run_info = {"dataset": f"test seed={a.seed} n={len(test_recs)}", "policy_version": f"{cfg.version}+{cfg.digest}",
                "model_version": model.version, "log_head": head[:16],
                "environment": f"py{bench['environment']['python']} · {bench['environment']['cpu_count']} CPU",
                "severity": cfg.severity}
    metrics["invariants"] = invariants
    metrics["run"] = {**run_info, "log_head": head, "voiceguard": __version__,
                      "elapsed_s": round(time.perf_counter() - t_start, 1)}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "benchmark.json").write_text(json.dumps(bench, indent=2))

    from .report import build_dashboard

    build_dashboard(out / "dashboard.html", metrics=metrics, bench=bench, run=run_info, verdicts=res.verdicts,
                    records_by_id={r["call_id"]: r for r in test_recs})
    _print_summary(metrics, bench, invariants, out, time.perf_counter() - t_start)
    return 0 if all(invariants.values()) else 4


def _no_raw_pii(path: Path) -> bool:
    from .detectors.pii import find_pii

    with open(path, encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            for text in rec.get("evidence", {}).values():
                if any(h.is_identifier for h in find_pii(text)):
                    return False
    return True


def _print_summary(m: dict, b: dict, inv: dict, out: Path, elapsed: float) -> None:
    cl, pp = m["call_level"], m["policies"]["per_policy"]
    print("\n" + "=" * 92)
    print("VoiceGuard end-to-end run: sealed test phrasings (never seen in training or tuning)")
    print("=" * 92)
    print(f"calls {m['dataset']['calls']}   escape rate {cl['escape_rate']:.2%}   catch rate {cl['violation_catch_rate']:.2%}"
          f"   FAIL precision {cl['fail_precision']:.2%}   false-FAIL {cl['false_alarm_rate']:.2%}   review {cl['review_rate']:.2%}")
    print(f"{'policy':7s} {'title':48s} {'n':>5s} {'P':>6s} {'R':>6s} {'flagR':>6s}")
    for pid, x in pp.items():
        print(f"{pid:7s} {POLICY_TITLES[pid][:48]:48s} {x['support']:5d} {x['precision']:6.3f} {x['recall']:6.3f} {x['flag_recall']:6.3f}")
    best = max(b["throughput"], key=lambda r: r["calls_per_s"])
    lat, cap = b["streaming_latency"], b["capacity"]
    print(f"\nthroughput {best['calls_per_s']:,} calls/s ({best['workers']} workers)   streaming p50/p99 "
          f"{lat['p50_ms']:.2f}/{lat['p99_ms']:.2f} ms/turn   headroom at 100k/day peak: {cap['headroom_x_at_peak']}x")
    ece = m["intents"]["calibration"]["ece"]
    ref = m["in_distribution_reference"]["policies_micro"]["f1"]
    print(f"L1 calibration ECE {ece}   in-distribution micro-F1 {ref:.3f} vs sealed micro-F1 {m['policies']['micro']['f1']:.3f}")
    print("\ninvariants:")
    for k, v in inv.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    print(f"\nartifacts in {out}/: dashboard.html, metrics.json, benchmark.json, verdicts.jsonl, audit_log.jsonl")
    print(f"total {elapsed:.1f}s")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="voiceguard", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None, help="policy TOML (default: config/policies.toml)")
    p.add_argument("--model", default=str(DEFAULT_MODEL))
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="end-to-end train/evaluate/benchmark/dashboard")
    r.add_argument("--out", default="out")
    r.add_argument("--n", type=int, default=3000)
    r.add_argument("--seed", type=int, default=999)
    r.add_argument("--retrain", action="store_true")
    r.set_defaults(fn=cmd_run)

    t = sub.add_parser("train")
    t.set_defaults(fn=cmd_train)

    g = sub.add_parser("generate")
    g.add_argument("--split", choices=["train", "dev", "test"], default="test")
    g.add_argument("--n", type=int, default=500)
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("--out", default="out/generated")
    g.set_defaults(fn=cmd_generate)

    au = sub.add_parser("audit")
    au.add_argument("--input", required=True)
    au.add_argument("--out", default="out/audit")
    au.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    au.add_argument("--judge", choices=["offline", "anthropic"], default="offline")
    au.set_defaults(fn=cmd_audit)

    s = sub.add_parser("stream")
    s.add_argument("--input", required=True)
    s.add_argument("--n", type=int, default=3)
    s.add_argument("--only-flagged", action="store_true")
    s.set_defaults(fn=cmd_stream)

    v = sub.add_parser("verify-log")
    v.add_argument("path")
    v.set_defaults(fn=cmd_verify)

    bn = sub.add_parser("bench")
    bn.add_argument("--input", default=None)
    bn.add_argument("--n", type=int, default=3000)
    bn.set_defaults(fn=cmd_bench)

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
