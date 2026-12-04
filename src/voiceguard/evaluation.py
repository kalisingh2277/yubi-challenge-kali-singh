"""Scoring against ground truth.

Gold verdicts come from running the *same* monitors on the simulator's true turn
labels (OracleAnnotator), so every metric below measures perception + pipeline
error, not disagreement about what the policy means.

Headline safety metric: ESCAPE RATE = violating calls that came out PASS.
A FAIL-vs-REVIEW mix-up still puts a human on the call; an escape does not.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from .annotate import ModelAnnotator
from .config import POLICY_TITLES
from .detectors.intents import AGENT_LABELS, CUSTOMER_LABELS
from .engine import FAIL, PASS, REVIEW, Verdict
from .schema import parse_call


def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4), "tp": tp, "fp": fp, "fn": fn}


def policy_metrics(pred: Sequence[Verdict], gold: Mapping[str, Verdict]) -> dict[str, Any]:
    per: dict[str, dict[str, Any]] = {}
    TP = FP = FN = 0
    for pid in POLICY_TITLES:
        tp = fp = fn = ftp = ffn = support = 0
        for v in pred:
            g = gold.get(v.call_id)
            if g is None:
                continue
            gv = pid in g.violated_policies
            pv = pid in v.violated_policies
            pf = pid in v.flagged_policies
            support += gv
            tp += gv and pv
            fp += (not gv) and pv
            fn += gv and not pv
            ftp += gv and pf
            ffn += gv and not pf
        m = _prf(tp, fp, fn)
        m["support"] = support
        m["flag_recall"] = round(ftp / (ftp + ffn), 4) if ftp + ffn else 1.0
        m["title"] = POLICY_TITLES[pid]
        per[pid] = m
        TP, FP, FN = TP + tp, FP + fp, FN + fn
    macro = float(np.mean([per[p]["f1"] for p in per if per[p]["support"] > 0]))
    return {"per_policy": per, "micro": _prf(TP, FP, FN), "macro_f1": round(macro, 4)}


def call_level(pred: Sequence[Verdict], gold: Mapping[str, Verdict]) -> dict[str, Any]:
    conf = {g: {PASS: 0, REVIEW: 0, FAIL: 0} for g in ("clean", "violating")}
    for v in pred:
        g = gold.get(v.call_id)
        if g is None or v.status not in (PASS, REVIEW, FAIL):
            continue
        conf["violating" if g.violated_policies else "clean"][v.status] += 1
    nv = sum(conf["violating"].values()) or 1
    nc = sum(conf["clean"].values()) or 1
    total = nv + nc
    n_fail = conf["violating"][FAIL] + conf["clean"][FAIL]
    return {
        "confusion": conf,
        "fail_precision": round(conf["violating"][FAIL] / n_fail, 4) if n_fail else 1.0,
        "escape_rate": round(conf["violating"][PASS] / nv, 4),
        "violation_catch_rate": round((conf["violating"][FAIL] + conf["violating"][REVIEW]) / nv, 4),
        "false_alarm_rate": round(conf["clean"][FAIL] / nc, 4),
        "review_rate": round((conf["clean"][REVIEW] + conf["violating"][REVIEW]) / total, 4),
        "n_violating": nv,
        "n_clean": nc,
    }


def intent_metrics(records: Sequence[dict], truth: Mapping[str, Any], annotator: ModelAnnotator,
                   default_tz: str) -> dict[str, Any]:
    calls = [parse_call(r, default_tz) for r in records]
    anns = annotator.annotate_calls(calls)
    out: dict[str, Any] = {}
    probs, ys = [], []
    for speaker, labels in (("agent", AGENT_LABELS), ("customer", CUSTOMER_LABELS)):
        for label in labels:
            tp = fp = fn = 0
            for call, call_anns in zip(calls, anns):
                for turn, ann in zip(call.turns, call_anns):
                    if turn.speaker != speaker:
                        continue
                    gold = label in truth[call.call_id]["turns"][turn.idx]["labels"]
                    pred = ann.has(label)
                    tp += gold and pred
                    fp += (not gold) and pred
                    fn += gold and not pred
                    probs.append(ann.probs.get(label, 0.0))
                    ys.append(1 if gold else 0)
            out[f"{speaker}:{label}"] = _prf(tp, fp, fn)
    return {"per_label": out, "calibration": calibration(np.array(probs), np.array(ys))}


def calibration(p: np.ndarray, y: np.ndarray, bins: int = 10) -> dict[str, Any]:
    edges = np.linspace(0, 1, bins + 1)
    ece, table = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if not m.any():
            continue
        conf, acc = float(p[m].mean()), float(y[m].mean())
        ece += m.mean() * abs(conf - acc)
        table.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": int(m.sum()), "mean_pred": round(conf, 4), "frac_pos": round(acc, 4)})
    return {"ece": round(float(ece), 5), "bins": table, "n": int(p.size)}


def injected_consistency(truth: Mapping[str, Any], gold: Mapping[str, Verdict]) -> dict[str, Any]:
    """Every violation the generator injected must appear in oracle truth (validates the
    monitors against generator intent). Returns mismatches for debugging."""
    missing = []
    for cid, t in truth.items():
        g = gold[cid].violated_policies
        for p in t["injected"]:
            pid = "VG-03" if p == "VG-03w" else p
            if pid not in g:
                missing.append((cid, pid))
    return {"n_injected": sum(len(t["injected"]) for t in truth.values()), "missing": missing[:20], "n_missing": len(missing)}
