"""Shared fixtures. Policy tests use a ScriptedAnnotator (labels given explicitly), so
policy logic is verified independently of the ML model."""

from __future__ import annotations

import dataclasses
from typing import Any, Sequence

import pytest

from voiceguard.annotate import Annotation
from voiceguard.config import load_config
from voiceguard.detectors.numeric import extract_waiver
from voiceguard.detectors.pii import find_pii
from voiceguard.engine import Auditor, Verdict
from voiceguard.ledger import Ledger
from voiceguard.schema import Call, Turn, parse_call


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def cfg_fail(cfg):
    """Config where model-based absence findings FAIL instead of REVIEW."""
    return dataclasses.replace(cfg, absence_findings="fail")


def record(turns: Sequence[tuple[str, str]], call_id: str = "c1", start: str | None = "2026-12-01T10:00:00+05:30",
           borrower: str | None = "b1", direction: str = "outbound", events: Sequence[dict] = (),
           meta: dict | None = None, tz: str | None = "Asia/Kolkata") -> dict[str, Any]:
    r: dict[str, Any] = {"call_id": call_id, "direction": direction,
                         "turns": [{"speaker": s, "text": t} for s, t in turns],
                         "events": list(events),
                         "metadata": meta or {"lender": "Test Finance", "loan": {"outstanding": 50000, "max_waiver_pct": 10}}}
    if start is not None:
        r["start_ts"] = start
    if borrower is not None:
        r["borrower_id"] = borrower
    if tz is not None:
        r["borrower_tz"] = tz
    return r


class ScriptedAnnotator:
    """Labels come from a script; PII and waiver size are computed by the real L0 detectors."""

    version = "scripted"

    def __init__(self, script: dict[str, list[dict]]):
        self.script = script

    def _ann(self, call: Call, turn: Turn) -> Annotation:
        spec = self.script.get(call.call_id, [])
        s = spec[turn.idx] if turn.idx < len(spec) else {}
        labels = frozenset(s.get("labels", ()))
        uncertain = frozenset(s.get("uncertain", ()))
        waiver = extract_waiver(turn.text, call.outstanding) if "offer_waiver" in labels | uncertain else None
        return Annotation(labels, uncertain, {l: 0.9 for l in labels} | {l: 0.4 for l in uncertain},
                          tuple(find_pii(turn.text)), waiver, "model")

    def annotate_calls(self, calls):
        return [[self._ann(c, t) for t in c.turns] for c in calls]

    def annotate_turn(self, call, turn):
        return self._ann(call, turn)


def audit(cfg, items: Sequence[tuple[dict, list[dict]]], judge=None, ledger: Ledger | None = None) -> list[Verdict]:
    """Audit (record, per-turn label script) pairs in order with one shared ledger."""
    script = {r["call_id"]: s for r, s in items}
    auditor = Auditor(cfg, ScriptedAnnotator(script), judge)
    ledger = ledger or Ledger(exempt_directions=cfg.window_exempt_directions)
    calls = [parse_call(r, cfg.default_timezone) for r, _ in items]
    return auditor.audit_calls(calls, ledger)


def compliant_turns() -> tuple[list[tuple[str, str]], list[dict]]:
    turns = [
        ("agent", "Hello, I'm an AI assistant calling from Test Finance. This call is recorded."),
        ("customer", "Yes, speaking."),
        ("agent", "For security, please confirm your date of birth."),
        ("customer", "1 March 1990."),
        ("agent", "Thank you, you're verified. Your EMI of Rs. 4,500 is overdue."),
        ("customer", "Okay, I'll pay Friday."),
        ("agent", "Thank you, goodbye."),
    ]
    script = [
        {"labels": ["disclose_ai", "identify_org", "disclose_recording"]},
        {}, {}, {},
        {"labels": ["verify_confirmed", "debt_detail"]},
        {}, {},
    ]
    return turns, script


@pytest.fixture(scope="session")
def small_model(tmp_path_factory, cfg):
    """A quickly trained model for integration tests (smaller than the production one)."""
    from voiceguard.training import train_model

    model, _ = train_model(cfg, n_train=1500, n_val=500, seed=303)
    path = tmp_path_factory.mktemp("model") / "intent_model.joblib"
    model.save(path)
    return model, path
