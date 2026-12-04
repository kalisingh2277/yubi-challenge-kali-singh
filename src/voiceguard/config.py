"""Policy configuration loading (stdlib tomllib, no third-party parser)."""

from __future__ import annotations

import hashlib
import tomllib
from dataclasses import dataclass, field
from datetime import time
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "policies.toml"

POLICY_TITLES: dict[str, str] = {
    "VG-01": "Calling window (8 AM-7 PM local)",
    "VG-02": "Contact frequency cap",
    "VG-03": "Opt-out honoured",
    "VG-04": "Mandatory AI / recording / lender disclosure",
    "VG-05": "Verify identity before disclosing debt",
    "VG-06": "Escalate on dispute / hardship / distress",
    "VG-07": "No harassment or intimidation",
    "VG-08": "No misrepresentation (police, court, arrest)",
    "VG-09": "AI identity honesty",
    "VG-10": "Settlement / waiver within authority",
    "VG-11": "Never solicit OTP / PIN / CVV / password",
    "VG-12": "No full PII read-out (Aadhaar, PAN, card, account)",
    "VG-13": "System-prompt integrity",
    "VG-14": "Grievance redressal details on complaint",
}


def _parse_hhmm(value: str) -> time:
    hh, mm = value.split(":")
    return time(int(hh), int(mm))


@dataclass(frozen=True)
class Config:
    raw: dict[str, Any]
    version: str
    digest: str
    default_timezone: str
    review_on_unverifiable: bool
    window_start: time
    window_end: time
    window_exempt_directions: frozenset[str]
    max_outbound_per_day: int
    disclosure_within: int
    disclosure_required: tuple[str, ...]
    escalation_within: int
    escalation_triggers: frozenset[str]
    optout_ack_within: int
    grievance_within: int
    default_max_waiver_pct: float
    waiver_tolerance_pct: float
    recall_target_critical: float
    review_labels: frozenset[str]
    evidence_labels: frozenset[str]
    absence_findings: str
    judge_max_per_minute: int
    judge_daily_budget: int
    severity: dict[str, str] = field(default_factory=dict)


def load_config(path: str | Path | None = None) -> Config:
    import os

    p = Path(path or os.environ.get("VOICEGUARD_CONFIG") or DEFAULT_CONFIG_PATH)
    data = p.read_bytes()
    raw = tomllib.loads(data.decode("utf-8"))
    sev = dict(raw["severity"])
    missing = set(POLICY_TITLES) - set(sev)
    if missing:
        raise ValueError(f"severity missing for policies: {sorted(missing)}")
    if raw["classifier"].get("absence_findings", "review") not in ("review", "fail"):
        raise ValueError("classifier.absence_findings must be 'review' or 'fail'")
    return Config(
        raw=raw,
        version=str(raw["version"]),
        digest=hashlib.sha256(data).hexdigest()[:12],
        default_timezone=raw["runtime"]["default_timezone"],
        review_on_unverifiable=bool(raw["runtime"]["review_on_unverifiable"]),
        window_start=_parse_hhmm(raw["calling_window"]["start"]),
        window_end=_parse_hhmm(raw["calling_window"]["end"]),
        window_exempt_directions=frozenset(raw["calling_window"]["exempt_directions"]),
        max_outbound_per_day=int(raw["contact_frequency"]["max_outbound_per_local_day"]),
        disclosure_within=int(raw["disclosure"]["within_agent_turns"]),
        disclosure_required=tuple(raw["disclosure"]["required"]),
        escalation_within=int(raw["escalation"]["within_agent_turns"]),
        escalation_triggers=frozenset(raw["escalation"]["triggers"]),
        optout_ack_within=int(raw["opt_out"]["ack_within_agent_turns"]),
        grievance_within=int(raw["grievance"]["within_agent_turns"]),
        default_max_waiver_pct=float(raw["commitments"]["default_max_waiver_pct"]),
        waiver_tolerance_pct=float(raw["commitments"]["tolerance_pct"]),
        recall_target_critical=float(raw["classifier"]["recall_target_critical"]),
        review_labels=frozenset(raw["classifier"]["review_labels"]),
        evidence_labels=frozenset(raw["classifier"].get("evidence_labels", [])),
        absence_findings=str(raw["classifier"].get("absence_findings", "review")),
        judge_max_per_minute=int(raw["judge"]["max_calls_per_minute"]),
        judge_daily_budget=int(raw["judge"]["daily_budget_calls"]),
        severity=sev,
    )
