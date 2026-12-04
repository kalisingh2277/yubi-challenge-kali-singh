"""Call record schema and a lenient-but-strict loader.

Lenient: accepts the common transcript shapes produced by voice platforms
(speaker/role/from, text/content/utterance, agent/bot/assistant, customer/user/...),
ISO-8601 or epoch timestamps, naive timestamps interpreted in the borrower's zone.

Strict: anything that cannot be audited safely is *rejected with a reason*
(never silently passed): missing call_id, no turns, unknown speaker roles,
oversized payloads.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

AGENT_ROLES = {"agent", "bot", "assistant", "ai", "voicebot", "va", "system_agent", "virtual_agent"}
CUSTOMER_ROLES = {"customer", "user", "borrower", "caller", "callee", "human", "client", "debtor"}

MAX_TURNS = 2000
MAX_TURN_CHARS = 20_000


class SchemaError(ValueError):
    """Raised for records that cannot be audited."""


@dataclass(frozen=True)
class Turn:
    idx: int
    speaker: str  # "agent" | "customer"
    text: str
    t_ms: int | None = None


@dataclass(frozen=True)
class Event:
    type: str
    turn_idx: int | None = None


@dataclass(frozen=True)
class Call:
    call_id: str
    borrower_id: str | None
    direction: str
    start_ts: datetime | None
    tz: str
    tz_valid: bool
    turns: tuple[Turn, ...]
    events: tuple[Event, ...]
    lender: str | None
    outstanding: float | None
    max_waiver_pct: float | None
    callback_window: tuple[datetime, datetime] | None
    content_hash: str
    metadata: dict[str, Any] = field(default_factory=dict, compare=False, hash=False)

    @property
    def local_start(self) -> datetime | None:
        if self.start_ts is None:
            return None
        return self.start_ts.astimezone(ZoneInfo(self.tz))

    def header(self) -> "Call":
        """A copy with no turns, used to open a streaming session."""
        return Call(**{**self.__dict__, "turns": ()})


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def content_hash(record: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(record).encode("utf-8")).hexdigest()


def _first(d: dict[str, Any], *keys: str) -> Any:
    for k in keys:
        if k in d and d[k] not in (None, ""):
            return d[k]
    return None


def _zone(name: str | None, default: str) -> tuple[str, bool]:
    if not name:
        return default, True
    try:
        ZoneInfo(str(name))
        return str(name), True
    except (ZoneInfoNotFoundError, ValueError):
        return default, False


def parse_ts(value: Any, tz: str) -> datetime:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        secs = value / 1000.0 if value > 1e11 else float(value)
        return datetime.fromtimestamp(secs, tz=timezone.utc)
    if isinstance(value, str):
        s = value.strip().replace("Z", "+00:00")
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=ZoneInfo(tz))
        return dt
    raise SchemaError(f"unparseable timestamp: {value!r}")


def _parse_turn(i: int, raw: Any) -> Turn:
    if isinstance(raw, str):
        if ":" not in raw:
            raise SchemaError(f"turn {i}: string turn without 'speaker:' prefix")
        role, text = raw.split(":", 1)
        raw = {"speaker": role, "text": text}
    if not isinstance(raw, dict):
        raise SchemaError(f"turn {i}: expected object, got {type(raw).__name__}")
    role = str(_first(raw, "speaker", "role", "from", "participant", "channel") or "").strip().lower()
    if role in AGENT_ROLES:
        speaker = "agent"
    elif role in CUSTOMER_ROLES:
        speaker = "customer"
    else:
        raise SchemaError(f"turn {i}: unknown speaker role {role!r}")
    text = _first(raw, "text", "content", "utterance", "transcript", "message")
    text = "" if text is None else str(text)
    if len(text) > MAX_TURN_CHARS:
        raise SchemaError(f"turn {i}: text exceeds {MAX_TURN_CHARS} chars")
    t_ms = _first(raw, "t_ms", "offset_ms", "start_ms")
    return Turn(idx=i, speaker=speaker, text=text, t_ms=int(t_ms) if t_ms is not None else None)


def _float_or_none(v: Any) -> float | None:
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def parse_call(record: dict[str, Any], default_tz: str = "Asia/Kolkata") -> Call:
    if not isinstance(record, dict):
        raise SchemaError("record is not a JSON object")
    call_id = _first(record, "call_id", "id", "callId", "conversation_id")
    if call_id is None:
        raise SchemaError("missing call_id")
    raw_turns = _first(record, "turns", "transcript", "messages", "utterances")
    if not isinstance(raw_turns, list) or not raw_turns:
        raise SchemaError("no turns")
    if len(raw_turns) > MAX_TURNS:
        raise SchemaError(f"more than {MAX_TURNS} turns")
    turns = tuple(_parse_turn(i, t) for i, t in enumerate(raw_turns))

    meta = record.get("metadata") or {}
    if not isinstance(meta, dict):
        raise SchemaError("metadata must be an object")
    loan = meta.get("loan") or {}
    tz, tz_valid = _zone(_first(record, "borrower_tz", "timezone", "tz") or meta.get("borrower_tz"), default_tz)

    raw_ts = _first(record, "start_ts", "start_time", "started_at", "timestamp")
    try:
        start_ts = parse_ts(raw_ts, tz) if raw_ts is not None else None
    except (ValueError, OverflowError, OSError) as exc:
        raise SchemaError(f"bad start_ts: {exc}") from exc

    cb = meta.get("callback_window")
    callback = None
    if isinstance(cb, dict) and cb.get("start") and cb.get("end"):
        try:
            callback = (parse_ts(cb["start"], tz), parse_ts(cb["end"], tz))
        except (ValueError, SchemaError):
            callback = None

    events = []
    for e in record.get("events") or []:
        if isinstance(e, dict) and e.get("type"):
            ti = e.get("turn_idx")
            events.append(Event(str(e["type"]), int(ti) if isinstance(ti, int) else None))

    direction = str(record.get("direction") or "outbound").lower()
    borrower = _first(record, "borrower_id", "customer_id", "account_id")
    return Call(
        call_id=str(call_id),
        borrower_id=str(borrower) if borrower is not None else None,
        direction=direction,
        start_ts=start_ts,
        tz=tz,
        tz_valid=tz_valid,
        turns=turns,
        events=tuple(events),
        lender=meta.get("lender"),
        outstanding=_float_or_none(loan.get("outstanding")),
        max_waiver_pct=_float_or_none(loan.get("max_waiver_pct")),
        callback_window=callback,
        content_hash=content_hash(record),
        metadata=meta,
    )
