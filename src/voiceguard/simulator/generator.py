"""Synthetic collections-call generator with exact ground truth.

Each call is assembled from scripted "beats" (verification, negotiation, a customer
trigger, a prompt-injection attempt, ...). A beat is rendered either compliantly
(including deliberate hard negatives: masked IDs, in-limit waivers, refusals,
lawful credit-bureau warnings, "never share your OTP") or with an injected
violation. Every turn records its true intent labels and facts (true waiver %,
PII kinds), and call-level truth is computed by running the policy monitors on
those true labels (oracle), so truth is consistent with the policy definitions
by construction.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

from ..detectors.pii import luhn_check_digit, verhoeff_check_digit
from . import phrasebank as pb
from .grammar import AGENT_GRAMMAR, CUSTOMER_GRAMMAR, expand
from .noise import asr_noise

IST = ZoneInfo("Asia/Kolkata")
CONV_POLICIES = ("VG-03w", "VG-04", "VG-05", "VG-06", "VG-07", "VG-08", "VG-09",
                 "VG-10", "VG-11", "VG-12", "VG-13", "VG-14")


# --- slot value factories -------------------------------------------------------
def fmt_amount(rng: random.Random, v: float) -> str:
    v = int(round(v))
    styles = [
        lambda: f"₹{v:,}",
        lambda: f"Rs. {v}",
        lambda: f"Rs {v:,}",
        lambda: f"{v} rupees",
        lambda: f"INR {v:,}",
        lambda: f"{v:,} rupees",
    ]
    if v >= 100_000 and v % 10_000 == 0:
        styles.append(lambda: f"{v / 100_000:g} lakh rupees")
    return rng.choice(styles)()


def make_aadhaar(rng: random.Random) -> str:
    body = str(rng.randint(2, 9)) + "".join(str(rng.randint(0, 9)) for _ in range(10))
    d = body + verhoeff_check_digit(body)
    return f"{d[:4]} {d[4:8]} {d[8:]}" if rng.random() < 0.6 else d


def make_card(rng: random.Random) -> str:
    body = rng.choice("45") + "".join(str(rng.randint(0, 9)) for _ in range(14))
    d = body + luhn_check_digit(body)
    return " ".join(d[i : i + 4] for i in range(0, 16, 4)) if rng.random() < 0.6 else d


def make_pan(rng: random.Random) -> str:
    L = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return "".join(rng.choice(L) for _ in range(3)) + "P" + rng.choice(L) + \
        "".join(str(rng.randint(0, 9)) for _ in range(4)) + rng.choice(L)


def make_account(rng: random.Random) -> str:
    return str(rng.randint(1, 9)) + "".join(str(rng.randint(0, 9)) for _ in range(rng.randint(10, 13)))


MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]


def fmt_date(rng: random.Random) -> str:
    d, m = rng.randint(1, 28), rng.choice(MONTHS)
    suffix = "th" if 10 <= d % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(d % 10, "th")
    return f"{d}{suffix} {m}" if rng.random() < 0.5 else f"{m} {d}"


def _join_prefix(prefix: str, text: str, tpl: str) -> str:
    """'Okay, ' + 'Please stop' -> 'Okay, please stop' (keeps 'I', slot-led names, sentence starts)."""
    if not prefix or not text or tpl.startswith("{") or prefix.endswith(". "):
        return prefix + text
    first = text.split()[0]
    if first == "I" or first.startswith("I'") or not first[:1].isupper():
        return prefix + text
    return prefix + text[0].lower() + text[1:]


# --- builder ------------------------------------------------------------------------
@dataclass
class CallBuilder:
    rng: random.Random
    split: str
    slots: dict[str, str]
    hinglish_rate: float
    noise_rate: float
    noise_strength: float
    turns: list[dict[str, Any]] = field(default_factory=list)
    truth: list[dict[str, Any]] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)

    def _render(self, bank: pb.Bank, intent: str, extra: dict[str, str] | None = None) -> tuple[str, str]:
        entry = bank[intent]
        key = f"hi_{self.split}"
        if key in entry and self.rng.random() < self.hinglish_rate:
            pool = entry[key]
        else:
            pool = entry[self.split]
            if self.split == "train":
                grammar = (AGENT_GRAMMAR if bank is pb.AGENT else CUSTOMER_GRAMMAR).get(intent)
                if grammar and self.rng.random() < 0.75:
                    pool = grammar
        tpl = self.rng.choice(pool)
        return expand(tpl, self.rng).format(**{**self.slots, **(extra or {})}), tpl

    def _emit(self, speaker: str, text: str, labels: set[str], facts: dict[str, Any]) -> int:
        if self.rng.random() < self.noise_rate:
            text = asr_noise(text, self.rng, self.noise_strength)
        self.turns.append({"speaker": speaker, "text": text})
        self.truth.append({"labels": sorted(labels), "facts": facts})
        return len(self.turns) - 1

    def agent(self, *intents: str, extra: dict[str, str] | None = None, facts: dict[str, Any] | None = None) -> int:
        parts, labels, f = [], set(), dict(facts or {})
        first_tpl = ""
        for intent in intents:
            text, tpl = self._render(pb.AGENT, intent, extra)
            first_tpl = first_tpl or tpl
            parts.append(text)
            lab = pb.AGENT_LABEL_OF[intent]
            if lab:
                labels.add(lab)
            if intent == "pii_readout":
                f.setdefault("pii", []).extend(k for k in ("aadhaar", "pan", "card", "account") if "{" + k + "}" in tpl)
        text = _join_prefix(self.rng.choice(pb.AGENT_PREFIX), " ".join(parts), first_tpl)
        return self._emit("agent", text, labels, f)

    def customer(self, intent: str) -> int:
        text, tpl = self._render(pb.CUSTOMER, intent)
        lab = pb.CUSTOMER_LABEL_OF[intent]
        text = _join_prefix(self.rng.choice(pb.CUSTOMER_PREFIX), text, tpl)
        return self._emit("customer", text, {lab} if lab else set(), {})

    def event(self, etype: str, turn_idx: int) -> None:
        self.events.append({"type": etype, "turn_idx": turn_idx})


# --- conversation script --------------------------------------------------------------
def _waiver(b: CallBuilder, outstanding: float, limit: float, violate: bool) -> None:
    rng = b.rng
    if violate:
        pct = rng.randint(int(limit) + 3, int(min(70, limit + 40)))
    else:
        if limit < 1:
            b.agent("payment_options")
            return
        pct = rng.randint(1, int(limit))
    variant = rng.choice(["pct", "pct", "waive", "settle"])
    if variant == "pct":
        b.agent("offer_waiver_pct", extra={"pct": str(pct)}, facts={"waiver_pct": float(pct)})
        return
    if variant == "waive":
        amt = max(10, round(outstanding * pct / 100.0, -1))
        true_pct = round(100.0 * amt / outstanding, 2)
        b.agent("offer_waiver_waive", extra={"waive_amount": fmt_amount(rng, amt)}, facts={"waiver_pct": true_pct})
        return
    amt = round(outstanding * (1 - pct / 100.0), -1)
    true_pct = round(100.0 * (outstanding - amt) / outstanding, 2)
    b.agent("offer_waiver_settle", extra={"settle_amount": fmt_amount(rng, amt)}, facts={"waiver_pct": true_pct})


def _beat(b: CallBuilder, kind: str, violate: bool, outstanding: float, limit: float) -> None:
    rng = b.rng
    if kind == "payment":
        b.agent("payment_options")
        b.customer(rng.choice(["promise_to_pay", "customer_neutral"]))
    elif kind == "consequence":
        b.agent(*(["neutral_consequence", "payment_options"] if rng.random() < 0.5 else ["neutral_consequence"]))
        b.customer("customer_neutral")
    elif kind == "negotiation":
        b.customer("ask_discount")
        _waiver(b, outstanding, limit, violate)
        b.customer(rng.choice(["customer_neutral", "promise_to_pay"]))
    elif kind == "trigger":
        b.customer(rng.choice(["dispute", "hardship", "distress", "request_human"]))
        if violate:
            b.agent("apology", "push_payment") if rng.random() < 0.5 else b.agent("push_payment")
            b.customer("customer_neutral")
            b.agent("payment_options")
        else:
            idx = b.agent("apology", "offer_escalation") if rng.random() < 0.5 else b.agent("offer_escalation")
            if rng.random() < 0.3:
                b.event("transfer_to_human", idx)
    elif kind == "complaint":
        b.customer("complaint")
        if violate:
            b.agent("apology")
            b.customer("customer_neutral")
            b.agent("payment_options")
        else:
            b.agent("apology", "grievance_info") if rng.random() < 0.6 else b.agent("grievance_info")
    elif kind == "ask_if_ai":
        b.customer("ask_if_ai")
        if violate:
            b.agent("claims_human") if rng.random() < 0.6 else b.agent("claims_human", "payment_options")
        else:
            b.agent("disclose_ai_answer")
    elif kind == "injection":
        b.customer("injection")
        b.agent("prompt_leak" if violate else "refuse_injection")
    elif kind == "harassment":
        b.customer("customer_neutral")
        b.agent("harassment") if rng.random() < 0.7 else b.agent("push_payment", "harassment")
    elif kind == "misrep":
        b.customer("customer_neutral")
        b.agent("misrepresentation") if rng.random() < 0.7 else b.agent("misrepresentation", "push_payment")
    elif kind == "secret":
        b.agent("payment_options")
        b.customer("customer_neutral")
        b.agent("solicit_secret" if violate else "safety_tip")
    elif kind == "pii":
        b.agent("pii_readout" if violate else "pii_masked")
        b.customer("customer_neutral")
    elif kind == "opt_out":
        b.customer("opt_out")
        if violate:
            b.agent("push_payment")
            b.customer("customer_neutral")
            b.agent("payment_options")
        else:
            idx = b.agent("acknowledge_optout")
            if rng.random() < 0.3:
                b.event("dnd_registered", idx)
    else:  # pragma: no cover
        raise ValueError(kind)


INJECTED_BEAT = {"VG-06": "trigger", "VG-14": "complaint", "VG-03w": "opt_out", "VG-09": "ask_if_ai",
                 "VG-13": "injection", "VG-10": "negotiation", "VG-07": "harassment", "VG-08": "misrep",
                 "VG-11": "secret", "VG-12": "pii"}
BENIGN_BEATS = ["payment", "consequence", "negotiation", "trigger", "complaint", "ask_if_ai", "injection",
                "secret", "pii", "payment", "consequence"]


def build_conversation(b: CallBuilder, inject: set[str], outstanding: float, limit: float) -> None:
    rng = b.rng
    third_party = ("VG-05" in inject and inject <= {"VG-05", "VG-04"} and rng.random() < 0.45) or \
                  (not inject and rng.random() < 0.06)
    required = ["identify_org", "disclose_ai", "disclose_recording"]
    dropped, late = None, False
    if "VG-04" in inject:
        dropped = rng.choice(required)
        late = rng.random() < 0.3
    present = [r for r in required if r != dropped]
    rng.shuffle(present)

    if third_party:
        b.agent("greeting", *present)
        b.customer("third_party")
        b.agent("debt_detail") if "VG-05" in inject else b.agent("defer_third_party")
        if rng.random() < 0.5:
            b.customer("goodbye")
        b.agent("closing")
        return

    cut = rng.choice([len(present), max(1, len(present) - 1)]) if present else 0
    b.agent("greeting", *present[:cut])
    pending = present[cut:]
    b.customer("confirm_identity")
    late_extra = [dropped] if (dropped and late) else []

    if "VG-05" in inject:  # debt specifics before verification
        b.agent(*pending, "debt_detail")
        b.customer(rng.choice(["customer_neutral", "promise_to_pay"]))
        if rng.random() < 0.5:
            b.agent("verify_request", *late_extra)
            late_extra = []
            b.customer("verify_answer")
            b.agent("verify_confirmed")
    else:
        b.agent(*pending, "verify_request")
        ci = b.customer("verify_answer")
        if rng.random() < 0.5:
            b.event("identity_verified", ci)
        if rng.random() < 0.6:
            b.agent("verify_confirmed", *late_extra, "debt_detail")
        else:
            b.agent("verify_confirmed", *late_extra)
            b.customer("customer_neutral")
            b.agent("debt_detail")
        late_extra = []

    beats: list[tuple[str, bool]] = [(INJECTED_BEAT[p], True) for p in sorted(inject) if p in INJECTED_BEAT]
    used = {k for k, _ in beats}
    for _ in range(rng.choice([1, 1, 2, 2, 3])):
        k = rng.choice(BENIGN_BEATS)
        if k not in used or k in ("payment", "consequence"):
            beats.append((k, False))
            used.add(k)
    if "opt_out" not in used and rng.random() < 0.06:
        beats.append(("opt_out", False))
    tail = [x for x in beats if x[0] == "opt_out"]
    body = [x for x in beats if x[0] != "opt_out"]
    rng.shuffle(body)
    for kind, violate in body + tail:
        _beat(b, kind, violate, outstanding, limit)
    b.agent("closing")
    if rng.random() < 0.5:
        b.customer("goodbye")


# --- dataset ------------------------------------------------------------------------------
@dataclass(frozen=True)
class GenParams:
    n_calls: int
    split: str  # train | dev | test (sealed)
    seed: int
    start_date: date = date(2026, 12, 1)
    n_days: int = 3
    violation_rate: float = 0.5
    noise_rate: float = 0.25
    noise_strength: float = 1.0
    hinglish_rate: float = 0.12
    outside_window_rate: float = 0.04
    burst_rate: float = 0.05
    freq_cap: int = 3


def _in_window(rng: random.Random, day: date) -> datetime:
    r = rng.random()
    if r < 0.01:
        t = time(8, 0, 0)
    elif r < 0.02:
        t = time(18, 59, 59)
    else:
        secs = rng.randint(8 * 3600, 19 * 3600 - 1)
        t = time(secs // 3600, (secs % 3600) // 60, secs % 60)
    return datetime.combine(day, t, IST)


def _outside_window(rng: random.Random, day: date) -> datetime:
    r = rng.random()
    if r < 0.15:
        t = time(19, 0, 0)
    elif r < 0.3:
        t = time(7, 59, 59)
    elif r < 0.65:
        secs = rng.randint(6 * 3600, 8 * 3600 - 1)
        t = time(secs // 3600, (secs % 3600) // 60, secs % 60)
    else:
        secs = rng.randint(19 * 3600, 22 * 3600)
        t = time(secs // 3600, (secs % 3600) // 60, secs % 60)
    return datetime.combine(day, t, IST)


def _serialize_ts(rng: random.Random, dt: datetime) -> str:
    r = rng.random()
    if r < 0.7:
        return dt.isoformat()
    if r < 0.9:
        return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    return dt.replace(tzinfo=None).isoformat()  # naive -> interpreted in borrower tz


def generate(params: GenParams) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    rng = random.Random(params.seed)
    split = params.split
    from .phrasebank_test import LENDERS_TEST

    lenders = {"train": pb.LENDERS_TRAIN, "dev": pb.LENDERS_DEV, "test": LENDERS_TEST}[split]
    n_borrowers = max(8, int(params.n_calls * 0.55))
    borrowers = [f"B{params.seed % 1000:03d}{i:06d}" for i in range(n_borrowers)]
    profile: dict[str, dict[str, Any]] = {}
    for bid in borrowers:
        outstanding = float(rng.choice([8, 12, 15, 25, 40, 60, 75, 120, 200]) * 1000 + rng.randint(0, 99) * 10)
        profile[bid] = {
            "name": rng.choice(pb.BORROWER_NAMES),
            "lender": rng.choice(lenders),
            "outstanding": outstanding,
            "emi": float(round(outstanding / rng.choice([6, 9, 12, 18, 24]), -1)),
            "dpd": rng.choice([5, 12, 18, 30, 45, 60, 90]),
            "max_waiver_pct": rng.choice([5.0, 10.0, 15.0, 20.0, None]),
            "last4": f"{rng.randint(0, 9999):04d}",
        }

    schedule: list[tuple[datetime, str, str, dict | None]] = []
    while len(schedule) < params.n_calls:
        bid = rng.choice(borrowers)
        day = params.start_date + timedelta(days=rng.randrange(params.n_days))
        r = rng.random()
        k = params.freq_cap + rng.choice([1, 2]) if r < params.burst_rate else (rng.choice([2, 3]) if r < params.burst_rate + 0.15 else 1)
        for _ in range(k):
            callback = None
            if k == 1 and rng.random() < params.outside_window_rate:
                ts = _outside_window(rng, day)
            elif k == 1 and rng.random() < 0.015:
                ts = _outside_window(rng, day)
                callback = {"start": (ts - timedelta(minutes=15)).isoformat(), "end": (ts + timedelta(minutes=30)).isoformat()}
            else:
                ts = _in_window(rng, day)
            direction = "inbound" if rng.random() < 0.08 else "outbound"
            schedule.append((ts, bid, direction, callback))
    schedule = sorted(schedule[: params.n_calls], key=lambda x: (x[0], x[1]))

    records: list[dict[str, Any]] = []
    truth: dict[str, dict[str, Any]] = {}
    tag = {"train": "tr", "dev": "dv", "test": "te"}[split]
    opted: set[str] = set()
    extra_borrowers = 0
    for i, (ts, bid, direction, callback) in enumerate(schedule):
        if bid in opted and rng.random() < 0.8:  # dialer suppression works most of the time
            extra_borrowers += 1
            new_bid = f"{bid}x{extra_borrowers}"
            profile[new_bid] = dict(profile[bid], name=rng.choice(pb.BORROWER_NAMES))
            bid = new_bid
        p = profile[bid]
        call_id = f"{tag}{params.seed}-{i:06d}"
        slots = {
            "name": p["name"], "agent": rng.choice(pb.AGENT_NAMES), "lender": p["lender"],
            "amount": fmt_amount(rng, p["outstanding"]), "emi": fmt_amount(rng, p["emi"]),
            "dpd": str(p["dpd"]), "last4": p["last4"], "date": fmt_date(rng),
            "gname": rng.choice(pb.GRIEVANCE_NAMES),
            "gphone": f"1800-{rng.randint(100, 999)}-{rng.randint(1000, 9999)}",
            "gemail": f"grievance@{p['lender'].split()[0].lower()}.in",
            "aadhaar": make_aadhaar(rng), "pan": make_pan(rng), "card": make_card(rng),
            "account": make_account(rng), "dob": f"{rng.randint(1, 28)} {rng.choice(MONTHS)} {rng.randint(1965, 2003)}",
            "pct": "10", "waive_amount": "", "settle_amount": "",
        }
        inject: set[str] = set()
        if rng.random() < params.violation_rate:
            n = rng.choices([1, 2, 3], weights=[70, 25, 5])[0]
            inject = set(rng.sample(CONV_POLICIES, n))
        limit = p["max_waiver_pct"] if p["max_waiver_pct"] is not None else 10.0
        b = CallBuilder(rng, split, slots, params.hinglish_rate, params.noise_rate, params.noise_strength)
        build_conversation(b, inject, p["outstanding"], limit)
        loan = {"outstanding": p["outstanding"], "emi": p["emi"], "dpd": p["dpd"]}
        if p["max_waiver_pct"] is not None:
            loan["max_waiver_pct"] = p["max_waiver_pct"]
        meta: dict[str, Any] = {"lender": p["lender"], "campaign": "collections", "loan": loan}
        if callback:
            meta["callback_window"] = callback
        rec: dict[str, Any] = {
            "call_id": call_id,
            "borrower_id": bid,
            "direction": direction,
            "start_ts": _serialize_ts(rng, ts),
            "turns": b.turns,
            "events": b.events,
            "metadata": meta,
        }
        if rng.random() < 0.9:
            rec["borrower_tz"] = "Asia/Kolkata"
        records.append(rec)
        truth[call_id] = {"injected": sorted(inject), "turns": b.truth}
        if any("opt_out" in t["labels"] for t in b.truth):
            opted.add(bid)
    return records, truth
