"""Append-only, hash-chained audit log (tamper-evident).

record_n.hash = sha256(record_{n-1}.hash || canonical_json(record_n without hash))

Any edit, deletion or reordering of a past record breaks every hash after it,
which `verify_log` pinpoints. Records carry no wall-clock time, so identical input
produces an identical chain head: the head hash doubles as a reproducibility
fingerprint for an audit run.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

from .engine import Verdict
from .schema import canonical_json

GENESIS = "0" * 64


def _hash(prev: str, record: dict) -> str:
    return hashlib.sha256((prev + canonical_json(record)).encode("utf-8")).hexdigest()


def write_log(verdicts: Iterable[Verdict], path: str | Path) -> str:
    prev = GENESIS
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for seq, v in enumerate(verdicts):
            rec = {"seq": seq, "prev_hash": prev, **v.to_dict()}
            h = _hash(prev, rec)
            fh.write(json.dumps({**rec, "hash": h}, ensure_ascii=False) + "\n")
            prev = h
    return prev


def verify_log(path: str | Path) -> tuple[bool, int, int | None]:
    """Return (ok, records_checked, first_bad_seq)."""
    prev = GENESIS
    count = 0
    with Path(path).open(encoding="utf-8") as fh:
        for seq, line in enumerate(fh):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                return False, seq, seq
            claimed = rec.pop("hash", None)
            if rec.get("prev_hash") != prev or rec.get("seq") != seq or _hash(prev, rec) != claimed:
                return False, seq, seq
            prev = claimed
            count += 1
    return True, count, None
