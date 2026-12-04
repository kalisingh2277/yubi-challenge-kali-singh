"""Loader: accepts common transcript shapes, rejects unauditable records with a reason."""

from datetime import timezone

import pytest

from voiceguard.schema import MAX_TURN_CHARS, SchemaError, parse_call


def test_alias_shapes_accepted():
    call = parse_call({
        "id": "x1", "customer_id": "b9", "timestamp": 1764567000000,  # epoch ms
        "messages": [{"role": "assistant", "content": "hi"}, {"role": "user", "content": "hello"},
                     "bot: string-form turn"],
    })
    assert call.call_id == "x1" and call.borrower_id == "b9"
    assert [t.speaker for t in call.turns] == ["agent", "customer", "agent"]
    assert call.start_ts.tzinfo is not None


def test_timestamp_forms_agree():
    base = {"call_id": "a", "turns": [{"speaker": "agent", "text": "hi"}], "borrower_tz": "Asia/Kolkata"}
    ist = parse_call({**base, "start_ts": "2026-12-01T10:00:00+05:30"}).start_ts
    utc = parse_call({**base, "start_ts": "2026-12-01T04:30:00Z"}).start_ts
    naive = parse_call({**base, "start_ts": "2026-12-01T10:00:00"}).start_ts  # interpreted in borrower tz
    assert ist == utc == naive
    assert utc.astimezone(timezone.utc).hour == 4


@pytest.mark.parametrize("rec,reason", [
    ({"turns": [{"speaker": "agent", "text": "x"}]}, "missing call_id"),
    ({"call_id": "a", "turns": []}, "no turns"),
    ({"call_id": "a", "turns": [{"speaker": "narrator", "text": "x"}]}, "unknown speaker"),
    ({"call_id": "a", "turns": [{"speaker": "agent", "text": "x" * (MAX_TURN_CHARS + 1)}]}, "exceeds"),
    ({"call_id": "a", "start_ts": "not-a-date", "turns": [{"speaker": "agent", "text": "x"}]}, "bad start_ts"),
    ("just a string", "not a JSON object"),
])
def test_unauditable_records_rejected(rec, reason):
    with pytest.raises(SchemaError, match=reason):
        parse_call(rec)


def test_invalid_timezone_flagged_not_trusted():
    c = parse_call({"call_id": "a", "borrower_tz": "Mars/Olympus", "start_ts": "2026-12-01T10:00:00Z",
                    "turns": [{"speaker": "agent", "text": "x"}]})
    assert not c.tz_valid and c.tz == "Asia/Kolkata"


def test_content_hash_is_key_order_independent():
    a = {"call_id": "a", "turns": [{"speaker": "agent", "text": "x"}], "direction": "outbound"}
    b = {"direction": "outbound", "turns": [{"text": "x", "speaker": "agent"}], "call_id": "a"}
    assert parse_call(a).content_hash == parse_call(b).content_hash
