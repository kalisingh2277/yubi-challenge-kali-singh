# Sample data

| File | What it is |
|---|---|
| `calls.jsonl` | 200 simulated calls from the **sealed test** phrasing split (`voiceguard generate --split test --n 200 --seed 2026`). |
| `truth.jsonl` | Per-turn ground-truth intent labels and facts for `calls.jsonl`, plus which violations were injected. |
| `external_format.jsonl` | 4 hand-written calls in *other* platforms' shapes (`messages/role/content`, epoch-ms timestamps, `"bot: ..."` string turns) to show the lenient loader. Call `ext-004` is deliberately unauditable (no turns) and must come back `REJECTED`. |

Audit any of them:

```bash
PYTHONPATH=src python -m voiceguard audit --input data/sample/external_format.jsonl --out out/external
```
