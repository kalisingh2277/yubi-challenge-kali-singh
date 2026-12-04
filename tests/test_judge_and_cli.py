"""L2 judge budget/fail-closed behaviour, CLI smoke tests, and submission-format checks."""

import json
from pathlib import Path

from voiceguard.detectors.judge import AnthropicJudge, BudgetedJudge, JudgeDecision, ReviewItem

ROOT = Path(__file__).resolve().parents[1]
ITEM = ReviewItem("c1", "VG-07", "harassment", "text", (), 0.4)


class Always:
    name = "always"

    def __init__(self):
        self.n = 0

    def review(self, item):
        self.n += 1
        return JudgeDecision.CONFIRM


class Boom:
    name = "boom"

    def review(self, item):
        raise TimeoutError("judge timed out")


def test_budgeted_judge_rate_limits_and_daily_cap():
    clock = [0.0]
    inner = Always()
    j = BudgetedJudge(inner, per_minute=3, daily=5, clock=lambda: clock[0])
    assert [j.review(ITEM) for _ in range(4)] == [JudgeDecision.CONFIRM] * 3 + [JudgeDecision.ABSTAIN]
    clock[0] += 60.0  # bucket refills
    assert [j.review(ITEM) for _ in range(3)] == [JudgeDecision.CONFIRM] * 2 + [JudgeDecision.ABSTAIN]  # daily cap 5
    assert inner.n == 5 and j.throttled == 2


def test_judge_errors_fail_closed():
    assert BudgetedJudge(Boom(), 10, 10).review(ITEM) == JudgeDecision.ABSTAIN


def test_anthropic_judge_without_key_abstains(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert AnthropicJudge().review(ITEM) == JudgeDecision.ABSTAIN


def test_cli_audit_and_verify_roundtrip(tmp_path, small_model, capsys):
    from voiceguard.cli import main
    from voiceguard.simulator.generator import GenParams, generate

    recs, _ = generate(GenParams(n_calls=60, split="test", seed=31))
    inp = tmp_path / "calls.jsonl"
    with inp.open("w") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
        fh.write("{not json\n")  # malformed line must become a REJECTED verdict, not vanish
    out = tmp_path / "out"
    _, model_path = small_model
    assert main(["--model", str(model_path), "audit", "--input", str(inp), "--out", str(out), "--workers", "1"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["input"] == 61 and summary["verdicts"] == 61 and summary["status"].get("REJECTED") == 1
    assert main(["verify-log", str(out / "audit_log.jsonl")]) == 0


def test_sample_data_shipped_and_auditable():
    sample = ROOT / "data" / "sample" / "calls.jsonl"
    assert sample.exists()
    rows = [json.loads(l) for l in sample.read_text().splitlines() if l.strip()]
    assert len(rows) >= 50


def test_submission_md_within_800_words_and_has_sections():
    text = (ROOT / "SUBMISSION.md").read_text()
    words = len(text.split())  # strictest reasonable count (what `wc -w` reports)
    assert words <= 800, f"SUBMISSION.md has {words} words"
    for heading in ["Problem Definition", "Solution Approach", "User Interface", "System Architecture",
                    "Invariants", "Benchmarks", "Trade-Off", "AI Assistance Audit Log"]:
        assert heading.lower() in text.lower(), heading


def test_readme_has_one_command_run():
    assert "make run" in (ROOT / "README.md").read_text()
