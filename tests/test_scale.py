"""Full-day scale harness (run small here; `make scale` runs the real 100,000 calls)."""

import json


def test_scale_harness_accounts_for_every_call(tmp_path, small_model):
    from voiceguard.scale import main

    _, model_path = small_model
    assert main(["--n", "300", "--workers", "1", "--out", str(tmp_path), "--model", str(model_path)]) == 0
    report = json.loads((tmp_path / "scale.json").read_text())
    assert report["conservation_ok"] and report["calls"] == 300
    assert sum(report["status"].values()) == 300
