"""Train the L1 intent model from simulator data.

Protocol (three disjoint phrasing families, see simulator/phrasebank.py):
  train  -> fit the classifier
  dev    -> calibrate per-label thresholds and review bands on phrasings the model
            has never seen (in-family validation separates classes almost perfectly,
            which would make the review band uselessly narrow)
  test   -> sealed; only used to report final numbers
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from .config import Config
from .detectors.intents import IntentModel
from .simulator.generator import GenParams, generate


def utterances(records: Sequence[dict], truth: Mapping[str, Any]) -> dict[str, tuple[list[str], list[list[str]]]]:
    out: dict[str, tuple[list[str], list[list[str]]]] = {"agent": ([], []), "customer": ([], [])}
    for rec in records:
        t_turns = truth[rec["call_id"]]["turns"]
        for turn, t in zip(rec["turns"], t_turns):
            texts, labels = out[turn["speaker"]]
            texts.append(turn["text"])
            labels.append(list(t["labels"]))
    return out


def train_model(cfg: Config, n_train: int = 4000, n_val: int = 1000, seed: int = 101) -> tuple[IntentModel, dict]:
    # Higher violation rate in training data gives the rare labels enough positives.
    tr_recs, tr_truth = generate(GenParams(n_calls=n_train, split="train", seed=seed, violation_rate=0.8))
    va_recs, va_truth = generate(GenParams(n_calls=n_val, split="dev", seed=seed + 1, violation_rate=0.6,
                                           noise_rate=0.35, noise_strength=1.5))
    tr, va = utterances(tr_recs, tr_truth), utterances(va_recs, va_truth)
    model = IntentModel.train(tr["agent"], tr["customer"], va["agent"], va["customer"],
                              cfg.review_labels | cfg.evidence_labels, cfg.recall_target_critical)
    stats = {
        "train_calls": n_train, "val_calls": n_val,
        "train_utterances": {k: len(v[0]) for k, v in tr.items()},
        "val_utterances": {k: len(v[0]) for k, v in va.items()},
        "thresholds": {
            sp: {l: [round(float(model.for_speaker(sp).tau[j]), 3), round(float(model.for_speaker(sp).tau_low[j]), 3)]
                 for j, l in enumerate(model.for_speaker(sp).labels)}
            for sp in ("agent", "customer")
        },
    }
    return model, stats
