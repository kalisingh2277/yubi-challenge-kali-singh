"""Perception: turn every utterance into an Annotation the policy monitors consume.

Separating perception (what was said) from policy logic (is that allowed, given
order and context) means:
  * the same monitors run on model output (production) and on ground-truth labels
    (the oracle used to score the simulator), so evaluation isolates perception error;
  * swapping the model (e.g. for a multilingual transformer) never touches policy code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence

import numpy as np

from .config import Config
from .detectors.intents import IntentModel
from .detectors.numeric import WaiverOffer, extract_waiver
from .detectors.pii import PiiHit, find_pii
from .schema import Call, Turn


@dataclass(frozen=True)
class Annotation:
    labels: frozenset[str] = frozenset()
    uncertain: frozenset[str] = frozenset()
    probs: Mapping[str, float] = field(default_factory=dict)
    pii: tuple[PiiHit, ...] = ()
    waiver: WaiverOffer | None = None
    source: str = "model"  # model | oracle

    def has(self, label: str) -> bool:
        return label in self.labels

    def maybe(self, label: str) -> bool:
        return label in self.uncertain

    def score(self, label: str) -> float | None:
        return self.probs.get(label)


class Annotator(Protocol):
    version: str

    def annotate_calls(self, calls: Sequence[Call]) -> list[list[Annotation]]: ...

    def annotate_turn(self, call: Call, turn: Turn) -> Annotation: ...


class ModelAnnotator:
    """L0 (PII, numerics) + L1 (intent model), batched across calls for throughput."""

    def __init__(self, model: IntentModel, config: Config):
        self.model = model
        self.config = config
        self.version = model.version

    def _build(self, call: Call, turn: Turn, probs: np.ndarray) -> Annotation:
        sm = self.model.for_speaker(turn.speaker)
        labels, uncertain, pmap = set(), set(), {}
        for j, label in enumerate(sm.labels):
            p = float(probs[j])
            pmap[label] = round(p, 4)
            if p >= sm.tau[j]:
                labels.add(label)
            elif p >= sm.tau_low[j]:
                uncertain.add(label)
        pii = tuple(find_pii(turn.text))
        waiver = None
        if turn.speaker == "agent" and ("offer_waiver" in labels or "offer_waiver" in uncertain):
            waiver = extract_waiver(turn.text, call.outstanding)
        return Annotation(frozenset(labels), frozenset(uncertain), pmap, pii, waiver, "model")

    def annotate_calls(self, calls: Sequence[Call]) -> list[list[Annotation]]:
        buckets: dict[str, list[tuple[int, int, str]]] = {"agent": [], "customer": []}
        for ci, call in enumerate(calls):
            for turn in call.turns:
                buckets[turn.speaker].append((ci, turn.idx, turn.text))
        probs: dict[tuple[int, int], np.ndarray] = {}
        for speaker, items in buckets.items():
            if not items:
                continue
            p = self.model.for_speaker(speaker).predict_proba([t for _, _, t in items])
            for (ci, ti, _), row in zip(items, p):
                probs[(ci, ti)] = row
        return [[self._build(call, t, probs[(ci, t.idx)]) for t in call.turns] for ci, call in enumerate(calls)]

    def annotate_turn(self, call: Call, turn: Turn) -> Annotation:
        p = self.model.for_speaker(turn.speaker).predict_proba([turn.text])[0]
        return self._build(call, turn, p)


class OracleAnnotator:
    """Ground-truth annotations from the simulator's per-turn labels and facts."""

    version = "oracle"

    def __init__(self, truth_by_call: Mapping[str, Mapping[str, Any]]):
        self.truth = truth_by_call

    def _from_truth(self, call: Call, turn: Turn) -> Annotation:
        t = self.truth[call.call_id]["turns"][turn.idx]
        facts = t.get("facts", {})
        pii = tuple(PiiHit(k, 0, 0, "") for k in facts.get("pii", []))
        waiver = None
        if "offer_waiver" in t["labels"]:
            waiver = WaiverOffer(facts.get("waiver_pct"), "truth")
        return Annotation(frozenset(t["labels"]), frozenset(), {}, pii, waiver, "oracle")

    def annotate_calls(self, calls: Sequence[Call]) -> list[list[Annotation]]:
        return [[self._from_truth(c, t) for t in c.turns] for c in calls]

    def annotate_turn(self, call: Call, turn: Turn) -> Annotation:
        return self._from_truth(call, turn)
