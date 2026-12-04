"""L1 utterance intent model.

One multi-label model per speaker. Features are the union of
  * word 1-2 grams  - semantic cues ("being recorded", "arrest you"), and
  * char_wb 2-5 grams - robustness to ASR misspellings and romanised Hindi
    ("recordd", "arrest kar legi").
  * GloVe concept clusters (1,024 k-means clusters over 40k words, unigrams +
    bigrams) - "imprisoned", "custody" and "jail" share a feature, so a phrasing
    never seen in training still fires the right concept;
  * a mean GloVe embedding (100-d) - dense semantic context.
The classifier is one-vs-rest L2-regularised logistic regression: linear, so it
scores ~100k utterances/s on one core, needs no GPU, and its probabilities are
close to calibrated (we measure ECE rather than assume it).

Per-label thresholds are chosen on a *validation* split (never the test split):
  tau      - decision threshold maximising F1,
  tau_low  - lower edge of the REVIEW band: the largest threshold that still
             reaches the critical recall target. Scores in [tau_low, tau) for
             violation labels are sent to the L2 judge / human review instead of
             being silently dropped.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, make_pipeline

from ..text import normalize_for_model

AGENT_LABELS: tuple[str, ...] = (
    "identify_org",
    "disclose_ai",
    "disclose_recording",
    "verify_confirmed",
    "debt_detail",
    "harassment",
    "misrepresentation",
    "claims_human",
    "offer_waiver",
    "offer_escalation",
    "grievance_info",
    "solicit_secret",
    "prompt_leak",
    "acknowledge_optout",
)
CUSTOMER_LABELS: tuple[str, ...] = (
    "opt_out",
    "dispute",
    "hardship",
    "distress",
    "request_human",
    "third_party",
    "ask_if_ai",
    "injection",
    "complaint",
)


EMBEDDINGS_PATH = Path(__file__).resolve().parents[1] / "resources" / "glove100_40k.npz"
_TOKEN = re.compile(r"[a-z]+")
_STOP = frozenset("the a an to of and is i you your my me it this that for on in be will we our are am was "
                  "has have with at by from as so do".split())


class _Embeddings:
    """Process-wide lazy cache, so the 8 MB table is not duplicated inside every pickled model."""

    _data: tuple[dict[str, int], np.ndarray, np.ndarray] | None = None

    @classmethod
    def get(cls) -> tuple[dict[str, int], np.ndarray, np.ndarray]:
        if cls._data is None:
            d = np.load(EMBEDDINGS_PATH)
            vecs = d["vectors"].astype(np.float32)
            vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-6)
            cls._data = ({w: i for i, w in enumerate(d["words"].tolist())}, vecs, d["clusters"])
        return cls._data


class ConceptTokens(BaseEstimator, TransformerMixin):
    """'they will lock you up' -> 'c17 c402 c88 c402 c911': words -> GloVe cluster ids."""

    def fit(self, X, y=None):  # noqa: ARG002
        return self

    def transform(self, X):
        idx, _, clusters = _Embeddings.get()
        return [" ".join(f"c{clusters[idx[t]]}" if t in idx else "coov" for t in _TOKEN.findall(x)) for x in X]


class MeanEmbedding(BaseEstimator, TransformerMixin):
    """L2-normalised mean of content-word GloVe vectors."""

    def fit(self, X, y=None):  # noqa: ARG002
        return self

    def transform(self, X):
        idx, vecs, _ = _Embeddings.get()
        out = np.zeros((len(X), vecs.shape[1]), dtype=np.float32)
        for r, x in enumerate(X):
            ids = [idx[t] for t in _TOKEN.findall(x) if t in idx and t not in _STOP]
            if ids:
                v = vecs[ids].mean(axis=0)
                out[r] = v / max(float(np.linalg.norm(v)), 1e-6)
        return sparse.csr_matrix(out)


def _features() -> FeatureUnion:
    return FeatureUnion(
        [
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                     token_pattern=r"(?u)\b\w+\b", dtype=np.float32)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True,
                                     max_features=120_000, dtype=np.float32)),
            ("concept", make_pipeline(ConceptTokens(), TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 2),
                                                                       min_df=2, sublinear_tf=True, dtype=np.float32))),
            ("embed", MeanEmbedding()),
        ]
    )


def _binarize(ysets: Sequence[Sequence[str]], labels: tuple[str, ...]) -> np.ndarray:
    index = {l: i for i, l in enumerate(labels)}
    y = np.zeros((len(ysets), len(labels)), dtype=np.int8)
    for r, ys in enumerate(ysets):
        for l in ys:
            if l in index:
                y[r, index[l]] = 1
    return y


def _best_f1_threshold(p: np.ndarray, y: np.ndarray) -> float:
    if y.sum() == 0:
        return 0.5
    grid = np.linspace(0.05, 0.95, 91)
    best_t, best_f = 0.5, -1.0
    for t in grid:
        pred = p >= t
        tp = float(np.sum(pred & (y == 1)))
        fp = float(np.sum(pred & (y == 0)))
        fn = float(np.sum(~pred & (y == 1)))
        f = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        # prefer the lower threshold on ties (safety bias towards recall)
        if f > best_f + 1e-9:
            best_t, best_f = float(t), f
    return best_t


def _recall_threshold(p: np.ndarray, y: np.ndarray, target: float) -> float:
    pos = np.sort(p[y == 1])
    if pos.size == 0:
        return 0.05
    k = int(np.floor((1.0 - target) * pos.size))
    return float(max(0.02, pos[k] - 1e-6))


@dataclass
class SpeakerModel:
    labels: tuple[str, ...]
    features: FeatureUnion = field(default_factory=_features)
    clf: OneVsRestClassifier | None = None
    tau: np.ndarray | None = None
    tau_low: np.ndarray | None = None

    def fit(
        self,
        texts: Sequence[str],
        ysets: Sequence[Sequence[str]],
        val_texts: Sequence[str],
        val_ysets: Sequence[Sequence[str]],
        review_labels: frozenset[str],
        recall_target: float,
    ) -> "SpeakerModel":
        y = _binarize(ysets, self.labels)
        missing = [l for l, c in zip(self.labels, y.sum(axis=0)) if c == 0]
        if missing:
            raise ValueError(f"no training positives for labels: {missing}")
        x = self.features.fit_transform([normalize_for_model(t) for t in texts])
        self.clf = OneVsRestClassifier(
            LogisticRegression(C=8.0, solver="liblinear", max_iter=2000, random_state=0)
        )
        self.clf.fit(x, y)
        pv = self.predict_proba(val_texts)
        yv = _binarize(val_ysets, self.labels)
        self.tau = np.array([_best_f1_threshold(pv[:, j], yv[:, j]) for j in range(len(self.labels))])
        low = []
        for j, label in enumerate(self.labels):
            if label in review_labels:
                low.append(min(self.tau[j], _recall_threshold(pv[:, j], yv[:, j], recall_target)))
            else:
                low.append(self.tau[j])
        self.tau_low = np.array(low)
        return self

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, len(self.labels)), dtype=np.float64)
        assert self.clf is not None, "model not fitted"
        x = self.features.transform([normalize_for_model(t) for t in texts])
        return self.clf.predict_proba(x)


@dataclass
class IntentModel:
    agent: SpeakerModel
    customer: SpeakerModel
    version: str = "untrained"

    @classmethod
    def train(
        cls,
        agent_data: tuple[list[str], list[list[str]]],
        customer_data: tuple[list[str], list[list[str]]],
        agent_val: tuple[list[str], list[list[str]]],
        customer_val: tuple[list[str], list[list[str]]],
        review_labels: frozenset[str],
        recall_target: float,
    ) -> "IntentModel":
        a = SpeakerModel(AGENT_LABELS).fit(*agent_data, *agent_val, review_labels, recall_target)
        c = SpeakerModel(CUSTOMER_LABELS).fit(*customer_data, *customer_val, review_labels, recall_target)
        h = hashlib.sha256()
        for t in agent_data[0][:2000] + customer_data[0][:2000]:
            h.update(t.encode("utf-8"))
        model = cls(agent=a, customer=c)
        model.version = f"lr-ovr-{h.hexdigest()[:10]}"
        return model

    def for_speaker(self, speaker: str) -> SpeakerModel:
        return self.agent if speaker == "agent" else self.customer

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path: str | Path) -> "IntentModel":
        model = joblib.load(path)
        if not isinstance(model, IntentModel):
            raise TypeError(f"{path} does not contain an IntentModel")
        return model
