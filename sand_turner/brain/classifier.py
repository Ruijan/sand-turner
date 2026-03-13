"""Fast interestingness classifier for conversation embeddings.

This module provides a small, distilled classifier that replaces the LLM
scorer at inference time.  It takes 384-dimensional conversation embeddings
(produced by :class:`~sand_turner.brain.embedder.Embedder`) and outputs an
interestingness score in [0, 100].

Typical usage::

    from sand_turner.brain.classifier import InterestnessClassifier

    clf = InterestnessClassifier()
    clf.train(embeddings, scores)
    score = clf.predict(embedding)          # float, < 1 ms
    clf.save("models/classifier.joblib")

    # Later:
    clf2 = InterestnessClassifier.load("models/classifier.joblib")
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from scipy.stats import pearsonr
import joblib

if TYPE_CHECKING:
    from sand_turner.brain.embedder import Embedder


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_EMBEDDING_DIM = 384
_SCORE_MIN = 0.0
_SCORE_MAX = 100.0

# Default model hyper-parameters — balanced for speed vs. accuracy on the
# small datasets typical in early Sand-Turner deployment.
_DEFAULT_MODEL_PARAMS: dict[str, Any] = {
    "n_estimators": 100,
    "max_depth": 4,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "random_state": 42,
}


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------


class InterestnessClassifier:
    """Predict an interestingness score from a 384-dim conversation embedding.

    The underlying model is a :class:`sklearn.ensemble.GradientBoostingRegressor`
    which offers a good trade-off between accuracy and inference speed (sub-ms
    latency once trained).

    Parameters
    ----------
    model_params:
        Keyword arguments forwarded to :class:`GradientBoostingRegressor`.
        Defaults to :data:`_DEFAULT_MODEL_PARAMS`.
    """

    def __init__(self, model_params: dict[str, Any] | None = None) -> None:
        params = model_params if model_params is not None else _DEFAULT_MODEL_PARAMS
        self._model = GradientBoostingRegressor(**params)
        self._is_trained = False

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(
        self,
        embeddings: list[list[float]] | np.ndarray,
        scores: list[float] | np.ndarray,
    ) -> None:
        """Fit the classifier on labeled data.

        Parameters
        ----------
        embeddings:
            2-D array of shape ``(n_samples, embedding_dim)``.  Each row is
            a 384-dimensional vector produced by
            :meth:`~sand_turner.brain.embedder.Embedder.embed_conversation`.
        scores:
            1-D array of interestingness scores in [0, 100], one per sample.

        Raises
        ------
        ValueError
            If ``embeddings`` and ``scores`` have mismatched lengths, or if
            fewer than 2 samples are provided.
        """
        X = np.asarray(embeddings, dtype=np.float64)
        y = np.asarray(scores, dtype=np.float64)

        if X.ndim != 2:
            raise ValueError(
                f"embeddings must be a 2-D array, got shape {X.shape}"
            )
        if len(X) != len(y):
            raise ValueError(
                f"embeddings and scores must have the same length "
                f"(got {len(X)} vs {len(y)})"
            )
        if len(X) < 2:
            raise ValueError("Need at least 2 samples to train.")

        # Clip scores to valid range before fitting.
        y = np.clip(y, _SCORE_MIN, _SCORE_MAX)

        self._model.fit(X, y)
        self._is_trained = True

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(self, embedding: list[float] | np.ndarray) -> float:
        """Predict the interestingness score for a single conversation embedding.

        Parameters
        ----------
        embedding:
            A 1-D vector of length 384.

        Returns
        -------
        float
            Predicted score in [0, 100].

        Raises
        ------
        RuntimeError
            If the classifier has not been trained yet.
        """
        if not self._is_trained:
            raise RuntimeError(
                "Classifier is not trained. Call train() or load() first."
            )
        x = np.asarray(embedding, dtype=np.float64).reshape(1, -1)
        raw = float(self._model.predict(x)[0])
        return float(np.clip(raw, _SCORE_MIN, _SCORE_MAX))

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(
        self,
        embeddings: list[list[float]] | np.ndarray,
        scores: list[float] | np.ndarray,
    ) -> dict[str, float]:
        """Evaluate the classifier on a held-out set.

        Parameters
        ----------
        embeddings:
            2-D array of shape ``(n_samples, embedding_dim)``.
        scores:
            Ground-truth interestingness scores.

        Returns
        -------
        dict
            Keys: ``"mae"``, ``"r2"``, ``"correlation"`` (Pearson r).
        """
        if not self._is_trained:
            raise RuntimeError(
                "Classifier is not trained. Call train() or load() first."
            )
        X = np.asarray(embeddings, dtype=np.float64)
        y_true = np.asarray(scores, dtype=np.float64)
        y_pred = self._model.predict(X)
        y_pred = np.clip(y_pred, _SCORE_MIN, _SCORE_MAX)

        mae = float(mean_absolute_error(y_true, y_pred))
        r2 = float(r2_score(y_true, y_pred))

        if len(y_true) >= 2:
            corr, _ = pearsonr(y_true, y_pred)
            correlation = float(corr)
        else:
            correlation = float("nan")

        return {"mae": mae, "r2": r2, "correlation": correlation}

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Persist the trained classifier to disk.

        Parameters
        ----------
        path:
            Destination file path (e.g. ``"models/classifier.joblib"``).
            Parent directories are created automatically.

        Raises
        ------
        RuntimeError
            If the classifier has not been trained yet.
        """
        if not self._is_trained:
            raise RuntimeError(
                "Cannot save an untrained classifier. Call train() first."
            )
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self._model, "is_trained": self._is_trained}, dest)

    @classmethod
    def load(cls, path: str | Path) -> "InterestnessClassifier":
        """Load a previously saved classifier from disk.

        Parameters
        ----------
        path:
            Path to a ``.joblib`` file produced by :meth:`save`.

        Returns
        -------
        InterestnessClassifier
            A fully trained, ready-to-use classifier instance.

        Raises
        ------
        FileNotFoundError
            If *path* does not exist.
        """
        src = Path(path)
        if not src.exists():
            raise FileNotFoundError(f"No classifier found at {src}")
        data = joblib.load(src)
        instance = cls.__new__(cls)
        instance._model = data["model"]
        instance._is_trained = data["is_trained"]
        return instance


# ---------------------------------------------------------------------------
# Benchmark helper
# ---------------------------------------------------------------------------


def benchmark_against_llm(
    benchmark_path: str | Path,
    embedder: "Embedder",
    scorer: "InterestnessClassifier",
) -> dict[str, float]:
    """Compare classifier predictions against LLM-generated ground-truth scores.

    Loads the benchmark dataset, embeds each conversation transcript using
    *embedder*, runs *scorer* on each embedding, and computes agreement
    metrics.

    Parameters
    ----------
    benchmark_path:
        Path to a JSON file containing a list of objects with:

        * ``transcript`` — list of ``{"speaker": str, "text": str}`` dicts,
        * ``expected_score`` — integer in [0, 100].

    embedder:
        An :class:`~sand_turner.brain.embedder.Embedder` instance (or any
        object with an ``embed_conversation`` method accepting a list of dicts
        and returning a ``list[float]``).
    scorer:
        A trained :class:`InterestnessClassifier`.

    Returns
    -------
    dict
        Keys:

        * ``"n_samples"`` — number of conversations evaluated,
        * ``"mae"`` — mean absolute error vs expected scores,
        * ``"r2"`` — R² coefficient of determination,
        * ``"correlation"`` — Pearson correlation coefficient,
        * ``"mean_latency_ms"`` — average predict() latency in milliseconds.

    Raises
    ------
    ValueError
        If the benchmark file is empty or malformed.
    """
    path = Path(benchmark_path)
    with path.open(encoding="utf-8") as fh:
        records = json.load(fh)

    if not records:
        raise ValueError(f"Benchmark file is empty: {path}")

    embeddings: list[list[float]] = []
    expected_scores: list[float] = []
    latencies: list[float] = []

    for record in records:
        transcript = record["transcript"]
        # Support both {"role","content"} and {"speaker","text"} formats.
        normalised = _normalise_transcript(transcript)
        embedding = embedder.embed_conversation(normalised)
        embeddings.append(embedding)
        expected_scores.append(float(record["expected_score"]))

    # Measure inference latency
    for emb in embeddings:
        t0 = time.perf_counter()
        scorer.predict(emb)
        latencies.append((time.perf_counter() - t0) * 1000)  # ms

    metrics = scorer.evaluate(embeddings, expected_scores)
    metrics["n_samples"] = float(len(records))
    metrics["mean_latency_ms"] = float(np.mean(latencies))
    return metrics


def _normalise_transcript(
    transcript: list[dict[str, str]],
) -> list[dict[str, str]]:
    """Convert ``{"speaker","text"}`` dicts to ``{"role","content"}`` format.

    The Embedder expects ``role``/``content`` keys.  The benchmark data uses
    ``speaker``/``text`` keys.  This helper bridges the two conventions without
    modifying source data.
    """
    normalised = []
    for turn in transcript:
        if "content" in turn:
            # Already in the expected format.
            normalised.append(turn)
        else:
            normalised.append({
                "role": turn.get("speaker", ""),
                "content": turn.get("text", ""),
            })
    return normalised
