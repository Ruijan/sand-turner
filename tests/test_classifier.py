"""Tests for sand_turner.brain.classifier.

All tests use synthetic data — no sentence-transformers model is loaded.
The Embedder is mocked wherever needed.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from sand_turner.brain.classifier import (
    InterestnessClassifier,
    _EMBEDDING_DIM,
    _SCORE_MAX,
    _SCORE_MIN,
    _normalise_transcript,
    benchmark_against_llm,
)


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


def _make_embeddings(
    n: int = 50,
    dim: int = _EMBEDDING_DIM,
    seed: int = 0,
) -> np.ndarray:
    """Generate *n* random unit-norm embeddings of dimension *dim*."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, dim)).astype(np.float64)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / norms


def _make_scores(n: int = 50, seed: int = 1) -> np.ndarray:
    """Generate *n* random scores in [0, 100]."""
    rng = np.random.default_rng(seed)
    return rng.uniform(0, 100, size=n)


def _trained_classifier(n: int = 60, seed: int = 42) -> InterestnessClassifier:
    """Return a classifier already trained on synthetic data."""
    X = _make_embeddings(n=n, seed=seed)
    y = _make_scores(n=n, seed=seed + 1)
    clf = InterestnessClassifier()
    clf.train(X.tolist(), y.tolist())
    return clf


def _mock_embedder(dim: int = _EMBEDDING_DIM, seed: int = 7) -> MagicMock:
    """Return a mock Embedder whose embed_conversation() yields unit-norm vectors."""
    rng = np.random.default_rng(seed)

    def _embed(transcript: list[dict[str, Any]]) -> list[float]:
        v = rng.standard_normal(dim)
        v /= np.linalg.norm(v)
        return v.tolist()

    mock = MagicMock()
    mock.embed_conversation.side_effect = _embed
    return mock


# ---------------------------------------------------------------------------
# InterestnessClassifier.train()
# ---------------------------------------------------------------------------


class TestTrain:
    def test_train_succeeds_with_valid_data(self) -> None:
        clf = InterestnessClassifier()
        X = _make_embeddings(n=20)
        y = _make_scores(n=20)
        clf.train(X.tolist(), y.tolist())
        assert clf._is_trained is True

    def test_train_accepts_numpy_arrays(self) -> None:
        clf = InterestnessClassifier()
        X = _make_embeddings(n=10)
        y = _make_scores(n=10)
        clf.train(X, y)
        assert clf._is_trained is True

    def test_train_raises_on_mismatched_lengths(self) -> None:
        clf = InterestnessClassifier()
        X = _make_embeddings(n=10)
        y = _make_scores(n=5)
        with pytest.raises(ValueError, match="same length"):
            clf.train(X, y)

    def test_train_raises_on_1d_embeddings(self) -> None:
        clf = InterestnessClassifier()
        x_1d = _make_embeddings(n=1).flatten()
        y = np.array([50.0])
        with pytest.raises(ValueError, match="2-D"):
            clf.train(x_1d, y)

    def test_train_raises_on_fewer_than_two_samples(self) -> None:
        clf = InterestnessClassifier()
        X = _make_embeddings(n=1)
        y = np.array([50.0])
        with pytest.raises(ValueError, match="at least 2"):
            clf.train(X, y)

    def test_scores_are_clipped_to_valid_range(self) -> None:
        """Training with out-of-range scores should not raise."""
        clf = InterestnessClassifier()
        X = _make_embeddings(n=10)
        y = np.array([-10.0, 110.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0])
        clf.train(X, y)  # must not raise
        assert clf._is_trained is True


# ---------------------------------------------------------------------------
# InterestnessClassifier.predict()
# ---------------------------------------------------------------------------


class TestPredict:
    def test_predict_returns_float(self) -> None:
        clf = _trained_classifier()
        x = _make_embeddings(n=1)[0].tolist()
        result = clf.predict(x)
        assert isinstance(result, float)

    def test_predict_in_valid_range(self) -> None:
        clf = _trained_classifier()
        for _ in range(20):
            x = _make_embeddings(n=1, seed=np.random.randint(0, 9999))[0]
            score = clf.predict(x.tolist())
            assert _SCORE_MIN <= score <= _SCORE_MAX

    def test_predict_raises_when_untrained(self) -> None:
        clf = InterestnessClassifier()
        x = _make_embeddings(n=1)[0].tolist()
        with pytest.raises(RuntimeError, match="not trained"):
            clf.predict(x)

    def test_predict_accepts_numpy_array(self) -> None:
        clf = _trained_classifier()
        x = _make_embeddings(n=1)[0]
        result = clf.predict(x)
        assert isinstance(result, float)

    def test_predict_deterministic(self) -> None:
        clf = _trained_classifier()
        x = _make_embeddings(n=1)[0].tolist()
        assert clf.predict(x) == clf.predict(x)

    def test_different_embeddings_can_differ(self) -> None:
        """Train on data with clear structure so predictions differ."""
        dim = _EMBEDDING_DIM
        n = 40
        rng = np.random.default_rng(0)
        X = rng.standard_normal((n, dim))
        # First half → low scores, second half → high scores
        y = np.array([10.0] * (n // 2) + [90.0] * (n // 2))
        clf = InterestnessClassifier()
        clf.train(X, y)

        low_score = clf.predict(X[0].tolist())
        high_score = clf.predict(X[-1].tolist())
        # The model should learn the split — predictions should differ
        assert low_score != high_score


# ---------------------------------------------------------------------------
# InterestnessClassifier.evaluate()
# ---------------------------------------------------------------------------


class TestEvaluate:
    def test_evaluate_returns_required_keys(self) -> None:
        clf = _trained_classifier(n=60)
        X = _make_embeddings(n=20, seed=99)
        y = _make_scores(n=20, seed=100)
        metrics = clf.evaluate(X.tolist(), y.tolist())
        assert "mae" in metrics
        assert "r2" in metrics
        assert "correlation" in metrics

    def test_mae_is_non_negative(self) -> None:
        clf = _trained_classifier(n=60)
        X = _make_embeddings(n=20, seed=11)
        y = _make_scores(n=20, seed=12)
        metrics = clf.evaluate(X, y)
        assert metrics["mae"] >= 0.0

    def test_evaluate_raises_when_untrained(self) -> None:
        clf = InterestnessClassifier()
        X = _make_embeddings(n=5)
        y = _make_scores(n=5)
        with pytest.raises(RuntimeError, match="not trained"):
            clf.evaluate(X, y)

    def test_perfect_fit_has_low_mae(self) -> None:
        """Training and evaluating on the same data should yield near-zero MAE."""
        n = 50
        X = _make_embeddings(n=n, seed=5)
        y = _make_scores(n=n, seed=6)
        clf = InterestnessClassifier()
        clf.train(X, y)
        metrics = clf.evaluate(X, y)
        # GBR typically overfits on training data — MAE should be very small
        assert metrics["mae"] < 5.0

    def test_correlation_within_minus_one_to_one(self) -> None:
        clf = _trained_classifier(n=60)
        X = _make_embeddings(n=20, seed=20)
        y = _make_scores(n=20, seed=21)
        metrics = clf.evaluate(X, y)
        assert -1.0 <= metrics["correlation"] <= 1.0

    def test_r2_can_be_negative_on_bad_holdout(self) -> None:
        """R² < 0 is valid when predictions are worse than the mean baseline."""
        # Train on one distribution, evaluate on completely different distribution
        X_train = _make_embeddings(n=40, seed=0)
        y_train = np.full(40, 50.0)  # all same score — flat model
        clf = InterestnessClassifier()
        clf.train(X_train, y_train)

        X_test = _make_embeddings(n=20, seed=99)
        y_test = _make_scores(n=20, seed=88)  # varied scores
        metrics = clf.evaluate(X_test, y_test)
        # Just check the key exists and is a float; value may be negative
        assert isinstance(metrics["r2"], float)


# ---------------------------------------------------------------------------
# InterestnessClassifier.save() / load()
# ---------------------------------------------------------------------------


class TestSaveLoad:
    def test_save_creates_file(self, tmp_path: Path) -> None:
        clf = _trained_classifier()
        dest = tmp_path / "model.joblib"
        clf.save(dest)
        assert dest.exists()

    def test_save_creates_parent_directories(self, tmp_path: Path) -> None:
        clf = _trained_classifier()
        dest = tmp_path / "deep" / "nested" / "model.joblib"
        clf.save(dest)
        assert dest.exists()

    def test_load_returns_classifier_instance(self, tmp_path: Path) -> None:
        clf = _trained_classifier()
        dest = tmp_path / "model.joblib"
        clf.save(dest)
        clf2 = InterestnessClassifier.load(dest)
        assert isinstance(clf2, InterestnessClassifier)

    def test_loaded_classifier_is_trained(self, tmp_path: Path) -> None:
        clf = _trained_classifier()
        dest = tmp_path / "model.joblib"
        clf.save(dest)
        clf2 = InterestnessClassifier.load(dest)
        assert clf2._is_trained is True

    def test_loaded_classifier_predictions_match(self, tmp_path: Path) -> None:
        clf = _trained_classifier()
        x = _make_embeddings(n=1, seed=7)[0].tolist()
        original_score = clf.predict(x)

        dest = tmp_path / "model.joblib"
        clf.save(dest)
        clf2 = InterestnessClassifier.load(dest)

        assert clf2.predict(x) == pytest.approx(original_score)

    def test_load_raises_on_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            InterestnessClassifier.load(tmp_path / "nonexistent.joblib")

    def test_save_raises_when_untrained(self, tmp_path: Path) -> None:
        clf = InterestnessClassifier()
        with pytest.raises(RuntimeError, match="untrained"):
            clf.save(tmp_path / "model.joblib")


# ---------------------------------------------------------------------------
# Inference latency
# ---------------------------------------------------------------------------


class TestInferenceLatency:
    def test_single_prediction_under_100ms(self) -> None:
        """Each predict() call must complete in < 100 ms."""
        clf = _trained_classifier(n=100)
        x = _make_embeddings(n=1, seed=42)[0].tolist()

        N = 20
        latencies: list[float] = []
        for _ in range(N):
            t0 = time.perf_counter()
            clf.predict(x)
            latencies.append((time.perf_counter() - t0) * 1000)

        mean_ms = float(np.mean(latencies))
        max_ms = float(np.max(latencies))
        assert mean_ms < 100.0, f"Mean latency {mean_ms:.2f} ms exceeds 100 ms"
        assert max_ms < 100.0, f"Max latency {max_ms:.2f} ms exceeds 100 ms"

    def test_batch_100_predictions_total_under_1000ms(self) -> None:
        """100 consecutive predict() calls should complete well under 1 second."""
        clf = _trained_classifier(n=100)
        embeddings = _make_embeddings(n=100, seed=99)

        t0 = time.perf_counter()
        for emb in embeddings:
            clf.predict(emb.tolist())
        total_ms = (time.perf_counter() - t0) * 1000

        assert total_ms < 1000.0, f"100 predictions took {total_ms:.1f} ms"


# ---------------------------------------------------------------------------
# benchmark_against_llm()
# ---------------------------------------------------------------------------


class TestBenchmarkAgainstLlm:
    def _write_benchmark(self, tmp_path: Path, n: int = 10) -> Path:
        records = [
            {
                "id": f"bench_{i:03d}",
                "transcript": [
                    {"speaker": "A", "text": f"Message {i} from A"},
                    {"speaker": "B", "text": f"Reply {i} from B"},
                ],
                "expected_score": int(10 + i * 7),
            }
            for i in range(n)
        ]
        path = tmp_path / "conversations.json"
        path.write_text(json.dumps(records), encoding="utf-8")
        return path

    def test_returns_required_keys(self, tmp_path: Path) -> None:
        clf = _trained_classifier()
        embedder = _mock_embedder()
        bench_path = self._write_benchmark(tmp_path)
        metrics = benchmark_against_llm(bench_path, embedder, clf)
        for key in ("n_samples", "mae", "r2", "correlation", "mean_latency_ms"):
            assert key in metrics, f"Missing key: {key}"

    def test_n_samples_matches_file(self, tmp_path: Path) -> None:
        clf = _trained_classifier()
        embedder = _mock_embedder()
        bench_path = self._write_benchmark(tmp_path, n=8)
        metrics = benchmark_against_llm(bench_path, embedder, clf)
        assert metrics["n_samples"] == 8.0

    def test_mean_latency_is_positive(self, tmp_path: Path) -> None:
        clf = _trained_classifier()
        embedder = _mock_embedder()
        bench_path = self._write_benchmark(tmp_path)
        metrics = benchmark_against_llm(bench_path, embedder, clf)
        assert metrics["mean_latency_ms"] > 0.0

    def test_mean_latency_under_100ms(self, tmp_path: Path) -> None:
        clf = _trained_classifier()
        embedder = _mock_embedder()
        bench_path = self._write_benchmark(tmp_path, n=20)
        metrics = benchmark_against_llm(bench_path, embedder, clf)
        assert metrics["mean_latency_ms"] < 100.0

    def test_raises_on_empty_benchmark(self, tmp_path: Path) -> None:
        clf = _trained_classifier()
        embedder = _mock_embedder()
        path = tmp_path / "empty.json"
        path.write_text("[]", encoding="utf-8")
        with pytest.raises(ValueError, match="empty"):
            benchmark_against_llm(path, embedder, clf)

    def test_embedder_called_for_each_conversation(self, tmp_path: Path) -> None:
        clf = _trained_classifier()
        embedder = _mock_embedder()
        bench_path = self._write_benchmark(tmp_path, n=5)
        benchmark_against_llm(bench_path, embedder, clf)
        assert embedder.embed_conversation.call_count == 5

    def test_transcripts_converted_from_speaker_text_format(self, tmp_path: Path) -> None:
        """benchmark_against_llm must convert speaker/text → role/content."""
        clf = _trained_classifier()

        captured: list[list[dict]] = []

        def _capture_embed(transcript):
            captured.append(transcript)
            rng = np.random.default_rng(len(captured))
            v = rng.standard_normal(_EMBEDDING_DIM)
            v /= np.linalg.norm(v)
            return v.tolist()

        mock_emb = MagicMock()
        mock_emb.embed_conversation.side_effect = _capture_embed

        bench_path = self._write_benchmark(tmp_path, n=2)
        benchmark_against_llm(bench_path, mock_emb, clf)

        for normalised in captured:
            for turn in normalised:
                assert "role" in turn, "Expected 'role' key after normalisation"
                assert "content" in turn, "Expected 'content' key after normalisation"


# ---------------------------------------------------------------------------
# _normalise_transcript() helper
# ---------------------------------------------------------------------------


class TestNormaliseTranscript:
    def test_converts_speaker_text_to_role_content(self) -> None:
        turns = [{"speaker": "Alice", "text": "Hello"}, {"speaker": "Bob", "text": "Hi"}]
        result = _normalise_transcript(turns)
        assert result[0] == {"role": "Alice", "content": "Hello"}
        assert result[1] == {"role": "Bob", "content": "Hi"}

    def test_passes_through_role_content_unchanged(self) -> None:
        turns = [{"role": "user", "content": "test"}]
        result = _normalise_transcript(turns)
        assert result == turns

    def test_empty_transcript(self) -> None:
        assert _normalise_transcript([]) == []

    def test_missing_speaker_key_uses_empty_string(self) -> None:
        turns = [{"text": "no speaker"}]
        result = _normalise_transcript(turns)
        assert result[0]["role"] == ""
        assert result[0]["content"] == "no speaker"
