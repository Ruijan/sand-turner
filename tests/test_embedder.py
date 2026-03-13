"""Tests for sand_turner.brain.embedder.

sentence-transformers is mocked so tests run offline without downloading
any model weights.
"""

from __future__ import annotations

import uuid
from typing import Any
from unittest.mock import MagicMock, patch

import chromadb
import numpy as np

from sand_turner.brain.embedder import Embedder, _EMBEDDING_DIM


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_fake_model(dim: int = _EMBEDDING_DIM) -> MagicMock:
    """Return a mock SentenceTransformer whose encode() produces deterministic
    unit-norm vectors derived from the input text."""

    def _encode(text: str, **kwargs: Any) -> np.ndarray:
        # Seed the RNG from the text hash so identical text → identical vector.
        rng = np.random.default_rng(abs(hash(text)) % (2**31))
        v = rng.standard_normal(dim).astype(np.float32)
        v /= np.linalg.norm(v)  # unit-norm → cosine distance in [0, 2]
        return v

    model = MagicMock()
    model.encode.side_effect = _encode
    return model


def _make_embedder(dim: int = _EMBEDDING_DIM) -> Embedder:
    """Build an Embedder with an ephemeral ChromaDB and a mock model."""
    client = chromadb.EphemeralClient()
    model = _make_fake_model(dim)
    # Use unique collection name per call to avoid cross-test state leakage
    name = f"test_{uuid.uuid4().hex[:8]}"
    return Embedder(collection_name=name, chroma_client=client, model=model)


# ---------------------------------------------------------------------------
# embed()
# ---------------------------------------------------------------------------

class TestEmbed:
    def test_returns_list_of_floats(self) -> None:
        embedder = _make_embedder()
        result = embedder.embed("hello world")
        assert isinstance(result, list)
        assert all(isinstance(x, float) for x in result)

    def test_correct_dimension(self) -> None:
        embedder = _make_embedder()
        result = embedder.embed("hello world")
        assert len(result) == _EMBEDDING_DIM

    def test_same_text_same_vector(self) -> None:
        embedder = _make_embedder()
        v1 = embedder.embed("reproducible")
        v2 = embedder.embed("reproducible")
        assert v1 == v2

    def test_different_text_different_vector(self) -> None:
        embedder = _make_embedder()
        v1 = embedder.embed("apple")
        v2 = embedder.embed("orange")
        assert v1 != v2

    def test_empty_string(self) -> None:
        embedder = _make_embedder()
        result = embedder.embed("")
        assert len(result) == _EMBEDDING_DIM


# ---------------------------------------------------------------------------
# embed_conversation()
# ---------------------------------------------------------------------------

class TestEmbedConversation:
    def test_returns_correct_dimension(self) -> None:
        embedder = _make_embedder()
        transcript = [
            {"role": "user", "content": "What is the speed of light?"},
            {"role": "assistant", "content": "Approximately 3×10⁸ m/s."},
        ]
        result = embedder.embed_conversation(transcript)
        assert len(result) == _EMBEDDING_DIM

    def test_empty_transcript_returns_vector(self) -> None:
        embedder = _make_embedder()
        result = embedder.embed_conversation([])
        assert len(result) == _EMBEDDING_DIM

    def test_transcript_without_role_key(self) -> None:
        embedder = _make_embedder()
        transcript = [{"content": "no role here"}]
        result = embedder.embed_conversation(transcript)
        assert len(result) == _EMBEDDING_DIM

    def test_model_called_once(self) -> None:
        """embed_conversation should make a single encode() call."""
        embedder = _make_embedder()
        transcript = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
        ]
        embedder.embed_conversation(transcript)
        assert embedder._model.encode.call_count == 1

    def test_different_transcripts_different_vectors(self) -> None:
        embedder = _make_embedder()
        t1 = [{"role": "user", "content": "Tell me about quantum computing"}]
        t2 = [{"role": "user", "content": "What's the weather like today?"}]
        v1 = embedder.embed_conversation(t1)
        v2 = embedder.embed_conversation(t2)
        assert v1 != v2


# ---------------------------------------------------------------------------
# add_to_store()
# ---------------------------------------------------------------------------

class TestAddToStore:
    def test_returns_string_id(self) -> None:
        embedder = _make_embedder()
        v = embedder.embed("test")
        doc_id = embedder.add_to_store(v)
        assert isinstance(doc_id, str) and len(doc_id) > 0

    def test_store_size_increases(self) -> None:
        embedder = _make_embedder()
        assert embedder.store_size == 0
        embedder.add_to_store(embedder.embed("first"))
        assert embedder.store_size == 1
        embedder.add_to_store(embedder.embed("second"))
        assert embedder.store_size == 2

    def test_unique_ids_per_call(self) -> None:
        embedder = _make_embedder()
        v = embedder.embed("same text")
        id1 = embedder.add_to_store(v)
        id2 = embedder.add_to_store(v)
        assert id1 != id2

    def test_metadata_stored(self) -> None:
        """Metadata round-trip: add with metadata, verify via ChromaDB get."""
        embedder = _make_embedder()
        v = embedder.embed("metadata test")
        meta = {"source": "unit_test", "timestamp": 12345}
        doc_id = embedder.add_to_store(v, metadata=meta)

        record = embedder._collection.get(ids=[doc_id], include=["metadatas"])
        assert record["metadatas"][0]["source"] == "unit_test"
        assert record["metadatas"][0]["timestamp"] == 12345

    def test_add_without_metadata(self) -> None:
        embedder = _make_embedder()
        v = embedder.embed("no meta")
        doc_id = embedder.add_to_store(v)
        record = embedder._collection.get(ids=[doc_id], include=["metadatas"])
        # ChromaDB returns None for records added without metadata
        assert record["metadatas"][0] is None or record["metadatas"][0] == {}


# ---------------------------------------------------------------------------
# query_novelty()
# ---------------------------------------------------------------------------

class TestQueryNovelty:
    def test_cold_start_returns_one(self) -> None:
        """Empty store → fully novel."""
        embedder = _make_embedder()
        v = embedder.embed("anything")
        score = embedder.query_novelty(v)
        assert score == 1.0

    def test_score_in_range(self) -> None:
        embedder = _make_embedder()
        for text in ["alpha", "beta", "gamma", "delta", "epsilon"]:
            embedder.add_to_store(embedder.embed(text))
        score = embedder.query_novelty(embedder.embed("zeta"))
        assert 0.0 <= score <= 1.0

    def test_identical_embedding_low_novelty(self) -> None:
        """Storing a vector then querying with the exact same vector should
        yield near-zero novelty."""
        embedder = _make_embedder()
        v = embedder.embed("repeated phrase")
        embedder.add_to_store(v)
        score = embedder.query_novelty(v)
        assert score < 0.05  # cosine distance of identical vectors is 0

    def test_identical_stored_embedding_less_novel_than_orthogonal(self) -> None:
        """A vector identical to a stored one should score 0 novelty, while a
        vector orthogonal to all stored ones should score higher."""
        dim = _EMBEDDING_DIM
        client = chromadb.EphemeralClient()

        # Build a model that returns fixed vectors we control explicitly.
        basis = np.zeros(dim, dtype=np.float32)
        basis[0] = 1.0  # unit vector along first axis

        orthogonal = np.zeros(dim, dtype=np.float32)
        orthogonal[1] = 1.0  # unit vector along second axis — maximally far

        call_count = 0
        vectors = [basis, basis, orthogonal]

        def _controlled_encode(text: str, **kwargs: Any) -> np.ndarray:
            nonlocal call_count
            v = vectors[min(call_count, len(vectors) - 1)]
            call_count += 1
            return v

        model = MagicMock()
        model.encode.side_effect = _controlled_encode

        embedder = Embedder(collection_name="ortho", chroma_client=client, model=model)

        stored_v = embedder.embed("stored")        # returns basis (call 0)
        embedder.add_to_store(stored_v)

        same_v = embedder.embed("same as stored")  # returns basis (call 1)
        ortho_v = embedder.embed("orthogonal")     # returns orthogonal (call 2)

        same_score = embedder.query_novelty(same_v)
        ortho_score = embedder.query_novelty(ortho_v)

        assert same_score < 0.05        # identical → near-zero novelty
        assert ortho_score > same_score  # orthogonal → higher novelty

    def test_n_results_capped_at_store_size(self) -> None:
        """Querying with n_results > store size must not raise."""
        embedder = _make_embedder()
        embedder.add_to_store(embedder.embed("only one"))
        # Should not raise even though we request 10 neighbours from a store of 1
        score = embedder.query_novelty(embedder.embed("query"), n_results=10)
        assert 0.0 <= score <= 1.0

    def test_score_is_float(self) -> None:
        embedder = _make_embedder()
        v = embedder.embed("x")
        assert isinstance(embedder.query_novelty(v), float)


# ---------------------------------------------------------------------------
# Model lazy-loading
# ---------------------------------------------------------------------------

class TestModelLoading:
    def test_model_not_loaded_at_init(self) -> None:
        """The SentenceTransformer model should not be instantiated at __init__
        time when no model is passed in."""
        client = chromadb.EphemeralClient()
        with patch(
            "sand_turner.brain.embedder.SentenceTransformer"
        ) as mock_cls:
            embedder = Embedder(collection_name="lazy", chroma_client=client)
            mock_cls.assert_not_called()

    def test_model_loaded_on_first_embed(self) -> None:
        """SentenceTransformer should be instantiated exactly once on the first
        call to embed()."""
        client = chromadb.EphemeralClient()
        fake_model = _make_fake_model()

        with patch(
            "sand_turner.brain.embedder.SentenceTransformer",
            return_value=fake_model,
        ) as mock_cls:
            embedder = Embedder(collection_name="lazy2", chroma_client=client)
            embedder.embed("trigger load")
            mock_cls.assert_called_once_with("all-MiniLM-L6-v2")

    def test_model_loaded_only_once(self) -> None:
        """Calling embed() multiple times should not reload the model."""
        client = chromadb.EphemeralClient()
        fake_model = _make_fake_model()

        with patch(
            "sand_turner.brain.embedder.SentenceTransformer",
            return_value=fake_model,
        ) as mock_cls:
            embedder = Embedder(collection_name="lazy3", chroma_client=client)
            for _ in range(5):
                embedder.embed("repeated")
            mock_cls.assert_called_once()
