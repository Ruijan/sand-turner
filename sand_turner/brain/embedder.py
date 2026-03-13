"""Embedding pipeline with ChromaDB vector store for novelty detection.

Only embeddings are stored — never transcripts — for privacy.
"""

from __future__ import annotations

import uuid
from typing import Any

import chromadb
from sentence_transformers import SentenceTransformer


_MODEL_NAME = "all-MiniLM-L6-v2"
_EMBEDDING_DIM = 384  # all-MiniLM-L6-v2 output dimension


class Embedder:
    """Manages utterance/conversation embeddings and novelty scoring.

    Novelty score is based on cosine distance to the nearest stored
    embeddings.  An empty store (cold-start) returns 1.0 (fully novel)
    for every query.

    Parameters
    ----------
    collection_name:
        Name of the ChromaDB collection used for persistence.
    chroma_client:
        Optional pre-built ChromaDB client.  When *None* an in-memory
        ephemeral client is created (useful for tests and standalone use).
    model:
        Optional pre-loaded SentenceTransformer model.  When *None* the
        model is loaded from Hugging Face on first use.
    """

    def __init__(
        self,
        collection_name: str = "conversations",
        *,
        chroma_client: chromadb.Client | None = None,
        model: SentenceTransformer | None = None,
    ) -> None:
        self._model: SentenceTransformer | None = model
        self._model_name = _MODEL_NAME

        if chroma_client is None:
            chroma_client = chromadb.EphemeralClient()
        self._client = chroma_client

        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(self._model_name)
        return self._model

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def embed(self, text: str) -> list[float]:
        """Embed a single text string.

        Parameters
        ----------
        text:
            The utterance or document to embed.

        Returns
        -------
        list[float]
            A 384-dimensional embedding vector.
        """
        model = self._get_model()
        vector = model.encode(text, convert_to_numpy=True)
        return vector.tolist()

    def embed_conversation(self, transcript: list[dict[str, Any]]) -> list[float]:
        """Embed a full conversation transcript.

        The transcript is flattened into a single string by concatenating
        each turn's ``role`` and ``content`` fields, then embedded as one
        document.  This produces a single vector that represents the
        semantic centre of the whole conversation.

        Parameters
        ----------
        transcript:
            List of dicts with at minimum a ``content`` key.  An optional
            ``role`` key is included when present (e.g. ``"user"`` /
            ``"assistant"``).

        Returns
        -------
        list[float]
            A 384-dimensional embedding vector.
        """
        if not transcript:
            return self.embed("")

        parts: list[str] = []
        for turn in transcript:
            role = turn.get("role", "")
            content = turn.get("content", "")
            if role:
                parts.append(f"{role}: {content}")
            else:
                parts.append(content)

        combined = " ".join(parts)
        return self.embed(combined)

    def add_to_store(
        self,
        embedding: list[float],
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Store an embedding in the vector store.

        Parameters
        ----------
        embedding:
            The vector to store.
        metadata:
            Optional dict of scalar metadata attached to the record.

        Returns
        -------
        str
            The auto-generated ID for the stored record.
        """
        doc_id = str(uuid.uuid4())
        kwargs: dict[str, Any] = {
            "ids": [doc_id],
            "embeddings": [embedding],
        }
        if metadata:
            kwargs["metadatas"] = [metadata]
        self._collection.add(**kwargs)
        return doc_id

    def query_novelty(self, embedding: list[float], n_results: int = 5) -> float:
        """Return a novelty score for *embedding* against the stored collection.

        The score is the mean cosine distance to the *n_results* nearest
        neighbours, clipped to [0, 1].  When the store is empty the score
        is 1.0 (fully novel).

        Parameters
        ----------
        embedding:
            Query vector.
        n_results:
            Number of nearest neighbours to average over.  Capped at the
            current collection size.

        Returns
        -------
        float
            Novelty score in [0, 1].  0 = identical to known embeddings,
            1 = completely novel.
        """
        count = self._collection.count()
        if count == 0:
            return 1.0

        k = min(n_results, count)
        results = self._collection.query(
            query_embeddings=[embedding],
            n_results=k,
            include=["distances"],
        )

        distances: list[float] = results["distances"][0]
        if not distances:
            return 1.0

        # ChromaDB cosine space returns distances in [0, 2]; normalise to [0, 1].
        mean_dist = sum(distances) / len(distances)
        novelty = min(1.0, max(0.0, mean_dist / 2.0))
        return novelty

    # ------------------------------------------------------------------
    # Convenience properties
    # ------------------------------------------------------------------

    @property
    def store_size(self) -> int:
        """Number of embeddings currently in the vector store."""
        return self._collection.count()
