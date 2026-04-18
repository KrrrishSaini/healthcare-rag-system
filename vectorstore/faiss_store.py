"""
FAISS Vector Store Implementation
High-performance vector similarity search using Facebook AI Similarity Search.
"""

import os
import json
import logging
import pickle
from typing import List, Dict, Tuple, Optional

import numpy as np

from .base_store import BaseVectorStore

logger = logging.getLogger(__name__)


class FAISSVectorStore(BaseVectorStore):
    """
    Vector store implementation using FAISS.
    Supports L2, inner product, and cosine similarity (via normalization).
    """

    def __init__(
        self,
        collection_name: str = "documents",
        persist_directory: str = "./data/vectorstore_faiss",
        distance_metric: str = "cosine",
    ):
        import faiss

        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.distance_metric = distance_metric
        self.faiss = faiss

        os.makedirs(persist_directory, exist_ok=True)

        self.index = None
        self.documents: List[str] = []
        self.metadatas: List[Dict] = []
        self.ids: List[str] = []
        self._dimension = None

        # Try to load existing index
        self._load_if_exists()

        logger.info(
            f"FAISS initialized: collection='{collection_name}', "
            f"metric='{distance_metric}', persist='{persist_directory}'"
        )

    def _create_index(self, dimension: int):
        """Create a FAISS index based on the distance metric."""
        self._dimension = dimension
        if self.distance_metric == "cosine":
            # For cosine similarity, normalize vectors and use inner product
            self.index = self.faiss.IndexFlatIP(dimension)
        elif self.distance_metric == "l2":
            self.index = self.faiss.IndexFlatL2(dimension)
        elif self.distance_metric == "ip":
            self.index = self.faiss.IndexFlatIP(dimension)
        else:
            self.index = self.faiss.IndexFlatL2(dimension)

    def _normalize(self, vectors: np.ndarray) -> np.ndarray:
        """L2-normalize vectors for cosine similarity."""
        if self.distance_metric == "cosine":
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1, norms)
            return vectors / norms
        return vectors

    def add_documents(
        self,
        texts: List[str],
        embeddings: np.ndarray,
        metadatas: Optional[List[Dict]] = None,
        ids: Optional[List[str]] = None,
    ) -> None:
        """Add documents with embeddings to FAISS index."""
        if ids is None:
            ids = [f"doc_{len(self.documents) + i}" for i in range(len(texts))]

        if metadatas is None:
            metadatas = [{"index": i} for i in range(len(texts))]

        # Create index if needed
        if self.index is None:
            self._create_index(embeddings.shape[1])

        # Normalize if using cosine similarity
        vectors = self._normalize(embeddings.astype(np.float32))

        # Add to FAISS index
        self.index.add(vectors)

        # Store document texts and metadata
        self.documents.extend(texts)
        self.metadatas.extend(metadatas)
        self.ids.extend(ids)

        # Persist to disk
        self._save()

        logger.info(f"Added {len(texts)} documents to FAISS index '{self.collection_name}'")

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
    ) -> List[Tuple[str, float, Dict]]:
        """Search for similar documents in FAISS index."""
        if self.index is None or self.index.ntotal == 0:
            logger.warning("FAISS index is empty")
            return []

        # Prepare query vector
        query_vector = query_embedding.reshape(1, -1).astype(np.float32)
        query_vector = self._normalize(query_vector)

        # Search
        k = min(top_k, self.index.ntotal)
        distances, indices = self.index.search(query_vector, k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue
            # Convert distance to similarity score
            if self.distance_metric in ("cosine", "ip"):
                score = float(dist)  # Inner product is already similarity
            else:
                score = 1 / (1 + float(dist))  # L2 to similarity

            results.append((
                self.documents[idx],
                score,
                self.metadatas[idx],
            ))

        return results

    def delete_collection(self) -> None:
        """Delete the entire index and stored data."""
        self.index = None
        self.documents = []
        self.metadatas = []
        self.ids = []
        self._dimension = None

        # Remove persisted files
        for filename in ["index.faiss", "documents.pkl", "metadata.json"]:
            filepath = os.path.join(self.persist_directory, filename)
            if os.path.exists(filepath):
                os.remove(filepath)

        logger.info(f"Deleted FAISS collection '{self.collection_name}'")

    def count(self) -> int:
        """Return number of documents in the index."""
        if self.index is None:
            return 0
        return self.index.ntotal

    def get_store_info(self) -> Dict:
        """Return FAISS store information."""
        return {
            "type": "FAISS",
            "collection_name": self.collection_name,
            "document_count": self.count(),
            "distance_metric": self.distance_metric,
            "dimension": self._dimension,
            "persist_directory": self.persist_directory,
        }

    def _save(self):
        """Persist FAISS index and metadata to disk."""
        if self.index is not None:
            index_path = os.path.join(self.persist_directory, "index.faiss")
            self.faiss.write_index(self.index, index_path)

        docs_path = os.path.join(self.persist_directory, "documents.pkl")
        with open(docs_path, "wb") as f:
            pickle.dump({
                "documents": self.documents,
                "metadatas": self.metadatas,
                "ids": self.ids,
                "dimension": self._dimension,
            }, f)

    def _load_if_exists(self):
        """Load existing FAISS index from disk if available."""
        index_path = os.path.join(self.persist_directory, "index.faiss")
        docs_path = os.path.join(self.persist_directory, "documents.pkl")

        if os.path.exists(index_path) and os.path.exists(docs_path):
            try:
                self.index = self.faiss.read_index(index_path)
                with open(docs_path, "rb") as f:
                    data = pickle.load(f)
                self.documents = data["documents"]
                self.metadatas = data["metadatas"]
                self.ids = data["ids"]
                self._dimension = data.get("dimension")
                logger.info(f"Loaded existing FAISS index with {self.count()} documents")
            except Exception as e:
                logger.warning(f"Failed to load existing FAISS index: {e}")
