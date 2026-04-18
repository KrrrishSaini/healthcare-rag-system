"""
ChromaDB Vector Store Implementation
Persistent vector database using ChromaDB.
"""

import os
import logging
from typing import List, Dict, Tuple, Optional

import numpy as np

from .base_store import BaseVectorStore

logger = logging.getLogger(__name__)


class ChromaVectorStore(BaseVectorStore):
    """
    Vector store implementation using ChromaDB.
    Supports persistent storage and cosine/L2/IP distance metrics.
    """

    def __init__(
        self,
        collection_name: str = "documents",
        persist_directory: str = "./data/vectorstore_chroma",
        distance_metric: str = "cosine",
    ):
        import chromadb
        from chromadb.config import Settings

        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.distance_metric = distance_metric

        os.makedirs(persist_directory, exist_ok=True)

        # Use explicit persistent client to avoid ephemeral-client settings conflicts.
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False),
        )

        # Map distance metric names
        metric_map = {"cosine": "cosine", "l2": "l2", "ip": "ip"}
        self._chroma_metric = metric_map.get(distance_metric, "cosine")

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": self._chroma_metric},
        )
        logger.info(
            f"ChromaDB initialized: collection='{collection_name}', "
            f"metric='{self._chroma_metric}', persist='{persist_directory}'"
        )

    def add_documents(
        self,
        texts: List[str],
        embeddings: np.ndarray,
        metadatas: Optional[List[Dict]] = None,
        ids: Optional[List[str]] = None,
    ) -> None:
        """Add documents with embeddings to ChromaDB."""
        if ids is None:
            ids = [f"doc_{i}" for i in range(len(texts))]

        if metadatas is None:
            metadatas = [{"index": i} for i in range(len(texts))]

        # ChromaDB expects lists, not numpy arrays
        embedding_list = embeddings.tolist()

        # Add in batches to avoid memory issues
        batch_size = 500
        for i in range(0, len(texts), batch_size):
            end = min(i + batch_size, len(texts))
            self.collection.add(
                documents=texts[i:end],
                embeddings=embedding_list[i:end],
                metadatas=metadatas[i:end],
                ids=ids[i:end],
            )

        logger.info(f"Added {len(texts)} documents to ChromaDB collection '{self.collection_name}'")

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
    ) -> List[Tuple[str, float, Dict]]:
        """Search for similar documents in ChromaDB."""
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_k, self.count()),
            include=["documents", "distances", "metadatas"],
        )

        search_results = []
        if results and results["documents"]:
            for doc, dist, meta in zip(
                results["documents"][0],
                results["distances"][0],
                results["metadatas"][0],
            ):
                # Convert distance to similarity score
                if self.distance_metric == "cosine":
                    score = 1 - dist  # Cosine distance to similarity
                else:
                    score = 1 / (1 + dist)  # L2 distance to similarity
                search_results.append((doc, score, meta))

        return search_results

    def delete_collection(self) -> None:
        """Delete the entire collection."""
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": self._chroma_metric},
        )
        logger.info(f"Deleted ChromaDB collection '{self.collection_name}'")

    def count(self) -> int:
        """Return number of documents in the collection."""
        return self.collection.count()

    def get_store_info(self) -> Dict:
        """Return ChromaDB store information."""
        return {
            "type": "ChromaDB",
            "collection_name": self.collection_name,
            "document_count": self.count(),
            "distance_metric": self.distance_metric,
            "persist_directory": self.persist_directory,
        }
