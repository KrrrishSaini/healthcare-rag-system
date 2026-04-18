"""
Base Vector Store Interface
Abstract base class for all vector store implementations.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Tuple, Optional

import numpy as np


class BaseVectorStore(ABC):
    """Abstract base class for vector database implementations."""

    @abstractmethod
    def add_documents(
        self,
        texts: List[str],
        embeddings: np.ndarray,
        metadatas: Optional[List[Dict]] = None,
        ids: Optional[List[str]] = None,
    ) -> None:
        """Add documents with their embeddings to the store."""
        pass

    @abstractmethod
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
    ) -> List[Tuple[str, float, Dict]]:
        """
        Search for similar documents.

        Returns:
            List of (text, score, metadata) tuples sorted by relevance.
        """
        pass

    @abstractmethod
    def delete_collection(self) -> None:
        """Delete all documents in the collection."""
        pass

    @abstractmethod
    def count(self) -> int:
        """Return the number of documents in the store."""
        pass

    @abstractmethod
    def get_store_info(self) -> Dict:
        """Return information about the vector store."""
        pass
