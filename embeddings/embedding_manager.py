"""
Embedding Generation Module
Supports multiple HuggingFace embedding models with different dimensions.
"""

import logging
import numpy as np
from typing import List, Optional

from config.config import EmbeddingConfig

logger = logging.getLogger(__name__)


class EmbeddingManager:
    """
    Manages embedding generation using HuggingFace sentence-transformers.

    Supported models (examples):
    - sentence-transformers/all-MiniLM-L6-v2  (384-dim, fast)
    - sentence-transformers/all-MiniLM-L12-v2 (384-dim, balanced)
    - sentence-transformers/all-mpnet-base-v2  (768-dim, high quality)
    - sentence-transformers/paraphrase-MiniLM-L6-v2 (384-dim)
    """

    def __init__(self, config: EmbeddingConfig):
        self.config = config
        self.model_name = config.model_name
        self.batch_size = config.batch_size
        self.normalize = config.normalize
        self.model = None

    def load_model(self):
        """Load the sentence-transformer model."""
        from sentence_transformers import SentenceTransformer

        logger.info(f"Loading embedding model: {self.model_name}")
        self.model = SentenceTransformer(self.model_name)
        # Update dimension from model
        test_embedding = self.model.encode(["test"], normalize_embeddings=self.normalize)
        actual_dim = test_embedding.shape[1]
        if actual_dim != self.config.embedding_dimension:
            logger.warning(
                f"Configured dimension ({self.config.embedding_dimension}) differs from "
                f"model dimension ({actual_dim}). Using model dimension."
            )
            self.config.embedding_dimension = actual_dim
        logger.info(
            f"Embedding model loaded. Dimension: {self.config.embedding_dimension}"
        )

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for a list of texts.

        Args:
            texts: List of text strings to embed.

        Returns:
            numpy array of shape (len(texts), embedding_dimension)
        """
        if self.model is None:
            self.load_model()

        logger.info(f"Generating embeddings for {len(texts)} texts...")
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,
            show_progress_bar=True,
        )
        logger.info(f"Embeddings generated. Shape: {embeddings.shape}")
        return np.array(embeddings)

    def embed_query(self, query: str) -> np.ndarray:
        """
        Generate embedding for a single query.

        Args:
            query: Query string.

        Returns:
            numpy array of shape (embedding_dimension,)
        """
        if self.model is None:
            self.load_model()

        embedding = self.model.encode(
            [query],
            normalize_embeddings=self.normalize,
        )
        return np.array(embedding[0])

    def get_dimension(self) -> int:
        """Return the embedding dimension."""
        if self.model is None:
            self.load_model()
        return self.config.embedding_dimension

    def get_model_info(self) -> dict:
        """Return information about the current embedding model."""
        return {
            "model_name": self.model_name,
            "dimension": self.config.embedding_dimension,
            "normalize": self.normalize,
            "batch_size": self.batch_size,
        }
