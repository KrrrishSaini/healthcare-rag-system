"""
Retrieval Module
Implements semantic search and ranking over the vector store.
"""

import logging
from typing import List, Dict, Tuple, Optional

import numpy as np

from config.config import RetrieverConfig
from embeddings.embedding_manager import EmbeddingManager
from vectorstore.base_store import BaseVectorStore

logger = logging.getLogger(__name__)


class Retriever:
    """
    Retrieves relevant document chunks for a given query.
    Supports similarity search, MMR (Maximal Marginal Relevance), and reranking.
    """

    def __init__(
        self,
        config: RetrieverConfig,
        embedding_manager: EmbeddingManager,
        vector_store: BaseVectorStore,
    ):
        self.config = config
        self.embedding_manager = embedding_manager
        self.vector_store = vector_store

    def retrieve(self, query: str) -> List[Dict]:
        """
        Retrieve relevant chunks for a query.

        Args:
            query: User's question/query string.

        Returns:
            List of dicts with keys: 'content', 'score', 'metadata', 'rank'
        """
        # Generate query embedding
        query_embedding = self.embedding_manager.embed_query(query)

        # Get more results than needed if reranking
        fetch_k = self.config.top_k * 3 if self.config.rerank else self.config.top_k

        # Search vector store
        raw_results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=fetch_k,
        )

        if not raw_results:
            logger.warning("No results found for query")
            return []

        # Filter by score threshold
        filtered = [
            (text, score, meta)
            for text, score, meta in raw_results
            if score >= self.config.score_threshold
        ]

        if not filtered:
            logger.warning(
                f"All results below score threshold ({self.config.score_threshold}). "
                f"Returning top results anyway."
            )
            filtered = raw_results[:self.config.top_k]

        # Apply MMR if configured
        if self.config.search_type == "mmr":
            filtered = self._mmr_rerank(query_embedding, filtered)

        # Apply cross-encoder reranking if enabled
        if self.config.rerank:
            filtered = self._rerank(query, filtered)

        # Take top_k results
        filtered = filtered[:self.config.top_k]

        # Format results
        results = []
        for rank, (text, score, meta) in enumerate(filtered, 1):
            results.append({
                "content": text,
                "score": round(score, 4),
                "metadata": meta,
                "rank": rank,
            })

        logger.info(f"Retrieved {len(results)} chunks for query: '{query[:50]}...'")
        return results

    def _rerank(
        self,
        query: str,
        results: List[Tuple[str, float, Dict]],
    ) -> List[Tuple[str, float, Dict]]:
        """
        Rerank results using a simple keyword-overlap scoring boost.
        This simulates a lightweight reranking mechanism.
        """
        query_terms = set(query.lower().split())

        reranked = []
        for text, score, meta in results:
            # Calculate keyword overlap bonus
            text_terms = set(text.lower().split())
            overlap = len(query_terms & text_terms)
            keyword_bonus = overlap / max(len(query_terms), 1) * 0.1

            # Boost score based on keyword overlap
            adjusted_score = score + keyword_bonus
            reranked.append((text, adjusted_score, meta))

        # Sort by adjusted score descending
        reranked.sort(key=lambda x: x[1], reverse=True)
        return reranked

    def _mmr_rerank(
        self,
        query_embedding: np.ndarray,
        results: List[Tuple[str, float, Dict]],
        lambda_param: float = 0.7,
    ) -> List[Tuple[str, float, Dict]]:
        """
        Maximal Marginal Relevance (MMR) for diverse retrieval.
        Balances relevance with diversity to reduce redundancy.

        Args:
            query_embedding: The query embedding vector.
            results: List of (text, score, metadata) tuples.
            lambda_param: Trade-off between relevance (1.0) and diversity (0.0).
        """
        if len(results) <= 1:
            return results

        # Get embeddings for all result texts
        texts = [r[0] for r in results]
        doc_embeddings = self.embedding_manager.embed_texts(texts)

        # Compute similarity between query and docs
        query_similarities = np.array([r[1] for r in results])

        # Compute pairwise similarities between docs
        doc_similarities = np.dot(doc_embeddings, doc_embeddings.T)

        selected_indices = []
        remaining = list(range(len(results)))

        while remaining and len(selected_indices) < self.config.top_k:
            mmr_scores = []
            for idx in remaining:
                relevance = query_similarities[idx]

                # Max similarity to already selected docs
                if selected_indices:
                    max_sim = max(doc_similarities[idx][s] for s in selected_indices)
                else:
                    max_sim = 0.0

                mmr = lambda_param * relevance - (1 - lambda_param) * max_sim
                mmr_scores.append((idx, mmr))

            # Select doc with highest MMR score
            best_idx = max(mmr_scores, key=lambda x: x[1])[0]
            selected_indices.append(best_idx)
            remaining.remove(best_idx)

        # Return reranked results
        return [results[i] for i in selected_indices]

    def get_context_string(self, results: List[Dict], max_context_length: int = 3000) -> str:
        """
        Format retrieved results into a context string for the LLM.

        Args:
            results: List of retrieval result dicts.
            max_context_length: Maximum total character length.

        Returns:
            Formatted context string.
        """
        context_parts = []
        current_length = 0

        for result in results:
            source = result["metadata"].get("source", "Unknown")
            header = f"[Source: {source} | Relevance: {result['score']}]"
            chunk_text = f"{header}\n{result['content']}\n"

            if current_length + len(chunk_text) > max_context_length:
                remaining = max_context_length - current_length
                if remaining > 100:
                    chunk_text = chunk_text[:remaining] + "..."
                    context_parts.append(chunk_text)
                break

            context_parts.append(chunk_text)
            current_length += len(chunk_text)

        return "\n---\n".join(context_parts)
