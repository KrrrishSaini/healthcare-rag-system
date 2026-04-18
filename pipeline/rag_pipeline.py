"""
RAG Pipeline Module
Orchestrates the entire RAG workflow: ingest -> chunk -> embed -> store -> retrieve -> generate.
"""

import os
import sys
import time
import logging
from typing import List, Dict, Optional

from config.config import RAGConfig
from ingestion.document_loader import DocumentLoader, Document
from ingestion.preprocessor import TextPreprocessor
from chunking.chunker import TextChunker, Chunk
from embeddings.embedding_manager import EmbeddingManager
from vectorstore import get_vector_store
from vectorstore.base_store import BaseVectorStore
from retrieval.retriever import Retriever
from generation.llm_manager import LLMManager

logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    End-to-end RAG pipeline that connects all components.

    Pipeline stages:
    1. Document Ingestion: Load documents from files
    2. Preprocessing: Clean and normalize text
    3. Chunking: Split documents into chunks
    4. Embedding: Generate vector embeddings for chunks
    5. Storage: Store embeddings in vector database
    6. Retrieval: Find relevant chunks for a query
    7. Generation: Generate answer using LLM with retrieved context
    """

    def __init__(self, config: RAGConfig):
        self.config = config
        self.chunks: List[Chunk] = []

        # Initialize components
        self.preprocessor = TextPreprocessor()
        self.chunker = TextChunker(config.chunking)
        self.embedding_manager = EmbeddingManager(config.embedding)
        self.vector_store: BaseVectorStore = get_vector_store(
            store_type=config.vectorstore.store_type,
            collection_name=config.vectorstore.collection_name,
            persist_directory=config.vectorstore.persist_directory,
            distance_metric=config.vectorstore.distance_metric,
        )
        self.retriever = Retriever(
            config=config.retriever,
            embedding_manager=self.embedding_manager,
            vector_store=self.vector_store,
        )
        self.llm_manager = LLMManager(config.llm)

        self._is_indexed = self.vector_store.count() > 0

    def ingest_documents(self, data_directory: Optional[str] = None) -> int:
        """
        Ingest, preprocess, chunk, embed, and store documents.

        Args:
            data_directory: Path to directory containing documents.
                           Defaults to config.data_directory.

        Returns:
            Number of chunks created and stored.
        """
        data_dir = data_directory or self.config.data_directory

        logger.info("=" * 60)
        logger.info("STAGE 1: Document Ingestion")
        logger.info("=" * 60)

        loader = DocumentLoader(data_dir)
        documents = loader.load_all()

        if not documents:
            logger.error(f"No documents found in {data_dir}")
            return 0

        logger.info(f"Loaded {len(documents)} documents")

        logger.info("=" * 60)
        logger.info("STAGE 2: Preprocessing")
        logger.info("=" * 60)

        documents = self.preprocessor.preprocess(documents)
        logger.info(f"Preprocessed {len(documents)} documents")

        logger.info("=" * 60)
        logger.info("STAGE 3: Chunking")
        logger.info("=" * 60)

        self.chunks = self.chunker.chunk_documents(documents)
        logger.info(f"Created {len(self.chunks)} chunks")

        logger.info("=" * 60)
        logger.info("STAGE 4: Embedding Generation")
        logger.info("=" * 60)

        texts = [chunk.content for chunk in self.chunks]
        embeddings = self.embedding_manager.embed_texts(texts)
        logger.info(f"Generated embeddings: shape={embeddings.shape}")

        logger.info("=" * 60)
        logger.info("STAGE 5: Vector Store Indexing")
        logger.info("=" * 60)

        # Clear existing data
        self.vector_store.delete_collection()

        # Reinitialize the store after deletion
        self.vector_store = get_vector_store(
            store_type=self.config.vectorstore.store_type,
            collection_name=self.config.vectorstore.collection_name,
            persist_directory=self.config.vectorstore.persist_directory,
            distance_metric=self.config.vectorstore.distance_metric,
        )
        self.retriever = Retriever(
            config=self.config.retriever,
            embedding_manager=self.embedding_manager,
            vector_store=self.vector_store,
        )

        metadatas = [chunk.metadata for chunk in self.chunks]
        ids = [f"chunk_{chunk.chunk_id}" for chunk in self.chunks]

        self.vector_store.add_documents(
            texts=texts,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids,
        )

        self._is_indexed = True
        logger.info(f"Indexed {self.vector_store.count()} chunks in vector store")
        return len(self.chunks)

    def query(self, question: str) -> Dict:
        """
        Answer a question using the full RAG pipeline.

        Args:
            question: User's question.

        Returns:
            Dict with keys: 'answer', 'sources', 'context', 'timings'
        """
        if not self._is_indexed:
            return {
                "answer": "No documents have been indexed yet. Please ingest documents first.",
                "sources": [],
                "context": "",
                "timings": {},
            }

        timings = {}

        # Stage 6: Retrieval
        logger.info("=" * 60)
        logger.info("STAGE 6: Retrieval")
        logger.info("=" * 60)

        start = time.time()
        retrieved = self.retriever.retrieve(question)
        timings["retrieval_seconds"] = round(time.time() - start, 3)

        if not retrieved:
            return {
                "answer": "No relevant information found in the knowledge base for your question.",
                "sources": [],
                "context": "",
                "timings": timings,
            }

        # Build context string
        context = self.retriever.get_context_string(retrieved)

        # Stage 7: Generation
        logger.info("=" * 60)
        logger.info("STAGE 7: LLM Generation")
        logger.info("=" * 60)

        start = time.time()
        answer = self.llm_manager.generate(question=question, context=context)
        timings["generation_seconds"] = round(time.time() - start, 3)

        # Collect sources
        sources = []
        for r in retrieved:
            sources.append({
                "source": r["metadata"].get("source", "Unknown"),
                "score": r["score"],
                "rank": r["rank"],
                "preview": r["content"][:150] + "...",
            })

        return {
            "answer": answer,
            "sources": sources,
            "context": context,
            "timings": timings,
        }

    def get_pipeline_info(self) -> Dict:
        """Return information about the current pipeline configuration."""
        return {
            "chunking": {
                "strategy": self.config.chunking.strategy,
                "chunk_size": self.config.chunking.chunk_size,
                "chunk_overlap": self.config.chunking.chunk_overlap,
            },
            "embedding": self.embedding_manager.get_model_info(),
            "vector_store": self.vector_store.get_store_info(),
            "retriever": {
                "top_k": self.config.retriever.top_k,
                "rerank": self.config.retriever.rerank,
                "search_type": self.config.retriever.search_type,
            },
            "llm": self.llm_manager.get_model_info(),
            "is_indexed": self._is_indexed,
            "total_chunks": self.vector_store.count(),
        }
