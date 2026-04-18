"""
Configuration module for the RAG system.
Defines all configurable parameters for each component.
"""

import os
from dataclasses import dataclass, field
from typing import List, Optional

DEMO_LLM_MAP = {
    "A": "Qwen/Qwen2.5-0.5B-Instruct",
    "B": "Qwen/Qwen2.5-0.5B-Instruct",
    "C": "Qwen/Qwen2.5-0.5B-Instruct",
}


def _is_truthy_env(value: str) -> bool:
    return value.strip().lower() not in {"0", "false", "no", "off", ""}


def is_demo_mode_enabled(default: bool = False) -> bool:
    """Return whether demo mode is enabled via RAG_DEMO_MODE env var."""
    raw = os.getenv("RAG_DEMO_MODE")
    if raw is None:
        return default
    return _is_truthy_env(raw)


def _resolve_llm_model(config_key: str, default_model: str) -> str:
    """Pick a lightweight model in demo mode; otherwise keep original model."""
    if not is_demo_mode_enabled(default=False):
        return default_model
    return DEMO_LLM_MAP.get(config_key, default_model)


def _resolve_max_new_tokens(default_tokens: int) -> int:
    """Use shorter generations in demo mode to keep latency predictable."""
    env_override = os.getenv("RAG_MAX_NEW_TOKENS")
    if env_override:
        try:
            value = int(env_override)
            return max(16, min(value, 512))
        except ValueError:
            pass
    if is_demo_mode_enabled(default=False):
        return min(default_tokens, 96)
    return default_tokens


@dataclass
class ChunkingConfig:
    """Configuration for text chunking strategies."""
    strategy: str = "recursive"  # "fixed", "recursive", "semantic"
    chunk_size: int = 512
    chunk_overlap: int = 50
    separators: List[str] = field(default_factory=lambda: ["\n\n", "\n", ". ", " ", ""])


@dataclass
class EmbeddingConfig:
    """Configuration for embedding models."""
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimension: int = 384
    batch_size: int = 32
    normalize: bool = True


@dataclass
class VectorStoreConfig:
    """Configuration for vector database."""
    store_type: str = "chroma"  # "chroma" or "faiss"
    collection_name: str = "healthcare_docs"
    persist_directory: str = "./data/vectorstore"
    distance_metric: str = "cosine"  # "cosine", "l2", "ip"


@dataclass
class RetrieverConfig:
    """Configuration for retrieval."""
    top_k: int = 5
    score_threshold: float = 0.3
    rerank: bool = True
    search_type: str = "similarity"  # "similarity", "mmr"


@dataclass
class LLMConfig:
    """Configuration for the language model."""
    model_name: str = "google/gemma-2-2b-it"
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    device: str = "auto"
    use_api: bool = False
    api_token: Optional[str] = None


@dataclass
class RAGConfig:
    """Master configuration combining all components."""
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    vectorstore: VectorStoreConfig = field(default_factory=VectorStoreConfig)
    retriever: RetrieverConfig = field(default_factory=RetrieverConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    data_directory: str = "./data/sample_docs"


# ─── Predefined System Configurations for Comparison ───

def get_config_A() -> RAGConfig:
    """
    Configuration A:
    - Recursive chunking, chunk_size=512
    - MiniLM-L6 embeddings (384-dim)
    - ChromaDB vector store
    - Gemma-2-2B-IT LLM
    """
    return RAGConfig(
        chunking=ChunkingConfig(strategy="recursive", chunk_size=512, chunk_overlap=50),
        embedding=EmbeddingConfig(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            embedding_dimension=384,
        ),
        vectorstore=VectorStoreConfig(
            store_type="chroma",
            collection_name="healthcare_config_a",
            persist_directory="./data/vectorstore_a",
        ),
        retriever=RetrieverConfig(top_k=5, rerank=True),
        llm=LLMConfig(
            model_name=_resolve_llm_model("A", "google/gemma-2-2b-it"),
            max_new_tokens=_resolve_max_new_tokens(512),
        ),
    )


def get_config_B() -> RAGConfig:
    """
    Configuration B:
    - Fixed chunking, chunk_size=256
    - MPNet-base embeddings (768-dim)
    - FAISS vector store
    - Qwen-2.5-1.5B-Instruct LLM
    """
    return RAGConfig(
        chunking=ChunkingConfig(strategy="fixed", chunk_size=256, chunk_overlap=30),
        embedding=EmbeddingConfig(
            model_name="sentence-transformers/all-mpnet-base-v2",
            embedding_dimension=768,
        ),
        vectorstore=VectorStoreConfig(
            store_type="faiss",
            collection_name="healthcare_config_b",
            persist_directory="./data/vectorstore_b",
        ),
        retriever=RetrieverConfig(top_k=3, rerank=False),
        llm=LLMConfig(
            model_name=_resolve_llm_model("B", "Qwen/Qwen2.5-1.5B-Instruct"),
            max_new_tokens=_resolve_max_new_tokens(512),
        ),
    )


def get_config_C() -> RAGConfig:
    """
    Configuration C:
    - Semantic chunking, chunk_size=1024
    - MiniLM-L12 embeddings (384-dim)
    - ChromaDB vector store
    - TinyLlama-1.1B-Chat LLM
    """
    return RAGConfig(
        chunking=ChunkingConfig(strategy="semantic", chunk_size=1024, chunk_overlap=100),
        embedding=EmbeddingConfig(
            model_name="sentence-transformers/all-MiniLM-L12-v2",
            embedding_dimension=384,
        ),
        vectorstore=VectorStoreConfig(
            store_type="chroma",
            collection_name="healthcare_config_c",
            persist_directory="./data/vectorstore_c",
        ),
        retriever=RetrieverConfig(top_k=5, rerank=True, search_type="mmr"),
        llm=LLMConfig(
            model_name=_resolve_llm_model("C", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"),
            max_new_tokens=_resolve_max_new_tokens(512),
        ),
    )
