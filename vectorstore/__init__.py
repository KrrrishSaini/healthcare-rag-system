from .base_store import BaseVectorStore
from .chroma_store import ChromaVectorStore
from .faiss_store import FAISSVectorStore


def get_vector_store(store_type: str, **kwargs) -> BaseVectorStore:
    """Factory function to create the appropriate vector store."""
    if store_type == "chroma":
        return ChromaVectorStore(**kwargs)
    elif store_type == "faiss":
        return FAISSVectorStore(**kwargs)
    else:
        raise ValueError(f"Unsupported vector store type: {store_type}")
