"""
Text Chunking Module
Implements multiple chunking strategies: fixed-size, recursive, and semantic.
"""

import logging
from typing import List, Dict
from dataclasses import dataclass, field

from config.config import ChunkingConfig
from ingestion.document_loader import Document

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    """Represents a text chunk with content and metadata."""
    content: str
    metadata: Dict = field(default_factory=dict)
    chunk_id: int = 0

    def __repr__(self):
        return f"Chunk(id={self.chunk_id}, length={len(self.content)}, source={self.metadata.get('source', '?')})"


class TextChunker:
    """
    Splits documents into chunks using different strategies.

    Strategies:
    - 'fixed': Simple fixed-size character splitting with overlap
    - 'recursive': Recursive character splitting using hierarchy of separators
    - 'semantic': Sentence-based splitting that respects semantic boundaries
    """

    def __init__(self, config: ChunkingConfig):
        self.config = config
        self.strategy = config.strategy
        self.chunk_size = config.chunk_size
        self.chunk_overlap = config.chunk_overlap
        self.separators = config.separators

    def chunk_documents(self, documents: List[Document]) -> List[Chunk]:
        """Chunk all documents using the configured strategy."""
        all_chunks = []
        chunk_id = 0

        for doc in documents:
            if self.strategy == "fixed":
                texts = self._fixed_chunking(doc.content)
            elif self.strategy == "recursive":
                texts = self._recursive_chunking(doc.content, self.separators)
            elif self.strategy == "semantic":
                texts = self._semantic_chunking(doc.content)
            else:
                raise ValueError(f"Unknown chunking strategy: {self.strategy}")

            for text in texts:
                chunk = Chunk(
                    content=text,
                    metadata={**doc.metadata, "chunk_strategy": self.strategy},
                    chunk_id=chunk_id,
                )
                all_chunks.append(chunk)
                chunk_id += 1

        logger.info(
            f"Created {len(all_chunks)} chunks from {len(documents)} documents "
            f"using '{self.strategy}' strategy (chunk_size={self.chunk_size})"
        )
        return all_chunks

    def _fixed_chunking(self, text: str) -> List[str]:
        """
        Fixed-size character splitting with overlap.
        Simple but may break sentences and paragraphs.
        """
        chunks = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end]
            if chunk.strip():
                chunks.append(chunk.strip())
            start += self.chunk_size - self.chunk_overlap
        return chunks

    def _recursive_chunking(self, text: str, separators: List[str]) -> List[str]:
        """
        Recursive character splitting using a hierarchy of separators.
        Tries to split on the most meaningful separator first (paragraphs > sentences > words).
        """
        if not separators:
            return self._fixed_chunking(text)

        separator = separators[0]
        remaining_separators = separators[1:]

        # Split text using current separator
        if separator:
            splits = text.split(separator)
        else:
            splits = list(text)

        # Merge small splits and recursively split large ones
        chunks = []
        current_chunk = ""

        for split in splits:
            # Add separator back (except for empty string separator)
            piece = split if not separator else split + separator

            if len(current_chunk) + len(piece) <= self.chunk_size:
                current_chunk += piece
            else:
                if current_chunk.strip():
                    chunks.append(current_chunk.strip())

                if len(piece) > self.chunk_size and remaining_separators:
                    # Recursively split with next separator
                    sub_chunks = self._recursive_chunking(piece, remaining_separators)
                    chunks.extend(sub_chunks)
                    current_chunk = ""
                else:
                    current_chunk = piece

        if current_chunk.strip():
            chunks.append(current_chunk.strip())

        # Apply overlap by prepending end of previous chunk
        if self.chunk_overlap > 0 and len(chunks) > 1:
            overlapped = [chunks[0]]
            for i in range(1, len(chunks)):
                prev_end = chunks[i - 1][-self.chunk_overlap:]
                overlapped.append(prev_end + " " + chunks[i])
            chunks = overlapped

        return chunks

    def _semantic_chunking(self, text: str) -> List[str]:
        """
        Sentence-based semantic chunking.
        Splits text into sentences and groups them to respect semantic boundaries.
        """
        sentences = self._split_into_sentences(text)
        chunks = []
        current_chunk = ""

        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            if len(current_chunk) + len(sentence) + 1 <= self.chunk_size:
                current_chunk += (" " if current_chunk else "") + sentence
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                # Handle sentences longer than chunk_size
                if len(sentence) > self.chunk_size:
                    # Split long sentence into fixed chunks
                    sub_chunks = self._fixed_chunking(sentence)
                    chunks.extend(sub_chunks)
                    current_chunk = ""
                else:
                    current_chunk = sentence

        if current_chunk.strip():
            chunks.append(current_chunk.strip())

        # Apply overlap using sentence boundaries
        if self.chunk_overlap > 0 and len(chunks) > 1:
            overlapped = [chunks[0]]
            for i in range(1, len(chunks)):
                overlap_text = chunks[i - 1][-self.chunk_overlap:]
                # Find sentence boundary in overlap
                last_period = overlap_text.rfind(". ")
                if last_period != -1:
                    overlap_text = overlap_text[last_period + 2:]
                overlapped.append(overlap_text + " " + chunks[i])
            chunks = overlapped

        return chunks

    @staticmethod
    def _split_into_sentences(text: str) -> List[str]:
        """Split text into sentences using simple heuristics."""
        import re
        # Split on sentence-ending punctuation followed by space or newline
        sentences = re.split(r"(?<=[.!?])\s+", text)
        # Also split on double newlines (paragraph breaks)
        result = []
        for sent in sentences:
            if "\n\n" in sent:
                result.extend(sent.split("\n\n"))
            else:
                result.append(sent)
        return [s.strip() for s in result if s.strip()]
