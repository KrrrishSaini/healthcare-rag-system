"""
Text Preprocessing Module
Cleans and normalizes raw document text before chunking.
"""

import re
import logging
from typing import List

from .document_loader import Document

logger = logging.getLogger(__name__)


class TextPreprocessor:
    """
    Preprocesses document text by cleaning, normalizing,
    and removing noise before chunking.
    """

    def __init__(
        self,
        lowercase: bool = False,
        remove_extra_whitespace: bool = True,
        remove_urls: bool = True,
        remove_special_chars: bool = False,
        min_length: int = 50,
    ):
        self.lowercase = lowercase
        self.remove_extra_whitespace = remove_extra_whitespace
        self.remove_urls = remove_urls
        self.remove_special_chars = remove_special_chars
        self.min_length = min_length

    def preprocess(self, documents: List[Document]) -> List[Document]:
        """Preprocess a list of documents."""
        processed = []
        for doc in documents:
            cleaned_content = self._clean_text(doc.content)
            if len(cleaned_content) >= self.min_length:
                doc.content = cleaned_content
                doc.metadata["preprocessed"] = True
                doc.metadata["cleaned_length"] = len(cleaned_content)
                processed.append(doc)
            else:
                logger.warning(
                    f"Document {doc.metadata.get('source', 'unknown')} too short after cleaning "
                    f"({len(cleaned_content)} chars), skipping."
                )
        logger.info(f"Preprocessed {len(processed)}/{len(documents)} documents")
        return processed

    def _clean_text(self, text: str) -> str:
        """Apply cleaning operations to text."""
        if self.remove_urls:
            text = re.sub(r"https?://\S+|www\.\S+", "", text)

        if self.remove_special_chars:
            # Keep alphanumeric, basic punctuation, and whitespace
            text = re.sub(r"[^\w\s.,;:!?()/-]", "", text)

        if self.remove_extra_whitespace:
            # Replace multiple spaces with single space
            text = re.sub(r"[ \t]+", " ", text)
            # Replace 3+ newlines with 2
            text = re.sub(r"\n{3,}", "\n\n", text)
            text = text.strip()

        if self.lowercase:
            text = text.lower()

        return text
