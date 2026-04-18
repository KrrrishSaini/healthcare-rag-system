"""
Document Ingestion Module
Supports loading documents from multiple formats: TXT, PDF, DOCX, HTML
"""

import os
import glob
import logging
from typing import List, Dict, Optional
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class Document:
    """Represents a loaded document with content and metadata."""
    content: str
    metadata: Dict = field(default_factory=dict)

    def __repr__(self):
        return f"Document(source={self.metadata.get('source', 'unknown')}, length={len(self.content)})"


class DocumentLoader:
    """
    Loads documents from various file formats.
    Supported formats: .txt, .pdf, .docx, .html
    """

    SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".docx", ".html", ".htm", ".md"}

    def __init__(self, directory: str):
        self.directory = directory
        if not os.path.exists(directory):
            raise FileNotFoundError(f"Directory not found: {directory}")

    def load_all(self) -> List[Document]:
        """Load all supported documents from the directory."""
        documents = []
        files = []
        for ext in self.SUPPORTED_EXTENSIONS:
            files.extend(glob.glob(os.path.join(self.directory, f"*{ext}")))

        if not files:
            logger.warning(f"No supported documents found in {self.directory}")
            return documents

        for filepath in sorted(files):
            try:
                doc = self._load_file(filepath)
                if doc and doc.content.strip():
                    documents.append(doc)
                    logger.info(f"Loaded: {os.path.basename(filepath)} ({len(doc.content)} chars)")
            except Exception as e:
                logger.error(f"Error loading {filepath}: {e}")

        logger.info(f"Total documents loaded: {len(documents)}")
        return documents

    def _load_file(self, filepath: str) -> Optional[Document]:
        """Load a single file based on its extension."""
        ext = os.path.splitext(filepath)[1].lower()
        metadata = {
            "source": os.path.basename(filepath),
            "filepath": filepath,
            "format": ext,
        }

        if ext == ".txt" or ext == ".md":
            return self._load_text(filepath, metadata)
        elif ext == ".pdf":
            return self._load_pdf(filepath, metadata)
        elif ext == ".docx":
            return self._load_docx(filepath, metadata)
        elif ext in (".html", ".htm"):
            return self._load_html(filepath, metadata)
        else:
            logger.warning(f"Unsupported format: {ext}")
            return None

    def _load_text(self, filepath: str, metadata: Dict) -> Document:
        """Load a plain text or markdown file."""
        encodings = ["utf-8", "latin-1", "cp1252"]
        for encoding in encodings:
            try:
                with open(filepath, "r", encoding=encoding) as f:
                    content = f.read()
                metadata["encoding"] = encoding
                return Document(content=content, metadata=metadata)
            except UnicodeDecodeError:
                continue
        raise ValueError(f"Could not decode {filepath} with any supported encoding")

    def _load_pdf(self, filepath: str, metadata: Dict) -> Document:
        """Load a PDF file using PyPDF2."""
        try:
            from PyPDF2 import PdfReader
        except ImportError:
            logger.error("PyPDF2 not installed. Install with: pip install PyPDF2")
            return Document(content="", metadata=metadata)

        reader = PdfReader(filepath)
        pages = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            if text:
                pages.append(text)

        metadata["num_pages"] = len(reader.pages)
        return Document(content="\n\n".join(pages), metadata=metadata)

    def _load_docx(self, filepath: str, metadata: Dict) -> Document:
        """Load a DOCX file using python-docx."""
        try:
            from docx import Document as DocxDocument
        except ImportError:
            logger.error("python-docx not installed. Install with: pip install python-docx")
            return Document(content="", metadata=metadata)

        doc = DocxDocument(filepath)
        paragraphs = [para.text for para in doc.paragraphs if para.text.strip()]
        return Document(content="\n\n".join(paragraphs), metadata=metadata)

    def _load_html(self, filepath: str, metadata: Dict) -> Document:
        """Load an HTML file and extract text content."""
        try:
            from bs4 import BeautifulSoup
        except ImportError:
            logger.error("BeautifulSoup not installed. Install with: pip install beautifulsoup4")
            return Document(content="", metadata=metadata)

        with open(filepath, "r", encoding="utf-8") as f:
            soup = BeautifulSoup(f.read(), "html.parser")

        # Remove script and style elements
        for element in soup(["script", "style"]):
            element.decompose()

        text = soup.get_text(separator="\n", strip=True)
        return Document(content=text, metadata=metadata)
