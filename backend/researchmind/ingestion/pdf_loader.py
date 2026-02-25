"""
PDF loading with validation and structured error handling.

Validates file existence, type, and size before loading.
Returns LangChain Document objects for downstream processing.
"""

from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

from researchmind.core.logging import setup_logger
from researchmind.core.exceptions import IngestionError

logger = setup_logger("researchmind.ingestion.pdf_loader")


def validate_pdf(pdf_path: str) -> bool:
    """
    Validate that a file exists, is a PDF, and is non-empty.

    Raises:
        IngestionError: If any validation check fails.
    """
    path = Path(pdf_path)

    if not path.exists():
        raise IngestionError(f"File not found: {pdf_path}")
    if path.suffix.lower() != ".pdf":
        raise IngestionError(f"Not a PDF file: {pdf_path}")
    if path.stat().st_size == 0:
        raise IngestionError(f"Empty file: {pdf_path}")

    return True


def load_pdf(pdf_path: str) -> List[Document]:
    """
    Load a PDF and return one LangChain Document per page.

    Args:
        pdf_path: Absolute or relative path to the PDF file.

    Returns:
        List of Document objects with page_content and metadata.

    Raises:
        IngestionError: If the PDF cannot be loaded.
    """
    validate_pdf(pdf_path)
    logger.info(f"Loading PDF: {Path(pdf_path).name}")

    try:
        loader = PyPDFLoader(pdf_path)
        pages = loader.load()
        logger.info(f"Extracted {len(pages)} pages from {Path(pdf_path).name}")
        return pages
    except Exception as e:
        raise IngestionError(f"Failed to load PDF '{pdf_path}': {e}") from e
