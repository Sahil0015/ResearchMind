"""
Document chunking with support for text, tables, and image OCR.

Extracts three types of content from research papers:
  1. Text chunks — recursive character splitting with configurable parameters
  2. Table chunks — extracted via pdfplumber with table-specific metadata
  3. Image OCR chunks — extracted via PyMuPDF + pytesseract (optional)

Each chunk carries metadata (page number, chunk type, source) for
content-type-aware retrieval downstream.

NEW FEATURE: Citation + Evidence Grounding
- Each chunk is assigned a unique chunk_id for citation tracking
- chunk_ids are globally unique within a document (e.g., 'chunk_0', 'chunk_1')
"""

import os
import hashlib
from pathlib import Path
from typing import List, Optional

import pdfplumber
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from researchmind.core.logging import setup_logger
from researchmind.core.exceptions import IngestionError

logger = setup_logger("researchmind.ingestion.chunking")


def _generate_chunk_id(index: int, prefix: str = "chunk") -> str:
    """Generate a unique chunk identifier."""
    return f"{prefix}_{index}"


def _detect_section_title(content: str) -> str:
    """
    Attempt to detect section title from chunk content.
    
    NEW FEATURE: Citation + Evidence Grounding
    Heuristic-based detection of common academic section headers.
    """
    section_keywords = [
        "abstract", "introduction", "related work", "background",
        "methodology", "methods", "approach", "experiments",
        "results", "evaluation", "discussion", "conclusion",
        "limitations", "future work", "references", "appendix"
    ]
    
    # Check first few lines for section headers
    lines = content.strip().split('\n')[:3]
    for line in lines:
        line_lower = line.lower().strip()
        for keyword in section_keywords:
            if line_lower.startswith(keyword) or keyword in line_lower[:50]:
                return keyword.title()
    return ""


def chunk_text_documents(
    documents: List[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    separators: Optional[List[str]] = None,
) -> List[Document]:
    """
    Split page-level documents into smaller chunks.

    Uses RecursiveCharacterTextSplitter which tries to split at paragraph
    boundaries first, then sentences, then words — preserving semantic units.

    Args:
        documents: Page-level Document objects from the PDF loader.
        chunk_size: Maximum characters per chunk.
        chunk_overlap: Overlap between consecutive chunks.
        separators: Split hierarchy (defaults to paragraph → sentence → word).

    Returns:
        List of chunked Document objects with 'chunk_type' metadata.
    """
    if not documents:
        logger.warning("No documents provided for chunking")
        return []

    if separators is None:
        separators = ["\n\n", "\n", ". ", " ", ""]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators,
        add_start_index=True,
        strip_whitespace=True,
    )

    chunks = splitter.split_documents(documents)

    # NEW FEATURE: Citation + Evidence Grounding
    # Tag each chunk with content type metadata and unique chunk_id
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_type"] = "text"
        chunk.metadata["chunk_index"] = i
        chunk.metadata["chunk_id"] = _generate_chunk_id(i)
        chunk.metadata["section_title"] = _detect_section_title(chunk.page_content)

    logger.info(f"Created {len(chunks)} text chunks (size={chunk_size}, overlap={chunk_overlap})")
    return chunks


def extract_tables(pdf_path: str) -> List[Document]:
    """
    Extract tables from a PDF using pdfplumber.

    Tables are converted to tab-separated text and wrapped in Document
    objects with table-specific metadata for content-type-aware retrieval.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        List of Document objects containing table content.
    """
    documents = []

    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages):
                tables = page.extract_tables()
                for table_num, table in enumerate(tables):
                    rows = ["\t".join([cell or "" for cell in row]) for row in table]
                    table_text = "\n".join(rows)
                    if table_text.strip():
                        doc = Document(
                            page_content=table_text,
                            metadata={
                                "source": pdf_path,
                                "chunk_type": "table",
                                "page": page_num,
                                "table_index": table_num,
                            },
                        )
                        documents.append(doc)

        logger.info(f"Extracted {len(documents)} tables from {Path(pdf_path).name}")
    except Exception as e:
        logger.warning(f"Table extraction failed for {pdf_path}: {e}")

    return documents


def extract_images_ocr(pdf_path: str, image_dir: str = "extracted_images") -> List[Document]:
    """
    Extract images from PDF pages, run OCR, and return as Document objects.

    Dependencies: PyMuPDF (fitz), Pillow, pytesseract.
    The tesseract-ocr system binary must be installed separately.
    If dependencies are missing, this step is skipped gracefully.

    Args:
        pdf_path: Path to the PDF file.
        image_dir: Directory to save extracted images.

    Returns:
        List of Document objects containing OCR text.
    """
    documents = []
    os.makedirs(image_dir, exist_ok=True)

    try:
        import fitz
        from PIL import Image
        import pytesseract

        # SAFETY PATCH: use context manager to prevent file handle leak
        with fitz.open(pdf_path) as doc:
          for page_idx in range(len(doc)):
            page = doc[page_idx]
            for img_idx, img in enumerate(page.get_images(full=True)):
                xref = img[0]
                base_image = doc.extract_image(xref)
                img_bytes = base_image["image"]
                ext = base_image.get("ext", "png")
                image_name = f"page{page_idx + 1}_img{img_idx + 1}.{ext}"
                image_path = os.path.join(image_dir, image_name)

                with open(image_path, "wb") as f:
                    f.write(img_bytes)

                try:
                    # SAFETY PATCH: use context manager for PIL image
                    with Image.open(image_path) as pil_img:
                      text = pytesseract.image_to_string(pil_img)
                    if text.strip():
                        doc_obj = Document(
                            page_content=text,
                            metadata={
                                "source": pdf_path,
                                "chunk_type": "image_ocr",
                                "page": page_idx,
                                "image": image_name,
                            },
                        )
                        documents.append(doc_obj)
                except Exception as e:
                    logger.warning(f"OCR failed for {image_name}: {e}")

        logger.info(f"Extracted OCR text from {len(documents)} images")
    except ImportError:
        logger.info(
            "Image OCR dependencies not installed (fitz/pytesseract). "
            "Skipping image extraction. Install PyMuPDF and pytesseract to enable."
        )
    except Exception as e:
        logger.warning(f"Image extraction failed: {e}")

    return documents


def process_pdf(
    pdf_path: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    chunk_separators: Optional[List[str]] = None,
    image_dir: str = "extracted_images",
) -> List[Document]:
    """
    Full ingestion pipeline: load PDF → chunk text → extract tables → OCR images.

    This is the single function that takes a raw PDF and produces a list of
    Document objects ready for embedding and indexing.
    
    NEW FEATURE: Citation + Evidence Grounding
    - Assigns globally unique chunk_ids across all chunk types
    - Ensures each chunk can be uniquely cited in agent outputs

    Args:
        pdf_path: Path to the PDF file.
        chunk_size: Max characters per text chunk.
        chunk_overlap: Overlap between text chunks.
        chunk_separators: Split hierarchy for text chunking.
        image_dir: Directory to save extracted images.

    Returns:
        Combined list of all Document chunks (text + tables + images).

    Raises:
        IngestionError: If no content could be extracted.
    """
    from researchmind.ingestion.pdf_loader import load_pdf

    # 1. Load raw pages
    raw_docs = load_pdf(pdf_path)

    # 2. Chunk text
    text_chunks = chunk_text_documents(
        raw_docs,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=chunk_separators,
    )

    # 3. Extract tables
    table_docs = extract_tables(pdf_path)

    # 4. Extract images with OCR
    image_docs = extract_images_ocr(pdf_path, image_dir=image_dir)

    # NEW FEATURE: Citation + Evidence Grounding
    # Renumber chunk_ids to be globally unique across all chunk types
    all_chunks = text_chunks + table_docs + image_docs
    for global_idx, chunk in enumerate(all_chunks):
        chunk.metadata["chunk_id"] = _generate_chunk_id(global_idx)
        chunk.metadata["global_index"] = global_idx
        # Ensure section_title exists for all chunk types
        if "section_title" not in chunk.metadata:
            chunk.metadata["section_title"] = ""

    if not all_chunks:
        raise IngestionError(f"No content extracted from {pdf_path}")

    logger.info(
        f"Ingestion complete: {len(all_chunks)} total chunks "
        f"(text={len(text_chunks)}, tables={len(table_docs)}, images={len(image_docs)})"
    )
    return all_chunks
