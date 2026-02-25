"""
ArXiv paper search and PDF download functionality.

Uses the ArXiv REST API to search for papers by topic/keyword and
download PDFs for ingestion into the RAG pipeline.

Flow:
    1. User provides a search topic
    2. search_arxiv() queries the ArXiv API, returns top N papers
    3. User selects a paper
    4. download_arxiv_pdf() downloads the PDF to local storage
    5. The PDF is then ingested via the normal pipeline.ingest() path
"""

import os
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Optional

import requests as http_requests

from researchmind.core.logging import setup_logger
from researchmind.core.exceptions import IngestionError

logger = setup_logger("researchmind.ingestion.arxiv")

ARXIV_API_URL = "http://export.arxiv.org/api/query"
ATOM_NS = "http://www.w3.org/2005/Atom"


def search_arxiv(query: str, max_results: int = 5) -> List[dict]:
    """
    Search ArXiv for papers matching the query.

    Args:
        query: Search topic or keywords (e.g. "transformer attention mechanisms").
        max_results: Maximum number of results to return (default 5).

    Returns:
        List of dicts with paper metadata:
            - arxiv_id: str
            - title: str
            - authors: List[str]
            - abstract: str
            - published: str (YYYY-MM-DD)
            - pdf_url: str
            - categories: List[str]

    Raises:
        IngestionError: If the ArXiv API request fails.
    """
    params = {
        "search_query": f"all:{query}",
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }

    try:
        response = http_requests.get(ARXIV_API_URL, params=params, timeout=30)
        response.raise_for_status()
    except Exception as e:
        raise IngestionError(f"ArXiv search failed: {e}") from e

    # Parse Atom XML response
    root = ET.fromstring(response.text)
    ns = {"atom": ATOM_NS}

    papers = []
    for entry in root.findall("atom:entry", ns):
        # Extract arxiv ID from the id URL
        id_elem = entry.find("atom:id", ns)
        if id_elem is None:
            continue
        id_url = id_elem.text.strip()
        arxiv_id = id_url.split("/abs/")[-1] if "/abs/" in id_url else id_url.split("/")[-1]
        # Remove version suffix (e.g., v1, v2)
        arxiv_id = re.sub(r"v\d+$", "", arxiv_id)

        title_elem = entry.find("atom:title", ns)
        title = title_elem.text.strip().replace("\n", " ") if title_elem is not None else "Untitled"
        # Collapse multiple spaces
        title = re.sub(r"\s+", " ", title)

        authors = [
            author.find("atom:name", ns).text
            for author in entry.findall("atom:author", ns)
            if author.find("atom:name", ns) is not None
        ]

        summary_elem = entry.find("atom:summary", ns)
        abstract = summary_elem.text.strip() if summary_elem is not None else ""
        abstract = re.sub(r"\s+", " ", abstract)

        published_elem = entry.find("atom:published", ns)
        published = published_elem.text[:10] if published_elem is not None else ""

        # Get PDF link
        pdf_url = ""
        for link in entry.findall("atom:link", ns):
            if link.get("title") == "pdf":
                pdf_url = link.get("href", "")
                break
        if not pdf_url:
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"

        categories = [
            cat.get("term")
            for cat in entry.findall("atom:category", ns)
            if cat.get("term") is not None
        ]

        papers.append({
            "arxiv_id": arxiv_id,
            "title": title,
            "authors": authors,
            "abstract": abstract,
            "published": published,
            "pdf_url": pdf_url,
            "categories": categories,
        })

    logger.info(f"ArXiv search returned {len(papers)} papers for query: '{query}'")
    return papers


def download_arxiv_pdf(pdf_url: str, save_dir: str = "papers") -> str:
    """
    Download a PDF from ArXiv to local storage.

    Args:
        pdf_url: Direct URL to the PDF (e.g. https://arxiv.org/pdf/2301.12345.pdf).
        save_dir: Directory to save the downloaded PDF.

    Returns:
        Local file path to the downloaded PDF.

    Raises:
        IngestionError: If download fails.
    """
    os.makedirs(save_dir, exist_ok=True)

    # Build filename from URL
    url_path = pdf_url.rstrip("/").split("/")[-1]
    if not url_path.endswith(".pdf"):
        url_path += ".pdf"
    # Sanitize filename
    filename = re.sub(r"[^\w.\-]", "_", url_path)
    filepath = os.path.join(save_dir, filename)

    if os.path.exists(filepath):
        logger.info(f"PDF already cached: {filepath}")
        return filepath

    try:
        logger.info(f"Downloading PDF: {pdf_url}")
        # ArXiv rate-limits aggressive clients; small delay
        time.sleep(1)

        headers = {"User-Agent": "ResearchMind/2.0 (research tool)"}
        resp = http_requests.get(pdf_url, headers=headers, timeout=120, stream=True)
        resp.raise_for_status()

        # Verify we got a PDF (not an HTML error page)
        content_type = resp.headers.get("Content-Type", "")
        if "html" in content_type.lower():
            raise IngestionError(f"ArXiv returned HTML instead of PDF for {pdf_url}")

        with open(filepath, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)

        file_size_kb = os.path.getsize(filepath) / 1024
        logger.info(f"PDF downloaded: {filepath} ({file_size_kb:.0f} KB)")
        return filepath

    except IngestionError:
        raise
    except Exception as e:
        # Clean up partial downloads
        if os.path.exists(filepath):
            os.remove(filepath)
        raise IngestionError(f"Failed to download PDF from {pdf_url}: {e}") from e
