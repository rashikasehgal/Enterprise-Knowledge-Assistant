"""
utils/parser.py

PDF parsing utilities built on PyMuPDF (fitz).

Two responsibilities:
    1. Extract raw text per page (basic parsing).
    2. Detect heading/section boundaries using font-size and bold-weight
       heuristics (or the PDF's embedded bookmark outline, if present),
       so `ingestion/chunking.py` can chunk by section rather than by
       a fixed character/token window.

Long financial reports like the Microsoft annual reports don't reliably
carry a machine-readable Table of Contents as embedded PDF bookmarks, so
this module supports both: it prefers embedded bookmarks when available,
and falls back to font-based heading detection otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import fitz  # PyMuPDF

from utils.logger import get_logger

logger = get_logger(__name__)


class PDFParsingError(Exception):
    """Raised when a PDF cannot be opened or parsed."""


@dataclass
class TextBlock:
    """A single text block on a page, with its font metadata."""

    text: str
    page_number: int  # 1-indexed
    font_size: float
    is_bold: bool


@dataclass
class Heading:
    """A detected section heading."""

    text: str
    page_number: int  # 1-indexed
    level: int  # 1 = top-level heading, 2 = subheading, etc.
    source: str  # "bookmark" or "font_heuristic"


@dataclass
class ParsedDocument:
    """
    Full parse result for one PDF.

    Attributes:
        source_path: Path to the original PDF.
        page_texts: page_number (1-indexed) -> full page text.
        headings: Detected headings in document order.
        text_blocks: All text blocks with font metadata, in document order.
    """

    source_path: Path
    page_texts: dict[int, str]
    headings: list[Heading]
    text_blocks: list[TextBlock]


def parse_pdf(pdf_path: Path | str) -> ParsedDocument:
    """
    Parse a PDF into page text, text blocks (with font metadata), and
    detected headings.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        A populated ParsedDocument.

    Raises:
        PDFParsingError: If the file is missing or cannot be opened.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise PDFParsingError(f"PDF not found at {pdf_path}.")

    try:
        doc = fitz.open(pdf_path)
    except Exception as exc:  # PyMuPDF raises its own broad exceptions
        raise PDFParsingError(f"Failed to open PDF {pdf_path}: {exc}") from exc

    try:
        page_texts: dict[int, str] = {}
        text_blocks: list[TextBlock] = []

        for page_index in range(len(doc)):
            page_number = page_index + 1
            page = doc[page_index]
            page_texts[page_number] = page.get_text()

            page_dict = page.get_text("dict")
            for block in page_dict.get("blocks", []):
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        span_text = span.get("text", "").strip()
                        if not span_text:
                            continue
                        font_flags = span.get("flags", 0)
                        is_bold = bool(font_flags & 2**4)  # bit 4 = bold, per PyMuPDF docs
                        text_blocks.append(
                            TextBlock(
                                text=span_text,
                                page_number=page_number,
                                font_size=round(span.get("size", 0.0), 1),
                                is_bold=is_bold,
                            )
                        )

        headings = _extract_bookmark_headings(doc)
        heading_source = "bookmark"
        if not headings:
            headings = _detect_headings_by_font(text_blocks)
            heading_source = "font_heuristic"

        logger.info(
            "Parsed %s: %d pages, %d text blocks, %d headings detected (source=%s)",
            pdf_path.name,
            len(page_texts),
            len(text_blocks),
            len(headings),
            heading_source,
        )

        return ParsedDocument(
            source_path=pdf_path,
            page_texts=page_texts,
            headings=headings,
            text_blocks=text_blocks,
        )
    finally:
        doc.close()


def _extract_bookmark_headings(doc: "fitz.Document") -> list[Heading]:
    """
    Extract headings from the PDF's embedded bookmark outline (Table of
    Contents), if present. Returns an empty list if the PDF has no
    outline — callers should fall back to font-based detection.
    """
    toc = doc.get_toc(simple=True)  # list of [level, title, page_number]
    if not toc:
        return []

    return [
        Heading(text=title.strip(), page_number=page_number, level=level, source="bookmark")
        for level, title, page_number in toc
        if title and title.strip()
    ]


def _detect_headings_by_font(
    text_blocks: list[TextBlock],
    min_heading_font_size: float = 11.0,
    body_font_size_sample_limit: int = 200,
) -> list[Heading]:
    """
    Heuristically detect headings from font size and bold weight, for
    PDFs with no embedded bookmark outline.

    Heuristic: compute the most common ("body text") font size from a
    sample of blocks, then treat any block that is both notably larger
    than body size AND bold as a heading. Two heading levels are
    distinguished by relative font size (larger = level 1).

    Args:
        text_blocks: All text blocks extracted from the document.
        min_heading_font_size: Absolute floor below which a block is
            never considered a heading, regardless of body size. Only
            binds when body_font_size + 1.5 would fall below it (e.g.
            a document with a very small body font, where any modest
            relative jump could false-positive on noise). Was 13.0
            originally; lowered to 11.0 after diagnostics against the
            real MSFT 10-K PDFs showed body text at 10.0pt and genuine
            section headings (BUSINESS, MANAGEMENT'S DISCUSSION AND
            ANALYSIS..., etc.) at 12.0pt bold — the old floor of 13.0
            was overriding the correctly-computed 11.5pt relative
            threshold and rejecting every real heading. If a future
            document needs a different floor, retune with
            diagnose_pdf_fonts.py rather than guessing.
        body_font_size_sample_limit: Number of blocks to sample when
            estimating the body text font size (for performance on
            very long documents).

    Returns:
        Detected headings in document order. May be empty if no blocks
        meet the heuristic.
    """
    if not text_blocks:
        return []

    sample = text_blocks[:body_font_size_sample_limit]
    font_size_counts: dict[float, int] = {}
    for block in sample:
        font_size_counts[block.font_size] = font_size_counts.get(block.font_size, 0) + 1
    body_font_size = max(font_size_counts, key=font_size_counts.get)

    heading_threshold = max(min_heading_font_size, body_font_size + 1.5)

    headings: list[Heading] = []
    for block in text_blocks:
        # Skip very long spans — real headings are short phrases, not
        # paragraphs that happen to be in a larger/bold font (e.g. pull
        # quotes).
        if len(block.text) > 120:
            continue
        if block.font_size >= heading_threshold and block.is_bold:
            level = 1 if block.font_size >= heading_threshold + 3 else 2
            headings.append(
                Heading(
                    text=block.text,
                    page_number=block.page_number,
                    level=level,
                    source="font_heuristic",
                )
            )

    return headings


if __name__ == "__main__":
    # Manual smoke test: python -m utils.parser <path_to_pdf>
    import sys

    if len(sys.argv) != 2:
        print("Usage: python -m utils.parser <path_to_pdf>")
        sys.exit(1)

    parsed = parse_pdf(sys.argv[1])
    print(f"Pages: {len(parsed.page_texts)}")
    print(f"Text blocks: {len(parsed.text_blocks)}")
    print(f"Headings detected: {len(parsed.headings)}")
    for h in parsed.headings[:20]:
        print(f"  [L{h.level}] p.{h.page_number}: {h.text} ({h.source})")