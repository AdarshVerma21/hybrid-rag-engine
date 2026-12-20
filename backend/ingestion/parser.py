"""Layout-aware document parser powered by Docling (PDF, Markdown, HTML, DOCX, tables)."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import List, Optional

from backend.models import DocumentChunk

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".markdown", ".txt", ".docx", ".html", ".htm"}


def _estimate_tokens(text: str) -> int:
    """Fast whitespace-based token estimate (~0.75 words per token)."""
    return max(1, int(len(text.split()) * 1.33))


def _split_with_overlap(text: str, max_tokens: int, overlap_tokens: int) -> List[str]:
    """Split a long block of text into word-bounded overlapping windows."""
    words = text.split()
    if not words:
        return []
    max_words = max(32, int(max_tokens / 1.33))
    overlap_words = min(max_words // 3, max(0, int(overlap_tokens / 1.33)))
    if len(words) <= max_words:
        return [" ".join(words)]

    chunks: List[str] = []
    start = 0
    step = max(1, max_words - overlap_words)
    while start < len(words):
        end = min(len(words), start + max_words)
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start += step
    return chunks


def _pdf_needs_ocr(path: Path, min_chars: int = 40) -> bool:
    """Quickly probe up to the first 5 pages via pypdfium2 to detect scanned/image-only PDFs."""
    try:
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(str(path))
        try:
            num_pages = len(pdf)
            if num_pages == 0:
                return False
            sample_pages = min(num_pages, 5)
            total_chars = 0
            for idx in range(sample_pages):
                page = pdf[idx]
                textpage = page.get_textpage()
                total_chars += len((textpage.get_text_range() or "").strip())
            needs_ocr = (total_chars / sample_pages) < min_chars
            logger.info(
                "Auto-OCR probe for %s: avg %.0f chars/page across %d sampled pages -> do_ocr=%s",
                path.name,
                total_chars / sample_pages,
                sample_pages,
                needs_ocr,
            )
            return needs_ocr
        finally:
            pdf.close()
    except Exception as exc:
        logger.debug("Auto-OCR probe failed for %s (%s); defaulting to do_ocr=True", path.name, exc)
        return True


class DoclingParser:
    """Parse PDFs, Markdown, and tables into metadata-enriched chunks (source, page, section).

    Uses Smart Auto-OCR: digital PDFs run with `do_ocr=False` (fast layout + tables),
    while scanned/image-only PDFs automatically enable `do_ocr=True`.
    """

    def __init__(self, max_tokens: int = 512, overlap_tokens: int = 64) -> None:
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens
        self._converters: dict[bool, object] = {}

    def _get_converter(self, do_ocr: bool = False) -> object:
        """Lazily initialize Docling DocumentConverter cached by OCR mode."""
        if do_ocr not in self._converters:
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import PdfPipelineOptions
            from docling.document_converter import DocumentConverter, PdfFormatOption

            pdf_options = PdfPipelineOptions(do_ocr=do_ocr, do_table_structure=True)
            self._converters[do_ocr] = DocumentConverter(
                format_options={
                    InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_options)
                }
            )
            logger.info("Initialized Docling DocumentConverter (do_ocr=%s, tables=True)", do_ocr)
        return self._converters[do_ocr]

    def parse_file(self, file_path: str | Path, source_name: Optional[str] = None) -> List[DocumentChunk]:
        """Parse a document file into chunks preserving page, section, and table structure."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Document not found: {path}")

        suffix = path.suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type '{suffix}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
            )

        source = source_name or path.name

        if suffix in {".md", ".markdown", ".txt"}:
            return self._parse_markdown_or_text(path.read_text(encoding="utf-8", errors="replace"), source)

        return self._parse_with_docling(path, source)

    def _parse_with_docling(self, path: Path, source: str) -> List[DocumentChunk]:
        """Use Docling to extract layout-aware text, section headers, and Markdown tables."""
        do_ocr = _pdf_needs_ocr(path) if path.suffix.lower() == ".pdf" else False
        converter = self._get_converter(do_ocr=do_ocr)
        result = converter.convert(str(path))
        doc = result.document

        chunks: List[DocumentChunk] = []
        current_section = "Introduction"
        text_buffer: List[str] = []
        buffer_page = 1
        chunk_idx = 0

        def flush_buffer() -> None:
            nonlocal chunk_idx, text_buffer
            if not text_buffer:
                return
            combined = "\n\n".join(text_buffer).strip()
            text_buffer = []
            if not combined:
                return
            for window in _split_with_overlap(combined, self.max_tokens, self.overlap_tokens):
                chunks.append(
                    DocumentChunk.create(
                        text=window,
                        source=source,
                        page=buffer_page,
                        section=current_section,
                        content_type="text",
                        chunk_index=chunk_idx,
                    )
                )
                chunk_idx += 1

        # Iterate Docling document elements in reading order
        for item, _level in doc.iterate_items():
            page_no = 1
            if getattr(item, "prov", None):
                first_prov = item.prov[0]
                page_no = int(getattr(first_prov, "page_no", 1) or 1)

            label = str(getattr(item, "label", "")).lower()

            # Section / title headers update metadata context and flush prior text
            if "section_header" in label or "title" in label:
                heading = getattr(item, "text", "").strip()
                if heading:
                    flush_buffer()
                    current_section = heading
                    buffer_page = page_no
                continue

            # Preserve tables intact as Markdown tables whenever possible
            if "table" in label and hasattr(item, "export_to_markdown"):
                flush_buffer()
                table_md = item.export_to_markdown(doc=doc).strip()
                if table_md:
                    for window in _split_with_overlap(table_md, self.max_tokens, self.overlap_tokens):
                        chunks.append(
                            DocumentChunk.create(
                                text=window,
                                source=source,
                                page=page_no,
                                section=current_section,
                                content_type="table",
                                chunk_index=chunk_idx,
                            )
                        )
                        chunk_idx += 1
                continue

            # Regular text / list items
            text = getattr(item, "text", "").strip()
            if not text:
                continue

            if page_no != buffer_page and text_buffer:
                flush_buffer()
            buffer_page = page_no
            text_buffer.append(text)

            if _estimate_tokens("\n\n".join(text_buffer)) >= self.max_tokens:
                flush_buffer()

        flush_buffer()

        # Drop tiny boilerplate/watermark fragments and merge chunks on the same page
        # when combined size stays within max_tokens so headers/names stay with their tables.
        cleaned = [c for c in chunks if len(c.text.strip()) >= 30 and "powered by tcpdf" not in c.text.lower()]
        if not cleaned:
            cleaned = chunks

        merged: List[DocumentChunk] = []
        for chunk in cleaned:
            if (
                merged
                and merged[-1].page == chunk.page
                and _estimate_tokens(merged[-1].text + "\n\n" + chunk.text) <= self.max_tokens
            ):
                combined_text = merged[-1].text + "\n\n" + chunk.text
                ctype = "table" if (merged[-1].content_type == "table" or chunk.content_type == "table") else "text"
                merged[-1] = DocumentChunk.create(
                    text=combined_text,
                    source=source,
                    page=chunk.page,
                    section=merged[-1].section if merged[-1].section != "Introduction" else chunk.section,
                    content_type=ctype,
                    chunk_index=merged[-1].chunk_index,
                )
            else:
                merged.append(chunk)
        chunks = merged

        # Fallback to full markdown export if item iteration yielded nothing
        if not chunks and hasattr(doc, "export_to_markdown"):
            logger.warning("Docling iterate_items returned 0 chunks for %s; falling back to markdown export", source)
            return self._parse_markdown_or_text(doc.export_to_markdown(), source)

        logger.info("Parsed %s into %d layout-aware chunks via Docling", source, len(chunks))
        return chunks

    def _parse_markdown_or_text(self, content: str, source: str) -> List[DocumentChunk]:
        """Parse Markdown/plain text preserving headings and Markdown table blocks."""
        chunks: List[DocumentChunk] = []
        current_section = "General"
        buffer: List[str] = []
        chunk_idx = 0

        # Split into page markers if present (form-feed or explicit ---page---)
        pages = re.split(r"\f", content)

        def flush(page_no: int) -> None:
            nonlocal chunk_idx, buffer
            if not buffer:
                return
            combined = "\n".join(buffer).strip()
            buffer = []
            if not combined:
                return
            for window in _split_with_overlap(combined, self.max_tokens, self.overlap_tokens):
                chunks.append(
                    DocumentChunk.create(
                        text=window,
                        source=source,
                        page=page_no,
                        section=current_section,
                        content_type="text",
                        chunk_index=chunk_idx,
                    )
                )
                chunk_idx += 1

        for page_idx, page_text in enumerate(pages, start=1):
            lines = page_text.splitlines()
            table_lines: List[str] = []

            for line in lines:
                stripped = line.strip()

                # Detect Markdown headings
                heading_match = re.match(r"^(#{1,6})\s+(.+)$", stripped)
                if heading_match:
                    if table_lines:
                        chunks.append(
                            DocumentChunk.create(
                                text="\n".join(table_lines),
                                source=source,
                                page=page_idx,
                                section=current_section,
                                content_type="table",
                                chunk_index=chunk_idx,
                            )
                        )
                        chunk_idx += 1
                        table_lines = []
                    flush(page_idx)
                    current_section = heading_match.group(2).strip()
                    continue

                # Detect Markdown table lines
                if stripped.startswith("|") and stripped.endswith("|"):
                    if buffer:
                        flush(page_idx)
                    table_lines.append(stripped)
                    continue
                elif table_lines:
                    table_md = "\n".join(table_lines)
                    table_lines = []
                    for window in _split_with_overlap(table_md, self.max_tokens, self.overlap_tokens):
                        chunks.append(
                            DocumentChunk.create(
                                text=window,
                                source=source,
                                page=page_idx,
                                section=current_section,
                                content_type="table",
                                chunk_index=chunk_idx,
                            )
                        )
                        chunk_idx += 1

                if not stripped:
                    if buffer and _estimate_tokens("\n".join(buffer)) >= self.max_tokens:
                        flush(page_idx)
                    continue

                buffer.append(stripped)
                if _estimate_tokens("\n".join(buffer)) >= self.max_tokens:
                    flush(page_idx)

            if table_lines:
                table_md = "\n".join(table_lines)
                for window in _split_with_overlap(table_md, self.max_tokens, self.overlap_tokens):
                    chunks.append(
                        DocumentChunk.create(
                            text=window,
                            source=source,
                            page=page_idx,
                            section=current_section,
                            content_type="table",
                            chunk_index=chunk_idx,
                        )
                    )
                    chunk_idx += 1
            flush(page_idx)

        logger.info("Parsed %s into %d chunks (Markdown/Text)", source, len(chunks))
        return chunks
