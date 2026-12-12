"""Text extraction from resumes and job descriptions (PDF / DOCX / TXT).

Objective 1 of the proposal: parse >= 95 % of test files successfully.
Scanned (image-only) PDFs are out of scope, so they raise a clear ParseError
instead of silently returning an empty string.
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import BinaryIO, Union

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}
MIN_TEXT_CHARS = 30  # below this we treat the file as empty / scanned


class ParseError(Exception):
    """Raised when a file cannot be turned into usable text."""


Source = Union[str, Path, bytes, BinaryIO]


def extract_text(source: Source, filename: str | None = None) -> str:
    """Return the plain text of a resume / job description.

    ``source`` may be a path, raw bytes, or a file-like object (e.g. a
    Streamlit ``UploadedFile``). When it is not a path, ``filename`` is used
    to decide the format.
    """
    data, name = _read_source(source, filename)
    ext = Path(name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ParseError(f"Unsupported file type '{ext}'. Use PDF, DOCX or TXT.")

    try:
        if ext == ".pdf":
            text = _pdf_to_text(data)
        elif ext == ".docx":
            text = _docx_to_text(data)
        else:
            text = _txt_to_text(data)
    except ParseError:
        raise
    except Exception as exc:  # corrupted file, wrong extension, ...
        raise ParseError(f"Could not read {name}: {exc}") from exc

    if len(text.strip()) < MIN_TEXT_CHARS:
        hint = " It may be a scanned image (out of scope)." if ext == ".pdf" else ""
        raise ParseError(f"No readable text found in {name}.{hint}")
    return text


def _read_source(source: Source, filename: str | None) -> tuple[bytes, str]:
    if isinstance(source, (str, Path)):
        path = Path(source)
        return path.read_bytes(), filename or path.name
    if isinstance(source, (bytes, bytearray)):
        if not filename:
            raise ValueError("filename is required when passing raw bytes")
        return bytes(source), filename
    # file-like object
    name = filename or getattr(source, "name", None)
    if not name:
        raise ValueError("filename is required for file-like objects without a name")
    data = source.read()
    if hasattr(source, "seek"):
        source.seek(0)
    return data, str(name)


def _pdf_to_text(data: bytes) -> str:
    try:
        from pypdf import PdfReader  # maintained successor of PyPDF2
    except ImportError:  # pragma: no cover - fallback for older setups
        from PyPDF2 import PdfReader  # type: ignore

    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:
            raise ParseError("PDF is password protected") from exc
    pages = [(page.extract_text() or "") for page in reader.pages]
    return "\n".join(pages)


def _docx_to_text(data: bytes) -> str:
    import docx  # python-docx

    document = docx.Document(io.BytesIO(data))
    parts = [p.text for p in document.paragraphs]
    # Many resume templates put skills/experience inside tables.
    for table in document.tables:
        for row in table.rows:
            cells = []
            for cell in row.cells:
                if cell.text not in cells:  # merged cells repeat their text
                    cells.append(cell.text)
            parts.append(" | ".join(cells))
    return "\n".join(parts)


def _txt_to_text(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-16", "cp1252", "latin-1"):
        try:
            text = data.decode(encoding)
            if "\x00" not in text:
                return text
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")
