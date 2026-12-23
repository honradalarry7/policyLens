"""Document parsing and section-aware chunking."""

import re
from dataclasses import asdict, dataclass
from pathlib import Path

SUPPORTED = {".pdf", ".txt", ".md"}

_HEADING = re.compile(
    r"^(?:(?i:section|article|part|clause|endorsement)\s+[\w.]+.*"
    r"|\d+(?:\.\d+)*\.?\s+[A-Z].{0,80})$"
)


@dataclass
class Chunk:
    id: str
    doc_id: str
    doc_name: str
    page: int
    section: str
    text: str

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def context_text(self) -> str:
        """Text used for indexing: the chunk prefixed with where it came from."""
        head = f"{self.doc_name} | {self.section}" if self.section else self.doc_name
        return f"{head}\n{self.text}"


def extract_pages(path: Path) -> list[tuple[int, str]]:
    """Return [(page_number, text)] for a PDF or plain-text file."""
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError(f"Unsupported file type: {suffix}")
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages = [(i, p.extract_text() or "") for i, p in enumerate(reader.pages, 1)]
    else:
        raw = path.read_text(encoding="utf-8", errors="replace")
        pages = list(enumerate(raw.split("\f"), 1))  # form feed = page break
    return [(n, t) for n, t in pages if t.strip()]


def is_heading(line: str) -> bool:
    line = line.strip()
    if not line or len(line.split()) > 12 or line.endswith((".", ",", ";")):
        return False
    if line.isupper():
        return len(line) > 3
    return bool(_HEADING.match(line)) and not line[0].islower() and line != line.lower()


def _windows(words: list[str], size: int, overlap: int):
    step = max(1, size - overlap)
    for start in range(0, len(words), step):
        yield words[start : start + size]
        if start + size >= len(words):
            break


def chunk_pages(
    doc_id: str,
    doc_name: str,
    pages: list[tuple[int, str]],
    size: int = 180,
    overlap: int = 40,
) -> list[Chunk]:
    """Split pages into overlapping word windows that never cross a section heading."""
    chunks: list[Chunk] = []
    section = ""

    def flush(page: int, sec: str, words: list[str]) -> None:
        for window in _windows(words, size, overlap):
            chunks.append(
                Chunk(f"{doc_id}:{len(chunks)}", doc_id, doc_name, page, sec, " ".join(window))
            )

    for page, text in pages:
        words: list[str] = []
        for line in text.splitlines():
            if is_heading(line):
                if words:
                    flush(page, section, words)
                    words = []
                section = line.strip()
            else:
                words.extend(line.split())
        if words:
            flush(page, section, words)
    return chunks
