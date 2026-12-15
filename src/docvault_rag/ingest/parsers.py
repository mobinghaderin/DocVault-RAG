"""Parsers: raw bytes in, a title plus a list of structured blocks out.

Each format keeps the structure that matters for retrieval and citations: page numbers
for PDFs, heading breadcrumbs for Markdown and HTML. PDF text extraction needs the most
care, because a PDF stores positioned glyphs, not paragraphs: lines are hard-wrapped,
words are hyphenated across lines, and running headers, footers and page numbers repeat
on every page.
"""

from __future__ import annotations

import io
import re
from collections import Counter
from html.parser import HTMLParser
from pathlib import PurePath
from typing import ClassVar

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from docvault_rag.ingest.types import Block, ParsedDocument


class UnsupportedDocumentError(ValueError):
    """The input cannot be turned into text (wrong type, encrypted, scanned, empty)."""


MIME_BY_SUFFIX = {
    ".pdf": "application/pdf",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".html": "text/html",
    ".htm": "text/html",
    ".txt": "text/plain",
}


def detect_mime(filename: str, data: bytes, declared: str | None = None) -> str:
    """Trust magic bytes first, then the extension, then the declared content type."""
    if data.startswith(b"%PDF-"):
        return "application/pdf"
    suffix = PurePath(filename).suffix.lower()
    if suffix in MIME_BY_SUFFIX:
        return MIME_BY_SUFFIX[suffix]
    if declared and declared.split(";")[0].strip() in MIME_BY_SUFFIX.values():
        return declared.split(";")[0].strip()
    raise UnsupportedDocumentError(f"unsupported file type: {filename!r}")


def parse(filename: str, data: bytes, mime_type: str | None = None) -> ParsedDocument:
    mime = detect_mime(filename, data, mime_type)
    fallback_title = PurePath(filename).stem.replace("_", " ").replace("-", " ").strip()
    if mime == "application/pdf":
        doc = parse_pdf(data, fallback_title)
    else:
        text = _decode(data)
        if mime == "text/markdown":
            doc = parse_markdown(text, fallback_title)
        elif mime == "text/html":
            doc = parse_html(text, fallback_title)
        else:
            doc = parse_text(text, fallback_title)
    if not any(b.text.strip() for b in doc.blocks):
        raise UnsupportedDocumentError("document contains no extractable text")
    return doc


def _decode(data: bytes) -> str:
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")


# ---- plain text -----------------------------------------------------------------------------

_BLANK_LINES = re.compile(r"\n\s*\n")


def _paragraphs(text: str) -> list[str]:
    paras = (re.sub(r"[ \t]*\n[ \t]*", " ", p).strip() for p in _BLANK_LINES.split(text))
    return [re.sub(r"[ \t]{2,}", " ", p) for p in paras if p]


def parse_text(text: str, title: str) -> ParsedDocument:
    return ParsedDocument(
        title=title, mime_type="text/plain", blocks=[Block(p) for p in _paragraphs(text)]
    )


# ---- markdown -------------------------------------------------------------------------------

_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_MD_FENCE = re.compile(r"^(```|~~~)")
# Blocks whose line breaks carry meaning: code, lists, tables, quotes.
_MD_STRUCTURED = re.compile(r"^\s*(```|~~~|[-*+] |\d+[.)] |\||>)", re.M)


def parse_markdown(text: str, fallback_title: str) -> ParsedDocument:
    """Split on headings and blank lines; keep code fences and lists intact."""
    blocks: list[Block] = []
    stack: list[tuple[int, str]] = []
    title: str | None = None
    buffer: list[str] = []
    in_fence = False

    def flush() -> None:
        body = "\n".join(buffer).strip()
        if not _MD_STRUCTURED.search(body):
            body = re.sub(r"\s*\n\s*", " ", body)  # unwrap soft line breaks in prose
        buffer.clear()
        if body:
            blocks.append(Block(body, headings=tuple(h for _, h in stack)))

    for line in text.splitlines():
        if _MD_FENCE.match(line.strip()):
            in_fence = not in_fence
            buffer.append(line)
            continue
        heading = None if in_fence else _MD_HEADING.match(line)
        if heading:
            flush()
            level, name = len(heading.group(1)), heading.group(2).strip()
            if level == 1 and title is None:
                title = name
                continue
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, name))
        elif not line.strip() and not in_fence:
            flush()
        else:
            buffer.append(line)
    flush()
    return ParsedDocument(title=title or fallback_title, mime_type="text/markdown", blocks=blocks)


# ---- html -----------------------------------------------------------------------------------


class _HTMLBlocks(HTMLParser):
    BLOCK_TAGS = frozenset(
        [
            "p",
            "li",
            "td",
            "th",
            "pre",
            "blockquote",
            "div",
            "section",
            "article",
            "br",
            "tr",
            "dd",
            "dt",
        ]
    )
    SKIP_TAGS = frozenset(
        ["script", "style", "noscript", "template", "svg", "nav", "footer", "head"]
    )
    HEADINGS: ClassVar[dict[str, int]] = {f"h{i}": i for i in range(1, 7)}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[Block] = []
        self.title: str | None = None
        self._stack: list[tuple[int, str]] = []
        self._text: list[str] = []
        self._skip = 0
        self._heading: int | None = None
        self._in_title = False

    def _flush(self) -> None:
        text = re.sub(r"\s+", " ", "".join(self._text)).strip()
        self._text.clear()
        if not text:
            return
        if self._heading is not None:
            level = self._heading
            if level == 1 and (self.title is None or text == self.title):
                self.title = self.title or text
                return
            while self._stack and self._stack[-1][0] >= level:
                self._stack.pop()
            self._stack.append((level, text))
        else:
            self.blocks.append(Block(text, headings=tuple(h for _, h in self._stack)))

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self.SKIP_TAGS:
            self._skip += 1
        elif tag == "title":
            self._in_title = True
        elif tag in self.HEADINGS:
            self._flush()
            self._heading = self.HEADINGS[tag]
        elif tag in self.BLOCK_TAGS:
            self._flush()

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIP_TAGS:
            self._skip = max(0, self._skip - 1)
        elif tag == "title":
            self._in_title = False
        elif tag in self.HEADINGS:
            self._flush()
            self._heading = None
        elif tag in self.BLOCK_TAGS:
            self._flush()

    def handle_data(self, data: str) -> None:
        if self._in_title and self.title is None:
            self.title = data.strip() or None
        elif not self._skip:
            self._text.append(data)


def parse_html(text: str, fallback_title: str) -> ParsedDocument:
    parser = _HTMLBlocks()
    parser.feed(text)
    parser.close()
    parser._flush()
    return ParsedDocument(
        title=parser.title or fallback_title, mime_type="text/html", blocks=parser.blocks
    )


# ---- pdf ------------------------------------------------------------------------------------

_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_DIGITS = re.compile(r"\d+")
_SENTENCE_END = re.compile(r"[.!?:;)\]\"”]$")


def parse_pdf(data: bytes, fallback_title: str) -> ParsedDocument:
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise UnsupportedDocumentError("PDF is password protected")
        pages = [page.extract_text() or "" for page in reader.pages]
    except PdfReadError as exc:
        raise UnsupportedDocumentError(f"unreadable PDF: {exc}") from exc

    if not any(p.strip() for p in pages):
        raise UnsupportedDocumentError("PDF has no text layer (scanned image?); OCR it first")

    page_lines = [[ln.strip() for ln in p.splitlines()] for p in pages]
    furniture = _repeated_furniture(page_lines)

    blocks: list[Block] = []
    stack: list[tuple[int, str]] = []  # heading breadcrumb, carried across pages
    for number, lines in enumerate(page_lines, start=1):
        kept = [
            ln for ln in lines if _furniture_key(ln) not in furniture and not _is_page_number(ln)
        ]
        for kind, text in _pdf_paragraphs("\n".join(kept)):
            if kind == "heading":
                level = _heading_level(text)
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, text))
            else:
                blocks.append(Block(text, page=number, headings=tuple(h for _, h in stack)))

    meta = reader.metadata
    title = (
        (meta.title if meta and meta.title else "").strip()
        or _first_line_title(blocks)
        or fallback_title
    )
    return ParsedDocument(
        title=title, mime_type="application/pdf", blocks=blocks, page_count=len(pages)
    )


def _furniture_key(line: str) -> str:
    """Running headers/footers often differ only by the page number."""
    return _DIGITS.sub("#", line.lower()).strip()


def _is_page_number(line: str) -> bool:
    return bool(re.fullmatch(r"(page\s*)?\d{1,4}(\s*(of|/)\s*\d{1,4})?", line.strip(), re.I))


def _repeated_furniture(page_lines: list[list[str]], edge: int = 2) -> set[str]:
    """Lines near the top or bottom of the page that repeat on most pages."""
    if len(page_lines) < 3:
        return set()
    counts: Counter[str] = Counter()
    for lines in page_lines:
        nonempty = [ln for ln in lines if ln]
        candidates = {_furniture_key(ln) for ln in nonempty[:edge] + nonempty[-edge:]}
        counts.update(k for k in candidates if k)
    threshold = max(3, int(0.6 * len(page_lines)))
    return {line for line, n in counts.items() if n >= threshold}


_NUMBERED_HEADING = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+[A-Z]")


def _heading_level(text: str) -> int:
    m = _NUMBERED_HEADING.match(text)
    return m.group(1).count(".") + 1 if m else 1


def _looks_like_heading(line: str, typical: int) -> bool:
    """Short, no closing punctuation, and either numbered ("2.1 Scope") or Title Case."""
    if len(line) > max(60, 0.6 * typical) or _SENTENCE_END.search(line) or line.endswith(","):
        return False
    if _NUMBERED_HEADING.match(line):
        return True
    words = [w for w in re.findall(r"[A-Za-z][\w'-]*", line)]
    small = {"a", "an", "and", "the", "of", "for", "in", "on", "to", "with", "or"}
    return bool(words) and all(w[0].isupper() or w in small for w in words) and len(words) <= 8


def _pdf_paragraphs(text: str) -> list[tuple[str, str]]:
    """Undo hard wraps: join lines inside a paragraph, keep real paragraph breaks.

    Returns ("heading" | "text", content) pairs. A line ends its paragraph when it is
    followed by a blank line, or when it finishes a sentence and is clearly shorter than
    the page's typical line (the ragged last line of a paragraph). A short title-like line
    on its own is a heading.
    """
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.split("\n")]
    lengths = sorted(len(ln) for ln in lines if ln)
    typical = lengths[len(lengths) // 2] if lengths else 0
    out: list[tuple[str, str]] = []
    current: list[str] = []

    def flush() -> None:
        if current:
            out.append(("text", " ".join(current)))
            current.clear()

    for line in lines:
        if not line:
            flush()
            continue
        if not current and _looks_like_heading(line, typical):
            out.append(("heading", line))
            continue
        current.append(line)
        if _SENTENCE_END.search(line) and len(line) < 0.85 * typical:
            flush()
    flush()
    return out


def _first_line_title(blocks: list[Block]) -> str | None:
    if blocks and blocks[0].headings:
        return blocks[0].headings[0]
    return None
