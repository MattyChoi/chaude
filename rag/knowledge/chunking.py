"""Document processing: clean -> split by structure -> pack into overlapping chunks.

Two techniques to remember:
  * Structure-aware splitting: never cut through a heading's section if avoidable,
    and keep paragraphs whole where they fit.
  * Contextual chunk headers: embed "Title > Section" together with the chunk, so a
    fragment like "Restart it with --force" still matches "how do I restart the
    billing worker". (Anthropic calls the LLM-written variant "contextual retrieval".)

TODO: Implement content hashing for chunks, so we can skip re-embedding unchanged chunks.
"""

from __future__ import annotations

import html
import re
import uuid

from rag.knowledge.models import Chunk, Document

_NS = uuid.UUID("8f9c0a52-1d6b-4a0c-9a43-5a2b1c7e9f10")
# Finding headers in markdown-ish text: 1-6 #, then whitespace, then the heading text.
_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
# Opening/closing code fence: 3+ backticks or tildes, up to 3 spaces of indent.
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")


def approx_tokens(text: str) -> int:
    return int(len(text.split()) * 1.33) + 1


def html_to_text(raw: str) -> str:
    """Good-enough HTML/Confluence-storage -> markdown-ish text, no dependencies."""
    s = re.sub(r"(?is)<(script|style).*?</\1>", "", raw)
    s = re.sub(
        r"(?i)<h([1-6])[^>]*>(.*?)</h\1>",
        lambda m: "\n" + "#" * int(m.group(1)) + " " + m.group(2) + "\n",
        s,
    )
    s = re.sub(r"(?i)<li[^>]*>", "\n- ", s)
    s = re.sub(r"(?i)<(br|/p|/div|/tr|/li|/h[1-6])[^>]*>", "\n", s)
    s = re.sub(r"(?i)<t[dh][^>]*>", " | ", s)
    s = re.sub(r"<[^>]+>", "", s)
    s = html.unescape(s)
    return clean(s)


def clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def sections(text: str) -> list[tuple[str, str]]:
    """Split markdown-ish text into (heading path, body) pairs."""
    out: list[tuple[str, str]] = []
    path: list[str] = []
    buf: list[str] = []

    def flush() -> None:
        body = "\n".join(buf).strip()
        if body:
            out.append((" > ".join(path), body))
        buf.clear()

    fence: str | None = None  # the opening fence while inside a code block

    for line in text.splitlines():
        f = _FENCE.match(line)
        if fence is None:
            if f and not (f.group(1)[0] == "`" and "`" in f.group(2)):
                fence = f.group(1)
                buf.append(line)
                continue
        else:
            # Close only on the same fence char, at least as long, with nothing after it.
            if (
                f
                and f.group(1)[0] == fence[0]
                and len(f.group(1)) >= len(fence)
                and not f.group(2).strip()
            ):
                fence = None
            buf.append(line)
            continue

        m = _HEADING.match(line)
        if m:
            flush()
            level = len(m.group(1))  # heading level
            path[:] = [*path[: level - 1], m.group(2).strip()]
        else:
            buf.append(line)

    flush()
    return out


def _pack(paragraphs: list[str], max_tokens: int, overlap_tokens: int) -> list[str]:
    """Pack paragraphs into overlapping chunks of at most max_tokens."""
    chunks: list[str] = []
    cur: list[str] = []
    cur_tokens = 0

    for p in paragraphs:
        t = approx_tokens(p)
        if t > max_tokens:
            # split on sentences first
            pieces = re.split(r"(?<=[.!?])\s+", p)
            if len(pieces) == 1:
                # split on words if necessary
                words = p.split()
                step = int(max_tokens / 1.33)
                pieces = [" ".join(words[i : i + step]) for i in range(0, len(words), step)]
            for chunk in _pack(pieces, max_tokens, overlap_tokens):
                chunks.append(chunk)
            continue
        if cur and cur_tokens + t > max_tokens:
            chunks.append("\n\n".join(cur))
            tail, tail_tokens = [], 0
            for p in reversed(cur):
                tail_tokens += approx_tokens(p)
                if tail_tokens > overlap_tokens:
                    break
                tail.insert(0, p)
            cur, cur_tokens = tail, sum(approx_tokens(p) for p in tail)
        cur.append(p)
        cur_tokens += t
    if cur:
        chunks.append("\n\n".join(cur))

    return chunks


def chunk_document(doc: Document, max_tokens: int = 350, overlap_tokens: int = 50) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section, body in sections(doc.text):
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        for piece in _pack(paragraphs, max_tokens, overlap_tokens):
            header = doc.title + (f" > {section}" if section else "")
            i = len(chunks)
            chunks.append(
                Chunk(
                    id=str(uuid.uuid5(_NS, f"{doc.id}#{i}")),
                    doc_id=doc.id,
                    index=i,
                    text=piece,
                    embed_text=f"{header}\n\n{piece}",
                    section=section,
                )
            )
    return chunks
