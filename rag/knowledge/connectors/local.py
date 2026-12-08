"""Local folder connector: Markdown, text, HTML and PDF files (./knowledge on the host).

The simplest connector, and the one to start with: drop exported docs, runbooks or
READMEs into ./knowledge and they become searchable. It can also enumerate every
file cheaply, so deletions are reconciled exactly.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

from ..chunking import clean, html_to_text
from ..models import Document

EXTS = {".md", ".markdown", ".txt", ".rst", ".html", ".htm", ".pdf"}


def read_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        return clean("\n\n".join(p.extract_text() or "" for p in PdfReader(path).pages))
    raw = path.read_text(errors="replace")
    return html_to_text(raw) if path.suffix.lower() in {".html", ".htm"} else clean(raw)


class LocalConnector:
    name = "local"

    def __init__(self, root: str, acl: list[str] | None = None) -> None:
        self.root = Path(root)
        self.acl = acl or ["public"]

    def _files(self) -> list[Path]:
        if not self.root.exists():
            return []
        return sorted(
            p
            for p in self.root.rglob("*")
            if p.is_file() and p.suffix.lower() in EXTS and not p.name.startswith(".")
        )

    def _id(self, p: Path) -> str:
        return f"local:{p.relative_to(self.root).as_posix()}"

    def fetch(self, since: datetime | None) -> Iterator[Document]:
        for p in self._files():
            mtime = datetime.fromtimestamp(p.stat().st_mtime, UTC)
            if since and mtime <= since:
                continue
            text = read_text(p)
            if not text:
                continue
            first = next((ln for ln in text.splitlines() if ln.strip()), p.stem)
            title = (
                first.lstrip("# ").strip()[:120]
                if first.startswith("#")
                else p.stem.replace("_", " ")
            )
            yield Document(
                id=self._id(p),
                source=self.name,
                title=title,
                text=text,
                url=f"file://{p.relative_to(self.root).as_posix()}",
                updated_at=mtime,
                acl=self.acl,
                metadata={"path": p.relative_to(self.root).as_posix()},
            )

    def all_ids(self) -> set[str]:
        return {self._id(p) for p in self._files()}
