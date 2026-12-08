"""The normalized data model every connector produces and every later stage consumes."""

import hashlib
from dataclasses import dataclass, field
from datetime import UTC, datetime

PUBLIC = "public"


@dataclass
class Document:
    id: str
    source: str
    title: str
    text: str
    url: str = ""
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    acl: list[str] = field(default_factory=lambda: [PUBLIC])
    metadata: dict = field(default_factory=dict)

    @property
    def content_hash(self) -> str:
        """Changes whenever anything that affects the index changes -> drives incremental sync."""
        h = hashlib.sha256()
        for part in (self.title, self.text, self.url, ",".join(sorted(self.acl))):
            h.update(part.encode())
            h.update(b"\x00")
        return h.hexdigest()[:32]


@dataclass
class Chunk:
    id: str  # deterministic UUID (doc id + position) so re-indexing overwrites cleanly
    doc_id: str
    index: int
    text: str  # what the LLM reads
    embed_text: str  # what gets embedded: text + contextual header (title > section)
    section: str = ""


@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    source: str
    title: str
    url: str
    section: str
    text: str
    score: float
    updated_at: str = ""
