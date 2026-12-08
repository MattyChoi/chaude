"""Connector contract + a HTTP client shared by all SaaS connectors."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from datetime import datetime
from typing import Any, Protocol

import httpx
from httpx._types import AuthTypes

from rag.knowledge.models import Document

logger = logging.getLogger("rags.connectors")


class Connector(Protocol):
    name: str

    def fetch(self, since: datetime | None) -> Iterator[Document]:
        """Yield documents created/changed after `since` (None = everything)."""
        ...

    def all_ids(self) -> set[str] | None:
        """Every doc id that currently exists, for deletion reconciliation.
        Return None when enumerating is too expensive for this source."""
        ...


class Http:
    """httpx wrapper: retries 429/5xx with Retry-After / exponential backoff.
    SaaS APIs rate-limit aggressively (Slack: tiered per-method limits; Atlassian:
    cost-based; Google: per-user quotas) — a production connector must back off."""

    def __init__(
        self,
        base_url: str = "",
        headers: dict | None = None,
        auth: AuthTypes | None = None,
        transport: httpx.BaseTransport | None = None,
        retries: int = 5,
    ) -> None:
        self.c = httpx.Client(
            base_url=base_url,
            headers=headers or {},
            auth=auth,
            timeout=60,
            transport=transport,
            follow_redirects=True,
        )
        self.retries = retries

    def get(self, url: str, **kwargs: Any) -> httpx.Response:
        for attempt in range(self.retries + 1):
            r = self.c.get(url, **kwargs)
            if r.status_code == 429 or r.status_code >= 500:
                if attempt == self.retries:
                    r.raise_for_status()
                wait = float(r.headers.get("Retry-After", 2**attempt))
                logger.warning("%s %s -> %s; retrying in %.0fs", "GET", url, r.status_code, wait)
                time.sleep(min(wait, 60))
                continue
            r.raise_for_status()
            return r
        raise RuntimeError("unreachable")
