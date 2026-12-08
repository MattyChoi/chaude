"""Confluence Cloud and Jira Cloud connectors (Atlassian REST APIs, API-token auth).

Setup: create an API token at https://id.atlassian.com/manage-profile/security/api-tokens
and use it with the account's email (HTTP basic auth). Index with a service account
that can see exactly what you want searchable.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime
from typing import Any

import httpx

from rag.knowledge.chunking import clean, html_to_text
from rag.knowledge.connectors.base import Http
from rag.knowledge.models import Document


def _dt(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


class ConfluenceConnector:
    """Pages from the given spaces, via CQL search (incremental on lastmodified)."""

    name = "confluence"

    def __init__(
        self,
        base_url: str,
        email: str,
        token: str,
        spaces: list[str],
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base = base_url.rstrip("/")
        self.http = Http(self.base, auth=(email, token), transport=transport)
        self.spaces = spaces

    def fetch(self, since: datetime | None) -> Iterator[Document]:
        cql = "type=page"
        if self.spaces:
            cql += " AND space in (" + ",".join(f'"{s}"' for s in self.spaces) + ")"
        if since:
            cql += f' AND lastmodified >= "{since.strftime("%Y/%m/%d %H:%M")}"'
        cql += " ORDER BY lastmodified ASC"
        url, params = (
            "/wiki/rest/api/content/search",
            {
                "cql": cql,
                "limit": 50,
                "expand": "body.storage,version,space,ancestors",
            },
        )
        while url:
            data = self.http.get(url, params=params).json()
            for page in data.get("results", []):
                space = (page.get("space") or {}).get("key", "")
                crumbs = " / ".join(a.get("title", "") for a in page.get("ancestors", []))
                yield Document(
                    id=f"confluence:{page['id']}",
                    source=self.name,
                    title=page["title"],
                    text=html_to_text(page.get("body", {}).get("storage", {}).get("value", "")),
                    url=self.base + "/wiki" + page.get("_links", {}).get("webui", ""),
                    updated_at=_dt(page["version"]["when"]),
                    # Space-level ACL. Page-level restrictions need the restrictions API —
                    # until then, only index spaces whose audience is the whole space.
                    acl=[f"group:confluence:space:{space}"],
                    metadata={
                        "space": space,
                        "breadcrumbs": crumbs,
                        "version": page["version"].get("number"),
                    },
                )
            nxt = (data.get("_links") or {}).get("next")
            url, params = (nxt, None) if nxt else (None, None)
            if url and url.startswith("/rest"):
                url = "/wiki" + url

    def all_ids(self) -> None:
        return None


def adf_to_text(node: Any) -> str:
    """Jira descriptions/comments are Atlassian Document Format (JSON). Flatten to text."""
    if node is None:
        return ""
    if isinstance(node, str):
        return node
    if isinstance(node, list):
        return "".join(adf_to_text(n) for n in node)
    t = node.get("type")
    if t == "text":
        return node.get("text", "")
    if t == "hardBreak":
        return "\n"
    inner = adf_to_text(node.get("content", []))
    if t == "heading":
        return "\n" + "#" * node.get("attrs", {}).get("level", 2) + " " + inner + "\n"
    if t in {"paragraph", "codeBlock", "blockquote"}:
        return inner + "\n\n"
    if t == "listItem":
        return "- " + inner.strip() + "\n"
    return inner


class JiraConnector:
    """Issues (summary + description + comments) from the given projects."""

    name = "jira"

    def __init__(
        self,
        base_url: str,
        email: str,
        token: str,
        projects: list[str],
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base = base_url.rstrip("/")
        self.http = Http(self.base, auth=(email, token), transport=transport)
        self.projects = projects

    def fetch(self, since: datetime | None) -> Iterator[Document]:
        clauses = []
        if self.projects:
            clauses.append("project in (" + ",".join(self.projects) + ")")
        if since:
            clauses.append(f'updated >= "{since.strftime("%Y-%m-%d %H:%M")}"')
        jql = " AND ".join(clauses) + " ORDER BY updated ASC"
        token = None
        while True:
            params = {
                "jql": jql,
                "maxResults": 100,
                "fields": "summary,description,comment,updated,project,status,issuetype,assignee",
            }
            if token:
                params["nextPageToken"] = token
            # /search/jql is the current paginated search endpoint (the old /search was retired)
            data = self.http.get("/rest/api/3/search/jql", params=params).json()
            for issue in data.get("issues", []):
                f = issue["fields"]
                key, project = issue["key"], (f.get("project") or {}).get("key", "")
                comments = (f.get("comment") or {}).get("comments", [])
                parts = [
                    f"Status: {(f.get('status') or {}).get('name', '')} · Type: "
                    f"{(f.get('issuetype') or {}).get('name', '')} · Assignee: "
                    f"{(f.get('assignee') or {}).get('displayName', 'unassigned')}",
                    "## Description",
                    adf_to_text(f.get("description")),
                ]
                if comments:
                    parts.append("## Comments")
                    for c in comments:
                        author = (c.get("author") or {}).get("displayName", "?")
                        parts.append(f"{author}: {adf_to_text(c.get('body'))}")
                yield Document(
                    id=f"jira:{key}",
                    source=self.name,
                    title=f"{key}: {f.get('summary', '')}",
                    text=clean("\n\n".join(parts)),
                    url=f"{self.base}/browse/{key}",
                    updated_at=_dt(f["updated"].replace("+0000", "+00:00")),
                    acl=[f"group:jira:project:{project}"],
                    metadata={
                        "project": project,
                        "status": (f.get("status") or {}).get("name", ""),
                    },
                )
            token = data.get("nextPageToken")
            if data.get("isLast", True) or not token:
                return

    def all_ids(self) -> None:
        return None
