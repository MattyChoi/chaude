"""Google Drive connector: Docs, Slides, Sheets, text and PDFs under given folders.

Auth: a Google Cloud service account (JSON key) with the Drive API enabled. Share
the folders you want indexed with the service account's email (Viewer), or use
domain-wide delegation for a whole Workspace. Scope: drive.readonly.

ACLs come from each file's sharing permissions, so search results respect who
could open the file in Drive. If permissions aren't visible, the file is indexed
as restricted ("fail closed") rather than public.
"""

from __future__ import annotations

import io
from collections.abc import Iterator
from datetime import datetime

import httpx

from ..chunking import clean
from ..models import PUBLIC, Document
from .base import Http

API = "https://www.googleapis.com/drive/v3/"
FOLDER = "application/vnd.google-apps.folder"
EXPORT = {
    "application/vnd.google-apps.document": "text/plain",
    "application/vnd.google-apps.presentation": "text/plain",
    "application/vnd.google-apps.spreadsheet": "text/csv",
}
DOWNLOAD = {"text/plain", "text/markdown", "text/csv", "application/pdf"}
FIELDS = (
    "nextPageToken,"
    "files(id,name,mimeType,modifiedTime,webViewLink,permissions(type,emailAddress,domain))"
)


def acl_from_permissions(perms: list[dict] | None) -> list[str]:
    if not perms:
        return ["group:gdrive:restricted"]
    out = []
    for p in perms:
        t = p.get("type")
        if t == "anyone":
            out.append(PUBLIC)
        elif t == "domain" and p.get("domain"):
            out.append(f"domain:{p['domain']}")
        elif t in {"user", "group"} and p.get("emailAddress"):
            out.append(f"{t}:{p['emailAddress'].lower()}")
    return sorted(set(out)) or ["group:gdrive:restricted"]


class DriveConnector:
    name = "gdrive"

    def __init__(
        self,
        folder_ids: list[str],
        service_account_file: str | None = None,
        token: str | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.folder_ids = folder_ids
        self._creds = None
        if service_account_file:
            from google.oauth2 import service_account

            self._creds = service_account.Credentials.from_service_account_file(
                service_account_file, scopes=["https://www.googleapis.com/auth/drive.readonly"]
            )
        self._static_token = token
        self.http = Http(API, transport=transport)

    def _headers(self) -> dict:
        if self._creds is not None:
            if not self._creds.valid:
                from google.auth.transport.requests import Request

                self._creds.refresh(Request())
            return {"Authorization": f"Bearer {self._creds.token}"}
        return {"Authorization": f"Bearer {self._static_token}"}

    def _list(self, q: str) -> Iterator[dict]:
        token = None
        while True:
            params = {
                "q": q,
                "fields": FIELDS,
                "pageSize": 100,
                "supportsAllDrives": "true",
                "includeItemsFromAllDrives": "true",
            }
            if token:
                params["pageToken"] = token
            data = self.http.get("files", params=params, headers=self._headers()).json()
            yield from data.get("files", [])
            token = data.get("nextPageToken")
            if not token:
                return

    def _text(self, f: dict) -> str:
        mt = f["mimeType"]
        if mt in EXPORT:
            r = self.http.get(
                f"files/{f['id']}/export", params={"mimeType": EXPORT[mt]}, headers=self._headers()
            )
            return clean(r.text)
        if mt in DOWNLOAD:
            r = self.http.get(
                f"files/{f['id']}",
                params={"alt": "media", "supportsAllDrives": "true"},
                headers=self._headers(),
            )
            if mt == "application/pdf":
                from pypdf import PdfReader

                return clean(
                    "\n\n".join(
                        p.extract_text() or "" for p in PdfReader(io.BytesIO(r.content)).pages
                    )
                )
            return clean(r.text)
        return ""  # images, videos, etc. are skipped

    def _walk(self, since: datetime | None) -> Iterator[dict]:
        """Breadth-first through folders; files filtered by modifiedTime when incremental."""
        queue, seen = list(self.folder_ids), set()
        while queue:
            folder = queue.pop(0)
            if folder in seen:
                continue
            seen.add(folder)
            base = f"'{folder}' in parents and trashed = false"
            for sub in self._list(f"{base} and mimeType = '{FOLDER}'"):
                queue.append(sub["id"])
            q = f"{base} and mimeType != '{FOLDER}'"
            if since:
                q += f" and modifiedTime > '{since.strftime('%Y-%m-%dT%H:%M:%S')}'"
            yield from self._list(q)

    def fetch(self, since: datetime | None) -> Iterator[Document]:
        for f in self._walk(since):
            text = self._text(f)
            if not text:
                continue
            yield Document(
                id=f"gdrive:{f['id']}",
                source=self.name,
                title=f["name"],
                text=text,
                url=f.get("webViewLink", ""),
                updated_at=datetime.fromisoformat(f["modifiedTime"].replace("Z", "+00:00")),
                acl=acl_from_permissions(f.get("permissions")),
                metadata={"mimeType": f["mimeType"]},
            )

    def all_ids(self) -> set[str]:
        return {f"gdrive:{f['id']}" for f in self._walk(None)}
