"""Slack connector: one Document per thread (root message + replies).

Unit of retrieval matters: single Slack messages are too small to answer anything,
whole channels too big. A thread is a natural "conversation about one thing".

Setup: create a Slack app with a bot token (xoxb-...) and scopes
channels:history, channels:read, groups:history, groups:read; invite the bot to
each channel you want indexed. API: https://api.slack.com/methods
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any

import httpx

from ..chunking import clean
from ..models import PUBLIC, Document
from .base import Http


class SlackConnector:
    name = "slack"

    def __init__(
        self,
        token: str,
        channels: list[str],
        workspace_url: str = "",
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.http = Http(
            "https://slack.com/api/",
            headers={"Authorization": f"Bearer {token}"},
            transport=transport,
        )
        self.channels, self.workspace_url = channels, workspace_url.rstrip("/")
        self._users: dict[str, str] = {}

    def _call(self, method: str, **params: Any) -> dict:
        data = self.http.get(method, params=params).json()
        if not data.get("ok"):
            raise RuntimeError(f"slack {method}: {data.get('error')}")
        return data

    def _paged(self, method: str, key: str, **params: Any) -> Iterator[dict]:
        cursor = None
        while True:
            data = self._call(method, limit=200, **({"cursor": cursor} if cursor else {}), **params)
            yield from data.get(key, [])
            cursor = (data.get("response_metadata") or {}).get("next_cursor")
            if not cursor:
                return

    def _user(self, uid: str | None) -> str:
        if not uid:
            return "bot"
        if uid not in self._users:
            try:
                u = self._call("users.info", user=uid)["user"]
                self._users[uid] = u.get("real_name") or u.get("name") or uid
            except RuntimeError:
                self._users[uid] = uid
        return self._users[uid]

    def fetch(self, since: datetime | None) -> Iterator[Document]:
        oldest = f"{since.timestamp():.6f}" if since else "0"
        for channel in self.channels:
            info = self._call("conversations.info", channel=channel)["channel"]
            # Private channels are visible only to members -> a group principal.
            acl = [f"group:slack:{channel}"] if info.get("is_private") else [PUBLIC]
            for msg in self._paged(
                "conversations.history", "messages", channel=channel, oldest=oldest
            ):
                if msg.get("subtype") in {
                    "channel_join",
                    "channel_leave",
                    "channel_topic",
                    "channel_purpose",
                }:
                    continue
                msgs = [msg]
                if msg.get("reply_count"):
                    msgs = list(
                        self._paged(
                            "conversations.replies", "messages", channel=channel, ts=msg["ts"]
                        )
                    )
                text = "\n\n".join(
                    f"{self._user(m.get('user'))}: {m.get('text', '')}" for m in msgs
                )
                latest = max(float(m.get("latest_reply", m["ts"])) for m in msgs)
                ts = msg["ts"]
                yield Document(
                    id=f"slack:{channel}:{ts}",
                    source=self.name,
                    title=f"#{info.get('name', channel)}: {clean(msg.get('text', ''))[:80]}",
                    text=clean(text),
                    url=f"{self.workspace_url}/archives/{channel}/p{ts.replace('.', '')}"
                    if self.workspace_url
                    else "",
                    updated_at=datetime.fromtimestamp(latest, UTC),
                    acl=acl,
                    metadata={"channel": info.get("name", channel), "replies": len(msgs) - 1},
                )

    def all_ids(self) -> None:
        # enumerating every thread is too expensive; rely on Slack retention + periodic rebuild
        return None
