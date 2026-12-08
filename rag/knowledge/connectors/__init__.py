"""Build the enabled connectors from environment variables.

A connector is enabled when its credentials are present, so an empty .env indexes
only ./knowledge (the local folder), and each SaaS source switches on by adding
its token — no code changes.
"""

from __future__ import annotations

import os
from pathlib import Path

from rag.knowledge.connectors.atlassian import ConfluenceConnector, JiraConnector
from rag.knowledge.connectors.base import Connector
from rag.knowledge.connectors.gdrive import DriveConnector
from rag.knowledge.connectors.local import LocalConnector
from rag.knowledge.connectors.slack import SlackConnector


def _list(name: str) -> list[str]:
    return [x.strip() for x in os.environ.get(name, "").split(",") if x.strip()]


def enabled_connectors() -> list[Connector]:
    env = os.environ.get
    out: list[Connector] = [
        LocalConnector(env("LOCAL_KNOWLEDGE_DIR", "/data/knowledge"), _list("LOCAL_ACL") or None)
    ]
    if (slack_token := env("SLACK_BOT_TOKEN")) and (channels := _list("SLACK_CHANNELS")):
        out.append(SlackConnector(slack_token, channels, env("SLACK_WORKSPACE_URL", "")))
    if (confluence_url := env("CONFLUENCE_URL")) and (
        confluence_token := env("CONFLUENCE_API_TOKEN")
    ):
        out.append(
            ConfluenceConnector(
                confluence_url,
                env("ATLASSIAN_EMAIL", ""),
                confluence_token,
                _list("CONFLUENCE_SPACES"),
            )
        )
    if (jira_url := env("JIRA_URL")) and (jira_token := env("JIRA_API_TOKEN")):
        out.append(
            JiraConnector(
                jira_url,
                env("ATLASSIAN_EMAIL", ""),
                jira_token,
                _list("JIRA_PROJECTS"),
            )
        )
    if (
        (folder_ids := _list("GDRIVE_FOLDER_IDS"))
        and (sa_file := env("GDRIVE_SERVICE_ACCOUNT_FILE"))
        and Path(sa_file).exists()
    ):
        out.append(DriveConnector(folder_ids, sa_file))
    return out


__all__ = [
    "ConfluenceConnector",
    "Connector",
    "DriveConnector",
    "JiraConnector",
    "LocalConnector",
    "SlackConnector",
    "enabled_connectors",
]
