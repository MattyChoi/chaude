# Knowledge folder

Files placed in this folder are indexed by the `rag-ingest` service and become searchable
through the RAG API, the `-rag` model in Open WebUI, and the agents' `search_knowledge` tool.

## Supported file types

Markdown (.md), plain text (.txt, .rst), HTML (.html) and PDF (.pdf). Sub-folders are fine;
the folder path becomes part of the document id, e.g. `local:runbooks/billing.md`.

## How updates work

The ingest worker checks this folder every RAG_SYNC_INTERVAL seconds (15 minutes by default).
Edited files are re-indexed, unchanged files are skipped, and deleted files are removed from
the index. Run `make rag-sync` to sync immediately.

## Privacy

Everything in this folder except this README is git-ignored, so private documents never get
committed. By default local files are visible to every user (LOCAL_ACL=public).
