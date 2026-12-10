# MCP servers for the agent swarm

Copy `mcp.example.json` to `mcp.json` here and edit it. The agents container mounts this
folder read-only at `/config`, so the agents can use these tools but can't change the list.
`mcp.json` is git-ignored because it may hold tokens.

Restart the agents after editing: `docker compose restart agents`.
Each server's tools appear as `mcp__<server>__<tool>`; workers find them with `search_tools`.
Add `"approve": true` to a server to require a person's OK for every call.
