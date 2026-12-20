"""What a swarm is: the declarative half of the swarm factory.

A SwarmSpec says everything that makes one swarm different from another: its name, what it is
for (the chat router reads the description), which pattern builds its graph, its roles with
their prompts and tools, its limits, and which tools need a person's approval. Everything that
is the same for every swarm (Redis run state, the tool loop, approvals, resume, the chat front)
lives in the runtime and reads the spec.

Specs are plain frozen dataclasses: typed, cheap to build in tests, and checked once by
factory.register() when the process starts.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from agents.toolkit.common import (
    MAX_DELEGATIONS,
    MAX_REVISIONS,
    MAX_ROUNDS,
    MAX_TOOL_STEPS,
    MAX_WORKERS,
)


@dataclass(frozen=True)
class RoleSpec:
    """One kind of worker: its system prompt and the tools it starts with. Every other tool
    in the registry stays reachable through search_tools / load_tools."""

    prompt: str
    tools: tuple[str, ...]
    temperature: float = 0.6
    max_tokens: int = 2048


@dataclass(frozen=True)
class SwarmSpec:
    name: str  # unique; also the run's swarm and part of the chat model name
    description: str  # one or two sentences: what this swarm is for (the router reads it)
    pattern: str  # which graph builder: "team" or "assistant"
    roles: Mapping[str, RoleSpec]
    # Pattern-specific prompts by name. The team pattern uses planner, review, synth, critic.
    prompts: Mapping[str, str] = field(default_factory=dict)
    core_tools: tuple[str, ...] = ()  # every role also starts with these
    common_rules: str = ""  # appended to every role's prompt
    default_role: str = ""  # used when a plan can't be read; default: the first role
    # Limits. Defaults come from the environment, so .env settings keep working.
    max_workers: int = MAX_WORKERS
    max_rounds: int = MAX_ROUNDS
    max_revisions: int = MAX_REVISIONS
    max_tool_steps: int = MAX_TOOL_STEPS
    max_delegations: int = MAX_DELEGATIONS
    uses_gpu_slot: bool = True

    @property
    def fallback_role(self) -> str:
        return self.default_role or next(iter(self.roles))

    def starting_tools(self, role: str, depth: int = 0) -> list[str]:
        """The role's tools plus the core tools. Helpers (depth >= 1) can't delegate."""
        names = [*self.roles[role].tools, *self.core_tools]
        return [n for n in dict.fromkeys(names) if not (depth and n == "delegate")]

    def tool_names(self) -> set[str]:
        """Every tool this spec names, for the startup check in factory.register()."""
        return {t for r in self.roles.values() for t in r.tools} | set(self.core_tools)
