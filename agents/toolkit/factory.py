"""The swarm factory: register specs, and turn a spec into a compiled LangGraph graph.

    register(spec)            check the spec and add it to SWARMS (done by each swarm module)
    get_swarm(name)           the registered spec; loads the built-in swarms on first use
    build_swarm(spec, cp)     the compiled graph, built by the spec's pattern

A pattern is a function (spec, checkpointer) -> compiled graph. Adding a new shape of swarm
means adding one entry to PATTERNS; adding a new swarm of an existing shape means writing one
spec under agents/swarms/ and importing it in agents/swarms/__init__.py.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph

from agents.toolkit.patterns import team
from agents.toolkit.spec import SwarmSpec
from agents.toolkit.tools.registry import REGISTRY

Graph = CompiledStateGraph[Any, Any, Any, Any]
Pattern = Callable[[SwarmSpec, BaseCheckpointSaver[Any] | None], Graph]

PATTERNS: dict[str, Pattern] = {
    "team": team.build,
}
SWARMS: dict[str, SwarmSpec] = {}
DEFAULT_SWARM = "research"  # used where no swarm is named yet (POST /run, old schedules)


def register(spec: SwarmSpec) -> SwarmSpec:
    """Add a spec to SWARMS after checking it, so a typo fails at startup, not mid-run."""
    if spec.pattern not in PATTERNS:
        raise ValueError(f"swarm {spec.name}: unknown pattern {spec.pattern!r}")
    if not spec.roles:
        raise ValueError(f"swarm {spec.name}: needs at least one role")
    if spec.default_role and spec.default_role not in spec.roles:
        raise ValueError(f"swarm {spec.name}: default_role {spec.default_role!r} isn't a role")
    if unknown := spec.tool_names() - REGISTRY.keys():
        raise ValueError(f"swarm {spec.name}: unknown tools {sorted(unknown)}")
    if spec.name in SWARMS and SWARMS[spec.name] is not spec:
        raise ValueError(f"swarm {spec.name} is registered twice")
    SWARMS[spec.name] = spec
    return spec


def get_swarm(name: str) -> SwarmSpec:
    if name not in SWARMS:
        importlib.import_module("agents.swarms")  # registers the built-in swarms
    try:
        return SWARMS[name]
    except KeyError:
        raise KeyError(f"no swarm named {name!r}; registered: {sorted(SWARMS)}") from None


def build_swarm(spec: SwarmSpec, checkpointer: BaseCheckpointSaver[Any] | None = None) -> Graph:
    """The spec's graph. With a checkpointer, state is saved after every node under the run's
    thread_id, and invoke(None, config) resumes a run from its last save."""
    return PATTERNS[spec.pattern](spec, checkpointer)
