"""Every built-in swarm. Importing this package registers them with the factory
(agents/toolkit/factory.py). To add a swarm: write agents/swarms/<name>/spec.py with a
register(SwarmSpec(...)) call, then import it here."""

from agents.swarms.research.spec import RESEARCH

__all__ = ["RESEARCH"]
