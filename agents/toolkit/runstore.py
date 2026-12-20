"""Redis connection and key names for swarm runs.

Everything a run needs while it is in flight lives in Redis, so any process can read, stream
and answer any run, and a restart doesn't lose it:

    run:<id>             hash    task, status, interactive, started, finished, result, todos,
                                    delegations
    run:<id>:events      stream  one entry per event (plan, tool, round, phase, asked, finished)
    run:<id>:pending     hash    question id -> {"text", "kind"} while a worker waits
    run:<id>:answer:<q>  list    the answer, pushed by whichever process receives it
    run:<id>:alive       string  heartbeat from the process executing the run
    chat:<key>           hash    run id, open question id, last stream id for one chat
    gpu:slot             lock    the team run that holds the GPU
    scheduler:leader     string  the process that runs APScheduler

Long-term data (memory, schedules, documents) stays out of Redis.
"""

from __future__ import annotations

import os
import socket
from functools import cache

import redis

REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
RUN_TTL = 24 * 3600  # a running or waiting run
KEEP_FINISHED = 3600  # a finished run stays readable this long
EVENTS_MAX = 5000  # stream entries kept per run (approximate trim)
HEARTBEAT = 30  # seconds without a heartbeat before a running run counts as lost
CHAT_TTL = 24 * 3600
SKIPPED = "\x00skipped"  # pushed instead of an answer when the user skips a question


@cache
def r() -> redis.Redis:
    """The shared client. decode_responses: str back, not bytes. No socket_timeout: BLPOP and
    XREAD block for minutes on purpose; health_check_interval re-checks idle connections."""
    return redis.Redis.from_url(REDIS_URL, decode_responses=True, health_check_interval=30)


def key(run_id: str, part: str = "") -> str:
    return f"run:{run_id}:{part}" if part else f"run:{run_id}"


def chat_state_key(chat: str) -> str:
    """chat.py's chat_key() makes the <chat> part from Open WebUI's headers."""
    return f"chat:{chat}"


def me() -> str:
    """Who holds a heartbeat or a leader key: host (container id) and process id."""
    return f"{socket.gethostname()}:{os.getpid()}"
