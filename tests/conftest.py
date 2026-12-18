"""Session fixture: a throwaway Redis for the agent tests (run state lives in Redis).

If REDIS_URL is already set, the tests use it as is and never flush it. Otherwise a
REDIS_IMAGE container is started on a free localhost port and removed at the end; the check
scripts may flush that one (REDIS_FLUSH_OK=1) because nothing else uses it.
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import time
from collections.abc import Iterator

import pytest

REDIS_IMAGE = "redis:8.12"  # the version docker-compose.yml runs; heartbeats need SET IFEQ


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port: int = s.getsockname()[1]
        return port


@pytest.fixture(scope="session", autouse=True)
def redis_for_tests() -> Iterator[None]:
    if os.environ.get("REDIS_URL") or not shutil.which("docker"):
        yield  # use the given Redis; without one or docker, Redis-backed tests fail loudly
        return
    import redis

    name, port = f"chaude-test-redis-{os.getpid()}", _free_port()
    publish = f"127.0.0.1:{port}:6379"
    subprocess.run(
        ["docker", "run", "-d", "--rm", "--name", name, "-p", publish, REDIS_IMAGE],
        check=True,
        capture_output=True,
    )
    url = f"redis://127.0.0.1:{port}/0"
    try:
        client = redis.Redis.from_url(url)
        for _ in range(100):
            try:
                if client.ping():
                    break
            except redis.ConnectionError:
                time.sleep(0.1)
        os.environ.update(REDIS_URL=url, REDIS_FLUSH_OK="1")
        yield
    finally:
        os.environ.pop("REDIS_URL", None)
        os.environ.pop("REDIS_FLUSH_OK", None)
        subprocess.run(["docker", "rm", "-f", name], check=False, capture_output=True)
