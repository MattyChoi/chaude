"""Runs tests/redis_check.py in its own process (it sets env vars read at import time)."""

import subprocess
import sys
from pathlib import Path


def test_redis_run_state() -> None:
    script = Path(__file__).with_name("redis_check.py")
    result = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=300, check=False
    )
    print(result.stdout)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    assert "ALL REDIS TESTS PASSED" in result.stdout
