"""Runs tests/swarms_check.py in its own process (it sets env vars read at import time)."""

import subprocess
import sys
from pathlib import Path


def test_swarms() -> None:
    script = Path(__file__).with_name("swarms_check.py")
    result = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=300, check=False
    )
    print(result.stdout)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    assert "ALL SWARM TESTS PASSED" in result.stdout
