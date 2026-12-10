"""Runs tests/agent_tools_check.py in its own process.

The check sets environment variables (workspace, state dir, service URLs) that the agent
modules read at import time, so it must not share an interpreter with other tests.
"""

import subprocess
import sys
from pathlib import Path


def test_agent_tools():
    script = Path(__file__).with_name("agent_tools_check.py")
    result = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=600, check=False
    )
    print(result.stdout)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    assert "ALL AGENT TOOL TESTS PASSED" in result.stdout
