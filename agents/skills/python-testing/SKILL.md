---
name: python-testing
description: Write and run pytest tests for Python code in the workspace
---
# Writing and running Python tests

1. Find the code under test with find_files and read it before writing tests.
2. Put tests next to the code in a file named test_<module>.py.
3. Cover the normal case, an edge case (empty input, zero, very large values) and one failure case
   that should raise an error (use pytest.raises).
4. Run them with run_shell: `python -m pytest -q <path>`. If pytest is not installed in the sandbox,
   use plain `assert` statements in a script and run it with run_python.
5. If a test fails, decide whether the test or the code is wrong, fix it with edit_file, and run again.
6. In your result, list the tests you wrote and paste the final test summary line.
