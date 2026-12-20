"""Put the project root on sys.path so `import app` resolves under a bare `pytest`.

pytest's default (prepend) import mode inserts a test file's first non-package
parent -- here tests/, which has no __init__.py -- onto sys.path, not the repo
root. `python -m pytest` additionally inserts the working directory, which masks
the difference; the CI workflow runs `pytest tests/ -q`, where it does not, and
tests/test_app.py's `import app` then fails during collection.
"""
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
