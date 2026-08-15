"""
Enterprise Supply Chain Intelligence RAG System — Master Test Entrypoint
Runs all 10 consolidated test suites and verifies ChromaDB invariant state.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tests.test_suite import run_all_suites

if __name__ == "__main__":
    exit_code = run_all_suites()
    sys.exit(exit_code)
