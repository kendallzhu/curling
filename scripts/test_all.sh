#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

# Override pytest's default slow-test exclusion so this runs the complete suite.
exec venv/bin/python -m pytest -o addopts= -q
