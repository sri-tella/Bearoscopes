#!/usr/bin/env bash
set -euo pipefail

echo "=== TIER 1: Compile & AST checks ==="
uv run --no-sync python -m compileall -q src tests scripts

echo "=== TIER 1b: Full pytest suite (unit + golden archive replay + safety) ==="
uv run --no-sync pytest -q

echo "=== TIER 2: Local simulator benchmark (20/20 PASS) ==="
uv run --no-sync sem-agent benchmark-local --llm rule --no-dino

echo "=== TIER 3: Archived 16-bit Challenge 3.2 score projection ==="
uv run --no-sync python scripts/evaluate_archives.py

echo "ALL OFFLINE GATES PASSED."
