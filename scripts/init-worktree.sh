#!/usr/bin/env sh
# Bootstrap a fresh git worktree: restore ignored files + install deps.
# Run from the WORKTREE root, right after `git worktree add`.
set -eu

# Main checkout = wherever the shared .git lives (../.. of this worktree)
MAIN=$(cd "$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")" && pwd)

# 1) Local-only files the clone root owns but .gitignore hides
for f in .env .env.local config.local.json; do
  [ -f "$MAIN/$f" ] && cp "$MAIN/$f" . && echo "copied $f"
done

# 2) Dependencies (only what this worktree actually has)
if [ -f package.json ]; then
  npm ci --prefer-offline 2>/dev/null || npm install --prefer-offline
fi
if [ -f pyproject.toml ] || [ -f requirements.txt ]; then
  command -v uv >/dev/null && uv sync 2>/dev/null || pip install -q -r requirements.txt 2>/dev/null || true
fi
if [ -f Cargo.toml ]; then
  cargo fetch --locked 2>/dev/null || echo "note: cargo fetch skipped (rust toolchain not present)"
fi

echo "worktree ready: $(basename "$PWD")"
