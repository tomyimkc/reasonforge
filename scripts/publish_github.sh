#!/usr/bin/env bash
# One-command GitHub repository publisher (uses authenticated `gh` CLI)
# Usage: ./scripts/publish_github.sh [owner/repo] [--public|--private]
set -euo pipefail

cd "$(dirname "$0")/.."
export PATH="/Users/tom/homebrew/bin:/opt/homebrew/bin:$PATH"

REPO_SLUG="${1:-tomyimkc/reasonforge}"
VISIBILITY="${2:---public}"

if ! gh repo view "${REPO_SLUG}" >/dev/null 2>&1; then
  echo "Creating GitHub repository ${REPO_SLUG} (${VISIBILITY})..."
  gh repo create "${REPO_SLUG}" "${VISIBILITY}" \
    --source=. \
    --remote=origin \
    --description="ReasonForge: Contrastive Behavioral Abduction & 4-Gate Neural Verification for Non-Streaming LLM Teachers (EN / 繁體中文)" \
    --push
else
  echo "Pushing latest commits to ${REPO_SLUG}..."
  git remote get-url origin >/dev/null 2>&1 || git remote add origin "https://github.com/${REPO_SLUG}.git"
  git push -u origin main
fi

echo "Published GitHub repository: https://github.com/${REPO_SLUG}"
