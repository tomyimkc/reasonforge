#!/usr/bin/env bash
# One-command Hugging Face Space publisher (uses authenticated `huggingface_hub` API)
# Usage: ./scripts/publish_hf_space.sh [owner/space-name] [--private]
set -euo pipefail

cd "$(dirname "$0")/.."

SPACE_ID="${1:-tomyimkc/reasonforge-icml-log}"
PRIVATE_FLAG="${2:-false}"
if [[ "${PRIVATE_FLAG}" == "--private" ]]; then
  IS_PRIVATE="True"
else
  IS_PRIVATE="False"
fi

.venv/bin/python - <<PY
from huggingface_hub import HfApi

api = HfApi()
repo_id = "${SPACE_ID}"
api.create_repo(
    repo_id=repo_id,
    repo_type="space",
    space_sdk="static",
    private=${IS_PRIVATE},
    exist_ok=True,
)
api.upload_folder(
    folder_path="./hf_space",
    repo_id=repo_id,
    repo_type="space",
    commit_message="Update ReasonForge bilingual (EN/繁體中文) ICML-2026 experiment log",
)
print(f"Published Hugging Face Space: https://huggingface.co/spaces/{repo_id}")
PY
