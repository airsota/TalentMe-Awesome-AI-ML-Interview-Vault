#!/usr/bin/env bash
# Sync all TalentMe Open-Source Vault generators (Guides, Card Bank, Kernels, Theory, DS, Systems).
set -euo pipefail

cd "$(dirname "$0")/.."

python3 scripts/sync_vault.py --prune
python3 scripts/generate_question_bank.py
python3 scripts/sync_curriculum_tracks.py

if [[ "${1:-}" == "--push" ]]; then
  git add -A
  if git diff --cached --quiet; then
    echo "Vault already up to date."
    exit 0
  fi
  git commit -m "chore: sync TalentMe interview vault curriculum $(date -u +%Y-%m-%d)"
  git push origin HEAD
fi
