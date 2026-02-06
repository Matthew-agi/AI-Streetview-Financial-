#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if command -v gitleaks >/dev/null 2>&1; then
  echo "[INFO] Running gitleaks secret scan..."
  gitleaks detect --source . --no-git --redact --exit-code 1
  echo "[INFO] Secret scan passed."
  exit 0
fi

echo "[WARN] gitleaks is not installed; running fallback regex scan."
PATTERN='sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|ASIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,}|xox[baprs]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z\-_]{35}'
if rg -n --hidden --glob '!.git/*' --glob '!.env' -S "$PATTERN" .; then
  echo "[ERROR] Potential secrets detected."
  exit 1
fi
echo "[INFO] Secret scan passed."
