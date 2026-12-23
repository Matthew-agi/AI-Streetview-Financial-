import os
from pathlib import Path


def load_env_file() -> None:
    # Single global .env at repo root to avoid conflicting local env files.
    candidates = [Path(__file__).resolve().parents[2] / ".env"]
    env_path = next((p for p in candidates if p.is_file()), None)
    if not env_path:
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        existing = os.environ.get(key)
        if existing not in (None, ""):
            continue
        if (value.startswith("\"") and value.endswith("\"")) or (
            value.startswith("'") and value.endswith("'")
        ):
            value = value[1:-1]
        os.environ[key] = value
