"""Single source of truth for project paths, anchored to the project root
(independent of the current working directory). Also loads `.env` once."""
import os
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

try:
    from dotenv import load_dotenv
    load_dotenv(PROJECT_ROOT / ".env", override=False)
except Exception:  # python-dotenv optional at import time
    pass


def project_path(*parts: str) -> str:
    """Absolute path inside the project root."""
    return str(PROJECT_ROOT.joinpath(*parts))


def resolve_path(p: str) -> str:
    """Resolve a possibly-relative path against the project root.
    ':memory:' and absolute paths are returned unchanged."""
    if p == ":memory:" or os.path.isabs(p):
        return p
    return str(PROJECT_ROOT / p)


CONFIG_DIR = project_path("config")
DATA_DIR = project_path("data")
UPLOADS_DIR = project_path("data", "uploads")
PROCESSED_DIR = project_path("data", "processed")
SESSIONS_DIR = project_path("data", "sessions")
SETTINGS_YAML = project_path("config", "settings.yaml")
ZONES_JSON = project_path("config", "zones.json")
DB_PATH = resolve_path(os.getenv("DATABASE_PATH", "data/database/crowdnex.db"))


def yolo_model_path() -> str:
    """Use configured model if it exists; else root yolov8n.pt; else the bare
    name so Ultralytics can auto-download it."""
    env = os.getenv("YOLO_MODEL_PATH")
    candidates = [resolve_path(env)] if env else []
    candidates += [project_path("models", "yolov8n.pt"), project_path("yolov8n.pt")]
    for c in candidates:
        if os.path.exists(c):
            return c
    return project_path("yolov8n.pt")
