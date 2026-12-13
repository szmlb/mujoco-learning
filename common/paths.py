"""Shared paths for the sample scripts."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "models"
OUTPUTS_DIR = REPO_ROOT / "outputs"
MEDIA_DIR = REPO_ROOT / "media"


def model_path(name: str) -> str:
    """Return the absolute path of a model in models/ as a string."""
    return str(MODELS_DIR / name)


def output_path(name: str) -> Path:
    """Return a path under outputs/, creating the directory if needed."""
    OUTPUTS_DIR.mkdir(exist_ok=True)
    return OUTPUTS_DIR / name


def media_path(*parts: str) -> Path:
    """Return a path under media/, creating parent directories if needed."""
    path = MEDIA_DIR.joinpath(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
