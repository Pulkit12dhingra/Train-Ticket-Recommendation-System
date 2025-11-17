"""Centralized configuration for paths and defaults."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class PathConfig:
    """Paths used throughout the application."""

    base_dir: Path = BASE_DIR
    data_dir: Path = BASE_DIR / "data"
    generated_data_dir: Path = data_dir / "generated"
    default_training_csv: Path = data_dir / "booking_history.csv"
    generated_training_csv: Path = generated_data_dir / "booking_history.csv"
    deployment_dir: Path = BASE_DIR / "deployment"
    model_dir: Path = deployment_dir / "faiss_index"

    def ensure_directories(self) -> None:
        """Create directories required for persistence."""
        self.deployment_dir.mkdir(parents=True, exist_ok=True)
        self.model_dir.mkdir(parents=True, exist_ok=True)


paths = PathConfig()

# Column that stores concatenated textual features for embeddings
FEATURE_COLUMN = "combined_features"

# Default embedding model served by Ollama
DEFAULT_EMBEDDING_MODEL = "qwen2.5-coder:7b"


def get_default_training_source() -> Path:
    """Return the preferred CSV for training, falling back when needed."""
    if paths.generated_training_csv.exists():
        return paths.generated_training_csv
    return paths.default_training_csv


__all__ = ["paths", "FEATURE_COLUMN", "DEFAULT_EMBEDDING_MODEL", "get_default_training_source"]
