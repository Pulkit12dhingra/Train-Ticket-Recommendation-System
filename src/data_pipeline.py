"""Utility functions for loading and preparing training data."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from .config import FEATURE_COLUMN, get_default_training_source


def load_booking_history(csv_path: Optional[Path] = None) -> pd.DataFrame:
    """Load booking history from disk."""
    path = Path(csv_path) if csv_path else get_default_training_source()
    if not path.exists():
        raise FileNotFoundError(f"Training data not found at {path}")
    return pd.read_csv(path)


def build_feature_column(dataframe: pd.DataFrame, feature_column: str = FEATURE_COLUMN) -> pd.DataFrame:
    """Create the combined textual feature used for embeddings."""
    processed = dataframe.copy()
    processed.fillna("Unknown", inplace=True)
    processed[feature_column] = processed.astype(str).agg(" ".join, axis=1)
    return processed


def prepare_training_dataframe(csv_path: Optional[Path] = None) -> pd.DataFrame:
    """Load, sanitize, and augment the dataset for training."""
    df = load_booking_history(csv_path)
    return build_feature_column(df)


__all__ = ["load_booking_history", "build_feature_column", "prepare_training_dataframe"]
