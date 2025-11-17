"""Training helpers for the Train Ticket Recommendation System."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

from .config import paths
from .data_pipeline import prepare_training_dataframe
from .model import RecommenderConfig, TrainTicketRecommender


def train_and_save_model(
    data_csv: Optional[Union[str, Path]] = None,
    model_dir: Optional[Union[str, Path]] = None,
) -> TrainTicketRecommender:
    """
    Train the recommendation model on the provided dataset and save it.

    Returns the trained recommender to enable immediate in-memory use.
    """
    csv_path = Path(data_csv) if data_csv else None
    target_dir = Path(model_dir) if model_dir else paths.model_dir
    dataframe = prepare_training_dataframe(csv_path)
    config = RecommenderConfig(model_dir=target_dir)
    recommender = TrainTicketRecommender(config=config)
    recommender.train_model(dataframe)
    recommender.save_model()
    return recommender


__all__ = ["train_and_save_model"]
