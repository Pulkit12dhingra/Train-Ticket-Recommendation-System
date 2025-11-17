"""Shared test fixtures."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd
import pytest
from langchain_core.embeddings import FakeEmbeddings

from src.model import RecommenderConfig, TrainTicketRecommender


@pytest.fixture
def sample_dataframe() -> pd.DataFrame:
    """Simple dataframe used for tests."""
    records: Iterable[dict] = [
        {"train": "Express", "class": "Business", "departure": "CityA", "arrival": "CityB", "price": 50},
        {"train": "Rapid", "class": "Economy", "departure": "CityB", "arrival": "CityC", "price": 20},
        {"train": "Sleeper", "class": "Sleeper", "departure": "CityC", "arrival": "CityD", "price": 15},
    ]
    df = pd.DataFrame(records)
    df["combined_features"] = df.astype(str).agg(" ".join, axis=1)
    return df


@pytest.fixture
def fake_embeddings() -> FakeEmbeddings:
    """Deterministic embeddings for testing."""
    return FakeEmbeddings(size=32)


@pytest.fixture
def trained_recommender(tmp_path, sample_dataframe, fake_embeddings) -> TrainTicketRecommender:
    """Recommender instance trained on synthetic data."""
    model_dir = Path(tmp_path) / "faiss_index"
    config = RecommenderConfig(model_dir=model_dir)
    recommender = TrainTicketRecommender(config=config, embedding_model=fake_embeddings)
    recommender.train_model(sample_dataframe)
    recommender.save_model()
    recommender.load_model()
    return recommender
