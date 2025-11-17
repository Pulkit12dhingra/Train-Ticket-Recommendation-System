"""Unit tests for the TrainTicketRecommender."""

from __future__ import annotations

import pytest

from src.model import RecommenderConfig, TrainTicketRecommender


def test_model_loading(tmp_path, sample_dataframe, fake_embeddings):
    config = RecommenderConfig(model_dir=tmp_path / "faiss_index")
    trainer = TrainTicketRecommender(config=config, embedding_model=fake_embeddings)
    trainer.train_model(sample_dataframe)
    trainer.save_model()

    loader = TrainTicketRecommender(config=config, embedding_model=fake_embeddings)
    loader.load_model()
    assert loader.vector_store is not None


def test_recommendation_output(trained_recommender):
    recommendations = trained_recommender.recommend_tickets("Business class from CityA to CityB", top_k=2)
    assert isinstance(recommendations, list)
    assert recommendations, "Expected non-empty recommendations."
    assert isinstance(recommendations[0], dict)


def test_empty_input(trained_recommender):
    assert trained_recommender.recommend_tickets("", top_k=3) == []


def test_invalid_top_k(trained_recommender):
    with pytest.raises(ValueError):
        trained_recommender.recommend_tickets("Sleeper class", top_k=0)
