"""API tests using FastAPI's TestClient."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.api import create_app


@pytest.fixture
def api_client(trained_recommender):
    app = create_app(recommender=trained_recommender)
    return TestClient(app)


def test_api_root(api_client):
    response = api_client.get("/")
    assert response.status_code == 200
    assert response.json()["message"] == "Train Ticket Recommendation API is running!"


def test_valid_recommendation(api_client):
    response = api_client.post("/recommend", json={"user_input": "Business class", "top_k": 2})
    payload = response.json()
    assert response.status_code == 200
    assert payload["status"] == "success"
    assert isinstance(payload["recommendations"], list)


def test_empty_recommendation(api_client):
    response = api_client.post("/recommend", json={"user_input": "", "top_k": 3})
    payload = response.json()
    assert response.status_code == 200
    assert payload["recommendations"] == []


def test_invalid_top_k(api_client):
    response = api_client.post("/recommend", json={"user_input": "Sleeper class ticket", "top_k": -5})
    assert response.status_code == 400
    assert response.json()["detail"]
