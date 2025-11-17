"""FastAPI application for serving recommendations."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .model import TrainTicketRecommender
from .train import train_and_save_model


class QueryRequest(BaseModel):
    """User query payload."""

    user_input: str = Field(default="", description="Natural language travel preference.")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of recommendations to return.")


def create_app(recommender: TrainTicketRecommender | None = None) -> FastAPI:
    """Instantiate the FastAPI application with a ready-to-use recommender."""
    app = FastAPI(title="Train Ticket Recommendation API")
    engine = recommender or TrainTicketRecommender()

    try:
        engine.load_model()
    except FileNotFoundError:
        train_and_save_model()
        engine.load_model()

    @app.post("/recommend")
    def get_recommendations(request: QueryRequest):
        try:
            recommendations = engine.recommend_tickets(request.user_input, request.top_k)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"status": "success", "recommendations": recommendations}

    @app.get("/")
    def root():
        return {"message": "Train Ticket Recommendation API is running!"}

    return app


app = create_app()

__all__ = ["create_app", "app"]
