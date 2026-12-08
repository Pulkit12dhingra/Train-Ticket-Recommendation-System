"""FastAPI application for serving recommendations."""

from __future__ import annotations

from threading import Lock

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
    engine = recommender
    engine_lock = Lock()

    def get_engine() -> TrainTicketRecommender:
        """Load or train the model on first use, not during module import."""
        nonlocal engine
        if engine is None:
            with engine_lock:
                if engine is None:
                    candidate = TrainTicketRecommender()
                    index_dir = candidate.config.model_dir
                    if not (index_dir / "index.faiss").is_file() or not (index_dir / "index.pkl").is_file():
                        candidate = train_and_save_model()
                    else:
                        candidate.load_model()
                    engine = candidate
        return engine

    @app.post("/recommend")
    def get_recommendations(request: QueryRequest):
        try:
            recommendations = get_engine().recommend_tickets(request.user_input, request.top_k)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"status": "success", "recommendations": recommendations}

    @app.get("/")
    def root():
        return {"message": "Train Ticket Recommendation API is running!"}

    return app


app = create_app()

__all__ = ["app", "create_app"]
