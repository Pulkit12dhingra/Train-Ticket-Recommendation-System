"""Interactive CLI helpers for ad-hoc recommendations."""

from __future__ import annotations

from .model import TrainTicketRecommender
from .train import train_and_save_model


def _resolve_recommender() -> TrainTicketRecommender:
    """Load an existing model or trigger training if it is missing."""
    recommender = TrainTicketRecommender()
    try:
        recommender.load_model()
        return recommender
    except FileNotFoundError:
        train_and_save_model()
        recommender.load_model()
        return recommender


def run_cli(max_results: int = 5) -> None:
    """Provide a simple interactive prompt for quick recommendations."""
    recommender = _resolve_recommender()

    print("Train Ticket Recommendation CLI. Type 'exit' to quit.")
    while True:
        user_input = input("\nEnter your travel preference: ").strip()
        if user_input.lower() == "exit":
            print("Exiting recommendation system.")
            break

        try:
            recommendations = recommender.recommend_tickets(user_input, top_k=max_results)
        except ValueError as exc:
            print(f"Error: {exc}")
            continue

        if not recommendations:
            print("No suitable recommendations found.")
            continue

        print("\nRecommended Tickets:")
        for idx, rec in enumerate(recommendations, start=1):
            print(f"{idx}. {rec}")


__all__ = ["run_cli"]
