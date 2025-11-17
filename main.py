"""Entry point for the Train Ticket Recommendation System."""

from __future__ import annotations

import argparse
from typing import Optional

import uvicorn

from src.api import create_app
from src.interface import run_cli
from src.train import train_and_save_model


def run_training(data_csv: Optional[str] = None) -> None:
    """Train the recommendation model."""
    train_and_save_model(data_csv=data_csv)
    print("Model training complete.")


def start_api(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Start the FastAPI server."""
    app = create_app()
    print(f"Starting FastAPI server at http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, reload=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Ticket Recommendation System")
    parser.add_argument("--train", action="store_true", help="Train and save the model")
    parser.add_argument("--recommend", action="store_true", help="Run the interactive CLI")
    parser.add_argument("--api", action="store_true", help="Start FastAPI server")
    parser.add_argument("--data", type=str, help="Optional path to a CSV file for training")

    args = parser.parse_args()

    if args.train:
        run_training(args.data)
    elif args.recommend:
        run_cli()
    elif args.api:
        start_api()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
