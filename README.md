# Train Ticket Recommendation System
A **machine learning-based recommendation system** that suggests train tickets based on **user preferences, booking history, and real-time pricing trends**.


Uses **LangChain embeddings & FAISS** for efficient recommendations.
Modular design with configuration via `RecommenderConfig` dataclass.
Supports custom embedding models (OllamaEmbeddings) and flexible model directory.
Provides a **FastAPI server** for real-time ticket suggestions.
Includes an **interactive CLI** for manual recommendations.
Fully tested with **pytest** and fixtures for robust validation.

---


## Project Structure

src/model.py         # TrainTicketRecommender class, FAISS + LangChain, config via RecommenderConfig
src/train.py         # train_and_save_model helper, uses data_pipeline and model
src/api.py           # FastAPI server for recommendations
src/interface.py     # CLI and interface logic
data/                # Data files and synthetic data generator
notebooks/           # Jupyter notebooks for EDA and model training
test/test_model.py   # Unit tests for model loading, recommendation, edge cases
test/test_api.py     # API tests using pytest & FastAPI
requirements.txt     # Dependencies
main.py              # Entry point (Train, CLI Recommend, Start API)
README.md            # Project documentation
.gitignore           # Ignore unnecessary files

## Getting Started

Install Dependencies
Make sure you have Python 3.8+ installed. Then, install the required packages:

`pip install -r requirements.txt`

Generate Data

Run this script to create synthetic datasets:

`python data/generate_data.py`

This generates CSV files in the data/generated/ directory.


Train the Recommendation Model

Train and save the model using the provided training helpers:

`python main.py --train`

The trained model will be saved in the configured model directory (see `RecommenderConfig`).


Get Recommendations

Interactive CLI Mode:
Run the system in interactive mode and enter your travel preferences:

`python main.py --recommend`

Example:
Enter your travel preference: Business class ticket from CityA to CityB with a window seat
Recommended Tickets:
1. {Train Name: "Express", Class: "Business", Departure: "CityA", Arrival: "CityB", Price: 50}
2. {Train Name: "Superfast", Class: "Business", Departure: "CityA", Arrival: "CityB", Price: 55}
Type exit to close the CLI.

Start the API

Run the FastAPI server:

`python main.py --api`

The API will be available at http://127.0.0.1:8000

Make API Requests

Get API Status

`curl -X 'GET' 'http://127.0.0.1:8000/'`

Response:

{"message": "Train Ticket Recommendation API is running!"}

Get Ticket Recommendations

`curl -X 'POST' 'http://127.0.0.1:8000/recommend' \
     -H 'Content-Type: application/json' \
     -d '{"user_input": "Business class from CityA to CityB", "top_k": 5}'`

Response:

`{
  "status": "success",
  "recommendations": [
    {"Train Name": "Express", "Class": "Business", "Departure": "CityA", "Arrival": "CityB", "Price": 50},
    {"Train Name": "Superfast", "Class": "Business", "Departure": "CityA", "Arrival": "CityB", "Price": 55}
  ]
}`


Running Tests

Run all tests using:

`pytest tests/`

Test Model:
`pytest tests/test_model.py`

Test API:
`pytest tests/test_api.py`

Unit tests cover model loading, recommendation output, empty input, and invalid top_k values.


How the System Works


* Prepares Data → Cleans, preprocesses, and extracts features from CSV files.
* Embeds Features → Uses LangChain embeddings for numerical representation.
* Stores in FAISS → Uses FAISS for fast similarity search.
* Retrieves Recommendations → Finds nearest top-k matches for user input.
* Provides API & CLI → Users can get recommendations via API or interactive CLI.

Technologies Used


Python → Core programming language
LangChain → Text embedding model for recommendations
FAISS → Vector database for fast retrieval
FastAPI → REST API for ticket recommendations
pytest → Unit testing framework

Happy Coding!
