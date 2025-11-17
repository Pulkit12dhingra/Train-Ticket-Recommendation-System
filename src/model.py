"""Model definition for the Train Ticket Recommendation System."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS

from .config import DEFAULT_EMBEDDING_MODEL, FEATURE_COLUMN, paths


@dataclass
class RecommenderConfig:
    """Configuration for the TrainTicketRecommender."""

    model_dir: Path = paths.model_dir
    feature_column: str = FEATURE_COLUMN
    embedding_model_name: str = DEFAULT_EMBEDDING_MODEL


class TrainTicketRecommender:
    """Wrapper around FAISS powered by LangChain embeddings."""

    def __init__(
        self,
        config: Optional[RecommenderConfig] = None,
        embedding_model: Optional[OllamaEmbeddings] = None,
    ) -> None:
        self.config = config or RecommenderConfig()
        self.config.model_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_model = embedding_model or OllamaEmbeddings(model=self.config.embedding_model_name)
        self.vector_store: Optional[FAISS] = None

    def _prepare_documents(self, dataframe: pd.DataFrame) -> List[Document]:
        """Convert a dataframe into LangChain documents."""
        if self.config.feature_column not in dataframe.columns:
            raise ValueError(f"'{self.config.feature_column}' column not found in dataframe.")

        metadata_columns = [col for col in dataframe.columns if col != self.config.feature_column]
        documents: List[Document] = []
        for _, row in dataframe.iterrows():
            metadata: Dict[str, str] = {col: row[col] for col in metadata_columns}
            doc = Document(page_content=str(row[self.config.feature_column]), metadata=metadata)
            documents.append(doc)
        return documents

    def train_model(self, data: pd.DataFrame) -> None:
        """Train the FAISS index from a dataframe."""
        documents = self._prepare_documents(data)
        texts = [doc.page_content for doc in documents]
        metadatas = [doc.metadata for doc in documents]
        self.vector_store = FAISS.from_texts(texts=texts, embedding=self.embedding_model, metadatas=metadatas)

    def save_model(self) -> None:
        """Persist the FAISS index to disk."""
        if not self.vector_store:
            raise ValueError("Vector store not initialized. Train the model before saving.")
        self.config.model_dir.mkdir(parents=True, exist_ok=True)
        self.vector_store.save_local(str(self.config.model_dir))

    def load_model(self) -> None:
        """Load the FAISS index from disk."""
        if not self.config.model_dir.exists():
            raise FileNotFoundError(f"Model directory not found at {self.config.model_dir}. Train the model first.")
        self.vector_store = FAISS.load_local(
            str(self.config.model_dir),
            self.embedding_model,
            allow_dangerous_deserialization=True,
        )

    def recommend_tickets(self, user_input: str, top_k: int = 5, include_scores: bool = False):
        """Recommend top-k tickets for a user query."""
        if not self.vector_store:
            raise ValueError("Model is not loaded. Call 'load_model()' before requesting recommendations.")
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")
        if not user_input.strip():
            return []

        if include_scores:
            results = self.vector_store.similarity_search_with_score(user_input, k=top_k)
            recommendations = []
            for doc, score in results:
                candidate = dict(doc.metadata)
                candidate["score"] = score
                recommendations.append(candidate)
            return recommendations

        docs = self.vector_store.similarity_search(user_input, k=top_k)
        return [dict(doc.metadata) for doc in docs]


__all__ = ["RecommenderConfig", "TrainTicketRecommender"]
