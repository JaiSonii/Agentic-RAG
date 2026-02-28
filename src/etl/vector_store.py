from __future__ import annotations

import os
from typing import List

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document

CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
COLLECTION_NAME = "cyber_ireland_report"


class VectorStoreManager:
    """Manages ChromaDB ingestion and retrieval for the RAG pipeline."""

    def __init__(
        self,
        embedding_model: str = "nomic-embed-text",
        persist_dir: str = CHROMA_PERSIST_DIR,
    ):
        self.embeddings = OllamaEmbeddings(model=embedding_model)
        self.persist_dir = persist_dir
        self.collection_name = COLLECTION_NAME

    # ------------------------------------------------------------------
    # Write path
    # ------------------------------------------------------------------

    def ingest(self, documents: List[Document]) -> Chroma:
        """Embed and persist a list of LangChain Documents."""
        print(f"Ingesting {len(documents)} documents into ChromaDB…")
        vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            collection_name=self.collection_name,
            persist_directory=self.persist_dir,
        )
        print(
            f"✔ Ingestion complete — collection '{self.collection_name}' "
            f"at '{self.persist_dir}'"
        )
        return vectorstore

    # ------------------------------------------------------------------
    # Read path
    # ------------------------------------------------------------------

    def load(self) -> Chroma:
        """Load an already-persisted collection from disk."""
        return Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
            persist_directory=self.persist_dir,
        )

    def collection_exists(self) -> bool:
        """Return True when the Chroma collection has been populated."""
        if not os.path.isdir(self.persist_dir):
            return False
        try:
            store = self.load()
            return store._collection.count() > 0  # type: ignore[attr-defined]
        except Exception:
            return False