"""
vector_store.py
----------------
Handles embedding generation and storage/retrieval using ChromaDB.
Uses a local HuggingFace sentence-transformer model for embeddings
(no API key or paid service required).
"""

import os
from typing import List
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.schema import Document

# Small, fast, free local embedding model
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_PERSIST_DIR = "chroma_db"


def get_embedding_model() -> HuggingFaceEmbeddings:
    """
    Returns a local HuggingFace embedding model.
    Downloads the model automatically on first run (cached afterwards).
    """
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)


def build_vector_store(
    chunks: List[Document],
    persist_directory: str = DEFAULT_PERSIST_DIR
) -> Chroma:
    """
    Builds a Chroma vector store from document chunks and persists it to disk.

    Args:
        chunks: List of chunked Document objects.
        persist_directory: Folder where the vector DB will be saved.

    Returns:
        A Chroma vector store instance.
    """
    embeddings = get_embedding_model()
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory
    )
    vector_store.persist()
    return vector_store


def load_vector_store(persist_directory: str = DEFAULT_PERSIST_DIR) -> Chroma:
    """
    Loads an existing Chroma vector store from disk.
    """
    if not os.path.exists(persist_directory):
        raise FileNotFoundError(
            f"No vector store found at '{persist_directory}'. Run build_vector_store first."
        )
    embeddings = get_embedding_model()
    vector_store = Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings
    )
    return vector_store


def retrieve_relevant_chunks(
    vector_store: Chroma,
    query: str,
    k: int = 4
) -> List[Document]:
    """
    Retrieves the top-k most relevant chunks for a given query.

    Args:
        vector_store: The Chroma vector store to search.
        query: The user's question.
        k: Number of chunks to retrieve.

    Returns:
        List of relevant Document chunks.
    """
    results = vector_store.similarity_search(query, k=k)
    return results
