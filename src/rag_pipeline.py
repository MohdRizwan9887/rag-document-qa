"""
rag_pipeline.py
----------------
The main orchestration layer. Ties together document loading,
chunking, embedding/retrieval, and LLM generation into a single
end-to-end Retrieval-Augmented Generation (RAG) pipeline.
"""

import os
from typing import List, Dict
from langchain.schema import Document

from document_loader import load_and_split
from vector_store import build_vector_store, load_vector_store, retrieve_relevant_chunks
from llm_engine import get_llm, generate_answer


class RAGPipeline:
    """
    End-to-end RAG pipeline:
        1. Ingest a document (PDF/TXT) -> chunks
        2. Embed chunks -> store in ChromaDB
        3. On query: retrieve top-k relevant chunks
        4. Pass chunks + query to local LLM -> grounded answer
    """

    def __init__(self, persist_directory: str = "chroma_db", model_name: str = "llama3.2"):
        self.persist_directory = persist_directory
        self.model_name = model_name
        self.vector_store = None
        self.llm = get_llm(model_name=model_name)

    def ingest(self, file_path: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> int:
        """
        Loads a document, splits it, embeds it, and builds/updates the vector store.

        Returns:
            Number of chunks created.
        """
        chunks = load_and_split(file_path, chunk_size, chunk_overlap)
        self.vector_store = build_vector_store(chunks, persist_directory=self.persist_directory)
        return len(chunks)

    def load_existing_store(self):
        """Loads a previously built vector store from disk instead of re-ingesting."""
        self.vector_store = load_vector_store(self.persist_directory)

    def ask(self, question: str, k: int = 4) -> Dict:
        """
        Answers a question using the RAG pipeline.

        Args:
            question: The user's question.
            k: Number of chunks to retrieve for context.

        Returns:
            Dict with 'answer' and 'sources' (the retrieved chunks used).
        """
        if self.vector_store is None:
            raise RuntimeError("No vector store loaded. Call ingest() or load_existing_store() first.")

        relevant_chunks = retrieve_relevant_chunks(self.vector_store, question, k=k)
        answer = generate_answer(self.llm, question, relevant_chunks)

        sources = [
            {
                "source": c.metadata.get("source", "unknown"),
                "page": c.metadata.get("page", "N/A"),
                "snippet": c.page_content[:200] + "..."
            }
            for c in relevant_chunks
        ]

        return {"answer": answer, "sources": sources}


if __name__ == "__main__":
    # Simple CLI smoke-test / demo
    pipeline = RAGPipeline()
    sample_file = os.path.join(os.path.dirname(__file__), "..", "data", "sample.txt")

    if os.path.exists(sample_file):
        num_chunks = pipeline.ingest(sample_file)
        print(f"Ingested {num_chunks} chunks from {sample_file}")

        question = "What is this document about?"
        result = pipeline.ask(question)
        print(f"\nQ: {question}")
        print(f"A: {result['answer']}")
    else:
        print(f"Sample file not found at {sample_file}. Add a document to test.")
