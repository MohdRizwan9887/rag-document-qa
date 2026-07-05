"""
llm_engine.py
-------------
Wraps a local LLM (via Ollama) to generate answers grounded in
retrieved document context. Using Ollama means no API key and
no per-request cost -- the model runs entirely on your machine.

Setup (one-time, on your local system):
    1. Install Ollama: https://ollama.com/download
    2. Pull a model:   ollama pull llama3.2
    3. Ollama runs a local server automatically on localhost:11434
"""

from typing import List
from langchain_community.llms import Ollama
from langchain.schema import Document
from langchain.prompts import PromptTemplate

DEFAULT_MODEL = "llama3.2"

RAG_PROMPT_TEMPLATE = """You are a helpful assistant answering questions based ONLY on the
provided context. If the answer is not contained in the context, say
"I don't have enough information in the document to answer that."

Context:
{context}

Question: {question}

Answer:"""


def get_llm(model_name: str = DEFAULT_MODEL, temperature: float = 0.1) -> Ollama:
    """
    Returns a local Ollama LLM instance.

    Args:
        model_name: Name of the pulled Ollama model (e.g. 'llama3.2', 'phi3').
        temperature: Lower = more focused/deterministic answers.
    """
    return Ollama(model=model_name, temperature=temperature)


def build_context(chunks: List[Document]) -> str:
    """
    Joins retrieved chunks into a single context string for the prompt,
    including source metadata for traceability.
    """
    parts = []
    for i, doc in enumerate(chunks, start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "N/A")
        parts.append(f"[Chunk {i} | source: {source}, page: {page}]\n{doc.page_content}")
    return "\n\n".join(parts)


def generate_answer(llm: Ollama, question: str, context_chunks: List[Document]) -> str:
    """
    Generates an answer to the question using the LLM, grounded in the
    retrieved context chunks (this is the core RAG step).

    Args:
        llm: The Ollama LLM instance.
        question: The user's question.
        context_chunks: Retrieved relevant document chunks.

    Returns:
        The generated answer as a string.
    """
    context = build_context(context_chunks)
    prompt = PromptTemplate(
        template=RAG_PROMPT_TEMPLATE,
        input_variables=["context", "question"]
    )
    formatted_prompt = prompt.format(context=context, question=question)
    answer = llm.invoke(formatted_prompt)
    return answer
