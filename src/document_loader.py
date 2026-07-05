"""
document_loader.py
-------------------
Handles loading documents (PDF/TXT) and splitting them into chunks
suitable for embedding and retrieval.
"""

import os
from typing import List
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.schema import Document


def load_document(file_path: str) -> List[Document]:
    """
    Loads a document from disk based on its file extension.

    Args:
        file_path: Path to the PDF or TXT file.

    Returns:
        A list of LangChain Document objects.
    """
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
    elif ext == ".txt":
        loader = TextLoader(file_path, encoding="utf-8")
    else:
        raise ValueError(f"Unsupported file type: {ext}. Use PDF or TXT.")

    documents = loader.load()
    return documents


def split_documents(
    documents: List[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200
) -> List[Document]:
    """
    Splits documents into smaller overlapping chunks for better
    retrieval granularity.

    Args:
        documents: List of Document objects to split.
        chunk_size: Max characters per chunk.
        chunk_overlap: Overlap between consecutive chunks (helps preserve context).

    Returns:
        A list of chunked Document objects.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = splitter.split_documents(documents)
    return chunks


def load_and_split(file_path: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> List[Document]:
    """
    Convenience function: loads a document and splits it into chunks in one call.
    """
    docs = load_document(file_path)
    chunks = split_documents(docs, chunk_size, chunk_overlap)
    return chunks
