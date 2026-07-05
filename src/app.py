"""
app.py
------
Streamlit front-end for the RAG Document Q&A system.

Run with:
    streamlit run src/app.py
"""

import os
import sys
import tempfile
import streamlit as st

sys.path.append(os.path.dirname(__file__))
from rag_pipeline import RAGPipeline

st.set_page_config(page_title="AI Document Q&A", page_icon="📄", layout="centered")

st.title("📄 AI-Powered Document Q&A")
st.caption("Upload a PDF or TXT file and ask questions about it — answered using a local LLM with Retrieval-Augmented Generation (RAG).")

# Initialize pipeline once per session
if "pipeline" not in st.session_state:
    st.session_state.pipeline = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

with st.sidebar:
    st.header("⚙️ Settings")
    model_name = st.text_input("Ollama model name", value="llama3.2",
                                help="Must be pulled locally first: `ollama pull llama3.2`")
    top_k = st.slider("Chunks to retrieve (k)", min_value=1, max_value=8, value=4)
    st.markdown("---")
    st.markdown(
        "**Setup reminder:**\n"
        "1. Install Ollama\n"
        "2. `ollama pull llama3.2`\n"
        "3. Ollama runs automatically on port 11434"
    )

uploaded_file = st.file_uploader("Upload a document (PDF or TXT)", type=["pdf", "txt"])

if uploaded_file is not None:
    if st.button("📥 Ingest Document"):
        with st.spinner("Processing document (chunking + embedding)..."):
            suffix = os.path.splitext(uploaded_file.name)[1]
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded_file.getvalue())
                tmp_path = tmp.name

            pipeline = RAGPipeline(model_name=model_name)
            num_chunks = pipeline.ingest(tmp_path)
            st.session_state.pipeline = pipeline
            os.unlink(tmp_path)

        st.success(f"Document ingested successfully! Created {num_chunks} chunks.")

st.markdown("---")

if st.session_state.pipeline is not None:
    question = st.text_input("Ask a question about the document:")

    if st.button("🔍 Get Answer") and question.strip():
        with st.spinner("Retrieving context and generating answer..."):
            result = st.session_state.pipeline.ask(question, k=top_k)

        st.session_state.chat_history.append((question, result))

    for q, result in reversed(st.session_state.chat_history):
        st.markdown(f"**Q: {q}**")
        st.write(result["answer"])
        with st.expander("📚 View source chunks used"):
            for src in result["sources"]:
                st.markdown(f"- `{src['source']}` (page {src['page']}): {src['snippet']}")
        st.markdown("---")
else:
    st.info("Upload and ingest a document to start asking questions.")
