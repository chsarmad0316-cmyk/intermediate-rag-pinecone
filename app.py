import os
import uuid
import logging
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from src.pdf_loader import extract_pdf_chunks
from src.embeddings import EmbeddingModel
from src.pinecone_store import PineconeStore
from src.generator import generate_answer

load_dotenv()
logging.basicConfig(
    filename="rag_app.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

st.set_page_config(page_title="Intermediate RAG System", page_icon="📘", layout="wide")
st.title("📘 Intermediate RAG System")
st.caption("PDF → Chunks → Embeddings → Pinecone → Retrieval → Grounded Answer")

def get_secret(name):
    try:
        return st.secrets[name]
    except Exception:
        return os.getenv(name)

PINECONE_API_KEY = get_secret("PINECONE_API_KEY")
GROQ_API_KEY = get_secret("GROQ_API_KEY")

if not PINECONE_API_KEY or not GROQ_API_KEY:
    st.warning("Configure PINECONE_API_KEY and GROQ_API_KEY in .env for local use or Streamlit Secrets for deployment.")
    st.stop()

with st.sidebar:
    st.header("⚙️ Retrieval Settings")
    chunk_size = st.slider("Chunk size", 300, 1800, 900, 100)
    chunk_overlap = st.slider("Chunk overlap", 0, 400, 150, 25)
    top_k = st.slider("Top-k chunks", 1, 10, 5)
    threshold = st.slider("Similarity threshold", 0.0, 1.0, 0.35, 0.05)

    st.header("🗂️ Optional Metadata Filter")
    page_filter = st.text_input("Page number (leave blank for all pages)")
    namespace = st.text_input("Pinecone namespace", value="rag-documents")

uploaded_files = st.file_uploader(
    "Upload one or more PDF documents (maximum 20 MB each)",
    type=["pdf"],
    accept_multiple_files=True,
)

if uploaded_files:
    valid_files = [f for f in uploaded_files if f.size <= 20 * 1024 * 1024]
    if len(valid_files) != len(uploaded_files):
        st.error("One or more files exceed the 20 MB limit.")
        st.stop()

    if st.button("📥 Index PDF(s) in Pinecone", type="primary"):
        try:
            with st.spinner("Extracting text, chunking, embedding, and indexing..."):
                embedding_model = EmbeddingModel()
                store = PineconeStore(
                    api_key=PINECONE_API_KEY,
                    dimension=embedding_model.dimension,
                )
                total_chunks = 0
                for pdf in valid_files:
                    pdf_bytes = pdf.getvalue()
                    chunks = extract_pdf_chunks(
                        pdf_bytes,
                        pdf.name,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                    )
                    if not chunks:
                        st.warning(f"No extractable text found in {pdf.name}.")
                        continue

                    vectors = []
                    texts = [c["text"] for c in chunks]
                    embeddings = embedding_model.embed(texts)

                    for chunk, vector in zip(chunks, embeddings):
                        vectors.append({
                            "id": f"{uuid.uuid4().hex}",
                            "values": vector,
                            "metadata": {
                                "document_name": chunk["document_name"],
                                "page_number": chunk["page_number"],
                                "chunk_id": chunk["chunk_id"],
                                "text": chunk["text"],
                            },
                        })
                    store.upsert(vectors, namespace=namespace)
                    total_chunks += len(vectors)

                st.success(f"Indexed {total_chunks} chunks successfully.")
        except Exception as exc:
            logging.exception("Indexing failure")
            st.error(f"Indexing failed: {exc}")

st.divider()
st.subheader("💬 Ask a question about your indexed PDFs")

query = st.text_input("Your question", placeholder="What is the main topic of the document?")

if "history" not in st.session_state:
    st.session_state.history = []

if st.button("🔎 Search & Answer", key="search_answer"):
    if not query.strip():
        st.error("Please enter a question.")
    else:
        try:
            with st.spinner("Retrieving relevant context and generating answer..."):
                embedding_model = EmbeddingModel()
                store = PineconeStore(
                    api_key=PINECONE_API_KEY,
                    dimension=embedding_model.dimension,
                )
                query_vector = embedding_model.embed([query.strip()])[0]

                metadata_filter = None
                if page_filter.strip():
                    try:
                        metadata_filter = {"page_number": {"$eq": int(page_filter.strip())}}
                    except ValueError:
                        st.error("Page number must be an integer.")
                        st.stop()

                matches = store.query(
                    query_vector=query_vector,
                    top_k=top_k,
                    threshold=threshold,
                    namespace=namespace,
                    metadata_filter=metadata_filter,
                )

                answer = generate_answer(
                    query=query.strip(),
                    matches=matches,
                    groq_api_key=GROQ_API_KEY,
                )

            st.session_state.history.insert(0, {
                "query": query.strip(),
                "answer": answer,
                "matches": matches,
            })

            logging.info(
                "User query: %s | matches=%d",
                query.strip(),
                len(matches),
            )

        except Exception as exc:
            logging.exception("Query failure")
            st.error(f"Query failed: {exc}")
for i, item in enumerate(st.session_state.history):
    st.markdown(f"### Question {len(st.session_state.history)-i}")
    st.write(item["query"])
    st.markdown("**Answer:**")
    st.write(item["answer"])

    if item["matches"]:
        with st.expander("📚 Source references"):
            for m in item["matches"]:
                meta = m["metadata"]
                st.markdown(
                    f"**Page:** {meta.get('page_number')}  |  "
                    f"**Similarity:** {m['score']:.4f}  |  "
                    f"**Document:** {meta.get('document_name')}"
                )
                st.caption(meta.get("text", ""))
                st.divider()
