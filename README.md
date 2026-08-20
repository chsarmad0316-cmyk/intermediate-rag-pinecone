# Intermediate RAG System Using Pinecone Vector Database

An intermediate Retrieval-Augmented Generation (RAG) application that accepts PDFs, extracts and chunks text, generates Sentence Transformer embeddings, stores vectors in Pinecone, retrieves semantically relevant chunks using cosine similarity, and generates grounded answers with Groq.

## Architecture

PDF Upload
→ Text Extraction
→ Text Cleaning
→ Intelligent Chunking
→ Sentence Transformer Embeddings
→ Pinecone Vector Index
→ Cosine Similarity Retrieval
→ Groq LLM
→ Answer + Source References

## Features

- PDF upload with a 20 MB per-file limit
- Multi-document support
- Page-aware chunk metadata
- Pinecone index creation and namespace support
- Vector upsert and semantic querying
- Cosine similarity threshold
- Adjustable chunk size and overlap
- Adjustable top-k retrieval
- Optional page metadata filtering
- Query history using Streamlit session state
- Similarity/confidence display
- Source page and excerpt attribution
- Strict context-only generation
- Exact fallback response when context is insufficient
- Environment-variable/Streamlit Secrets support
- Logging and basic error handling

## Project Structure

```text
intermediate_rag_pinecone/
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── architecture.md
├── technical_report.md
├── demo_script.md
├── .streamlit/
│   └── config.toml
└── src/
    ├── __init__.py
    ├── pdf_loader.py
    ├── embeddings.py
    ├── pinecone_store.py
    └── generator.py
```

## APIs / Accounts Needed

This implementation needs two external services:

1. **Pinecone** — vector database.
2. **Groq** — LLM API.

The embedding model (`all-MiniLM-L6-v2`) runs locally, so no embedding API key is required.

Do NOT commit real API keys to GitHub.

## Local Setup in VS Code

### Windows PowerShell

```powershell
cd path\to\intermediate_rag_pinecone
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
copy .env.example .env
```

Open `.env` and add your real keys:

```text
PINECONE_API_KEY=...
GROQ_API_KEY=...
```

Run:

```powershell
streamlit run app.py
```

## Pinecone Configuration

The app creates an index named `intermediate-rag` if it does not already exist.

- Metric: cosine
- Embedding dimension: detected automatically from the embedding model
- Cloud: AWS
- Region: us-east-1
- Namespace: configurable in the Streamlit sidebar

## Streamlit Deployment

Push the project to GitHub without `.env`.

In Streamlit Community Cloud:

1. Select the GitHub repository.
2. Set the main file to `app.py`.
3. Add the following under Secrets:

```toml
PINECONE_API_KEY = "your_key"
GROQ_API_KEY = "your_key"
```

Deploy the app.

## Notes

- Scanned/image-only PDFs may require OCR; this version extracts selectable PDF text.
- Pinecone index creation may take a short time on first run.
- The similarity threshold is a retrieval gate, not a mathematically calibrated probability.
- For a production system, add authentication, rate limiting, persistent query history, retries, and stronger evaluation.
