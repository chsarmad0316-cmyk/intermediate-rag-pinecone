# 5–7 Minute Demo Script

## 0:00–0:45 — Introduction

Introduce the project as an Intermediate RAG System using Pinecone. Explain that the application answers questions from uploaded PDFs while attempting to prevent hallucination through retrieval and context restriction.

## 0:45–1:30 — Architecture

Show `architecture.md` and explain:

PDF → extraction → chunking → embeddings → Pinecone → retrieval → LLM → answer/source.

## 1:30–2:30 — Upload and Index

Open the Streamlit application. Upload a PDF. Demonstrate the 20 MB validation and click Index PDF(s).

Explain that each chunk is embedded locally and upserted into Pinecone with document name, page number and chunk ID metadata.

## 2:30–3:45 — Query

Ask a question whose answer clearly exists in the PDF. Show the generated answer and source references.

Point out the page number, relevant excerpt and similarity score.

## 3:45–4:30 — Retrieval Controls

Demonstrate changing:

- chunk size
- top-k
- similarity threshold
- page filter
- namespace

Explain how these settings affect retrieval.

## 4:30–5:15 — Hallucination Prevention

Ask a question that the PDF does not answer. Show:

"The answer is not available in the provided document."

Explain that weak matches are filtered and the LLM is instructed not to use outside knowledge.

## 5:15–6:15 — Code Structure

Briefly show the `src` folder and explain the separation between loader, embeddings, Pinecone store and generator.

## 6:15–7:00 — Deployment

Show the GitHub repository and Streamlit deployment configuration. Explain that API keys are stored as Streamlit Secrets rather than committed to GitHub.
