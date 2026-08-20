# Technical Report — Intermediate RAG System Using Pinecone

## 1. Introduction

This project implements a Retrieval-Augmented Generation system for answering questions from uploaded PDF documents. Instead of allowing the language model to answer from its general knowledge, the application first retrieves semantically relevant passages from the uploaded documents and then supplies only those passages to the LLM.

The architecture follows PDF ingestion, text extraction, chunking, embedding generation, Pinecone indexing, semantic retrieval, grounded generation, and source attribution.

## 2. Design Decisions

### PDF Processing

PyMuPDF is used because it provides direct extraction of text and page numbers. Text is cleaned to remove null characters, excessive whitespace, and common line-break artifacts.

### Chunking

RecursiveCharacterTextSplitter is used to divide page text into manageable overlapping chunks. Chunk size and overlap are adjustable from the UI.

### Embeddings

`sentence-transformers/all-MiniLM-L6-v2` is used as a local embedding model. This avoids an additional embedding API and keeps embedding generation reproducible.

### Vector Database

Pinecone stores vectors and metadata. The index uses cosine similarity. A namespace separates this application's vectors from other possible datasets.

Metadata stored with each vector includes document name, page number, chunk ID, and the actual text excerpt.

### Retrieval

The query is converted into the same embedding space as document chunks. Pinecone returns the top-k matches. A configurable similarity threshold removes weak matches.

### Generation

Groq is used for LLM generation. The prompt explicitly instructs the model to use only retrieved context. When there are no sufficiently relevant chunks, the application returns:

"The answer is not available in the provided document."

## 3. Hallucination Prevention

Hallucination is reduced through multiple gates:

1. Retrieval happens before generation.
2. Weak retrieval results below the threshold are discarded.
3. The LLM receives only retrieved context.
4. Temperature is set to zero for more deterministic behavior.
5. The system prompt prohibits external knowledge.
6. A fixed fallback is returned when retrieval produces no acceptable context.
7. Source pages, excerpts, and similarity scores are shown to the user.

## 4. Pinecone Configuration

The application automatically creates an `intermediate-rag` index when required. The vector dimension is detected from the selected embedding model, and cosine similarity is used.

Namespaces are configurable in the Streamlit sidebar. This demonstrates namespace usage and provides logical separation between indexed document collections.

## 5. Mandatory Intermediate Enhancements

The implementation includes more than three enhancements:

- Multi-document support
- Query history/session memory
- Adjustable chunk size
- Adjustable top-k
- Metadata filtering by page
- Confidence/similarity score display
- Query logging

## 6. Error Handling

The application handles:

- Invalid PDF files
- Empty PDF content
- Files above 20 MB
- Empty user queries
- Invalid page filters
- Pinecone connection/indexing failures
- LLM/query failures

## 7. Performance Analysis

The main performance factors are:

- PDF extraction time: depends on PDF size and number of pages.
- Embedding time: depends on the number of chunks and local CPU/GPU availability.
- Pinecone retrieval: depends primarily on index/service latency.
- LLM generation: depends on prompt/context length and API latency.

For the final evaluation, measure at least 10 representative questions and record retrieval latency, answer latency, number of retrieved chunks, similarity scores, and whether the answer was supported by the source document.

## 8. Challenges

Typical challenges include selecting a useful chunk size, preventing weak retrieval results from reaching the LLM, handling multi-page documents, and keeping API secrets outside version control.

## 9. Future Improvements

Possible improvements include OCR for scanned PDFs, reranking retrieved chunks, persistent document management, authentication, evaluation datasets, answer citations with exact text spans, hybrid keyword/vector search, and automated retrieval evaluation.

## 10. Conclusion

The system demonstrates a modular intermediate RAG architecture using Pinecone as the required vector database. Its context gating, strict prompt, similarity threshold, and source attribution make it more traceable and resistant to hallucination than a basic unrestricted chatbot.
