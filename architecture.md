# Architecture Diagram

```mermaid
flowchart TD
    A[User uploads PDF] --> B[Streamlit UI]
    B --> C[PyMuPDF Text Extraction]
    C --> D[Text Cleaning]
    D --> E[Recursive Character Chunking]
    E --> F[Sentence Transformer Embeddings]
    F --> G[Pinecone Vector Index]
    G --> H[Cosine Similarity Retrieval]
    H --> I{Similarity >= Threshold?}
    I -- No --> J[Fallback: Answer not available]
    I -- Yes --> K[Build Grounded Context]
    K --> L[Groq LLM]
    L --> M[Answer]
    H --> N[Page + Excerpt + Score]
    M --> O[Streamlit Source Attribution]
    N --> O
```

## Component Responsibilities

- `app.py`: UI, orchestration, session history and configuration.
- `pdf_loader.py`: PDF validation, text extraction, cleaning and chunking.
- `embeddings.py`: local Sentence Transformer embedding generation.
- `pinecone_store.py`: index creation, namespace handling, upsert and retrieval.
- `generator.py`: strict context-only answer generation through Groq.
