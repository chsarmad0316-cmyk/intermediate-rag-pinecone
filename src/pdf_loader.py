import io
import re
import fitz  # PyMuPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter

def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    return text.strip()

def extract_pdf_chunks(pdf_bytes: bytes, document_name: str, chunk_size: int, chunk_overlap: int):
    if not pdf_bytes:
        raise ValueError("The uploaded PDF is empty.")

    chunks = []
    try:
        document = fitz.open(stream=io.BytesIO(pdf_bytes), filetype="pdf")
    except Exception as exc:
        raise ValueError("Invalid or unreadable PDF file.") from exc

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=min(chunk_overlap, max(0, chunk_size - 1)),
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    for page_index, page in enumerate(document, start=1):
        text = clean_text(page.get_text("text"))
        if not text:
            continue
        page_chunks = splitter.split_text(text)
        for local_index, chunk in enumerate(page_chunks, start=1):
            chunks.append({
                "document_name": document_name,
                "page_number": page_index,
                "chunk_id": f"{document_name}-p{page_index}-c{local_index}",
                "text": chunk,
            })
    document.close()
    return chunks
