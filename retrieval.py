# retrieval.py
from docx import Document as WordDocument
from docx.table import Table
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.schema import Document
from langchain_community.llms import Ollama
import os
import pickle
import sentence_transformers


# Initialize embedding model once
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Global FAISS index (can also be persisted if needed)
vector_store = None

class DocumentError(ValueError):
    """The uploaded file can't be used. The message is safe to show the user."""

def _read_pdf(file):
    reader = PdfReader(file)
    return "\n".join(page.extract_text() or "" for page in reader.pages)

def _read_docx(file):
    lines = []
    for block in WordDocument(file).iter_inner_content():
        if isinstance(block, Table):
            lines += [" | ".join(cell.text for cell in row.cells) for row in block.rows]
        else:
            lines.append(block.text)
    return "\n".join(lines)

def _read_text(file):
    return file.read().decode("utf-8")

READERS = {".pdf": _read_pdf, ".docx": _read_docx}

def process_file(uploaded_file):
    ext = os.path.splitext(getattr(uploaded_file, "name", ""))[1].lower()
    uploaded_file.seek(0)  # Streamlit can hand over a file that was already read

    try:
        text = READERS.get(ext, _read_text)(uploaded_file)
    except UnicodeDecodeError as e:
        raise DocumentError("This file is not UTF-8 text. Save it as UTF-8 and try again.") from e
    except Exception as e:
        raise DocumentError(f"Could not read this {ext} file. It may be damaged or password-protected.") from e

    if not text.strip():
        hint = " It may be a scanned PDF, which needs OCR first." if ext == ".pdf" else ""
        raise DocumentError(f"No text found in this file.{hint}")

    # Wrap into LangChain Documents
    document = Document(page_content=text)
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents([document])
    return chunks

def process_documents(file_path, index_name, embed_model):
    global vector_store

    if not os.path.exists(file_path):
        return False

    with open(file_path, "rb") as f:
        docs = process_file(f)

    # Build FAISS index
    vector_store = FAISS.from_documents(docs, embed_model)

    # Optional: Save index to disk
    with open(f"{index_name}.pkl", "wb") as f:
        pickle.dump(vector_store, f)

    return True

def get_context_for_query(query, chunks):
    # Embed the query
    query_embedding = embedding_model.embed_query(query)

    # Embed all chunks
    chunk_embeddings = [embedding_model.embed_query(chunk.page_content) for chunk in chunks]

    # Compute cosine similarity manually
    from numpy import dot
    from numpy.linalg import norm
    similarities = [
        (dot(query_embedding, chunk_emb) / (norm(query_embedding) * norm(chunk_emb)), chunk)
        for chunk_emb, chunk in zip(chunk_embeddings, chunks)
    ]

    # Sort by similarity score (descending)
    top_chunks = sorted(similarities, key=lambda x: x[0], reverse=True)[:3]

    return "\n\n".join([chunk.page_content for _, chunk in top_chunks])
