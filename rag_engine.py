import os
import uuid
from pathlib import Path

import chromadb
import requests
import fitz  # PyMuPDF


# ---------- Configuration ----------
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2:1b")
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
COLLECTION_NAME = "hr_policy"

# PersistentClient saves the vector database on disk.
chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)

# Cosine distance is a common choice for semantic retrieval.
collection = chroma_client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)


def extract_text(file_path: str) -> str:
    """Extract text from a .txt or text-based .pdf file."""
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix == ".txt":
        return path.read_text(encoding="utf-8", errors="ignore")

    if suffix == ".pdf":
        pages = []
        with fitz.open(file_path) as pdf:
            for page in pdf:
                pages.append(page.get_text("text"))
        return "\n".join(pages)

    raise ValueError(f"Unsupported file type: {suffix}")


def split_into_chunks(text: str, chunk_size: int = 900,
                      overlap: int = 150) -> list[str]:
    """
    Simple character-window chunker.
    It is intentionally easy to understand; production systems
    should consider token-aware or structure-aware splitting.
    """
    text = " ".join(text.split())  # normalize whitespace

    if not text.strip():
        return []

    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


def create_embedding(text: str) -> list[float]:
    """Ask Ollama to convert text into a numerical vector."""
    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/embed",
        json={"model": EMBED_MODEL, "input": text},
        timeout=120
    )
    response.raise_for_status()
    payload = response.json()
    return payload["embeddings"][0]


def add_document(file_path: str) -> int:
    """Extract, chunk, embed and store one document."""
    text = extract_text(file_path)
    chunks = split_into_chunks(text)

    if not chunks:
        return 0

    ids = []
    documents = []
    metadatas = []
    embeddings = []

    for index, chunk in enumerate(chunks):
        ids.append(str(uuid.uuid4()))
        documents.append(chunk)
        metadatas.append({
            "source": Path(file_path).name,
            "chunk_index": index
        })
        embeddings.append(create_embedding(chunk))

    # Chroma stores the text, its vector and metadata together.
    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings
    )
    return len(chunks)


def retrieve_context(question: str, top_k: int = 4) -> list[dict]:
    """Find the top_k chunks most similar to the question."""
    query_vector = create_embedding(question)

    result = collection.query(
        query_embeddings=[query_vector],
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )

    matches = []
    if not result["documents"] or not result["documents"][0]:
        return matches

    for doc, metadata, distance in zip(
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0]
    ):
        matches.append({
            "text": doc,
            "source": metadata.get("source", "unknown"),
            "chunk_index": metadata.get("chunk_index", -1),
            "distance": float(distance)
        })

    return matches


def generate_answer(question: str, matches: list[dict]) -> str:
    """Generate an answer grounded in retrieved policy passages."""
    if not matches:
        return "I could not find relevant information in the indexed HR documents."

    context_parts = []
    for item in matches:
        context_parts.append(
            f"[Source: {item['source']}, chunk: {item['chunk_index']}]\n"
            f"{item['text']}"
        )

    context = "\n\n".join(context_parts)

    system_msg = (
        "You are an HR policy assistant. Read EVERY sentence in the CONTEXT carefully.\n"
        "Answer the QUESTION using ONLY facts stated in the CONTEXT, and include the source filename.\n"
        "If the topic asked about is NOT in the CONTEXT at all, reply ONLY with:\n"
        '"I could not find this information in the provided HR policy documents."'
    )

    messages = [
        {"role": "system", "content": system_msg},
        {
            "role": "user",
            "content": (
                "CONTEXT:\n"
                "[Source: sample.txt, chunk: 0]\n"
                "SICK LEAVE: Employees get 12 sick days per year. Remote work requires manager sign-off.\n\n"
                "QUESTION:\nHow many sick days do employees get?"
            ),
        },
        {
            "role": "assistant",
            "content": "According to sample.txt, employees get 12 sick days per year.",
        },
        {
            "role": "user",
            "content": (
                "CONTEXT:\n"
                "[Source: sample.txt, chunk: 0]\n"
                "SICK LEAVE: Employees get 12 sick days per year. Remote work requires manager sign-off.\n\n"
                "QUESTION:\nWhat is the company gym reimbursement policy?"
            ),
        },
        {
            "role": "assistant",
            "content": "I could not find this information in the provided HR policy documents.",
        },
        {
            "role": "user",
            "content": f"CONTEXT:\n{context}\n\nQUESTION:\n{question}",
        },
    ]

    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/chat",
        json={
            "model": CHAT_MODEL,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0.0}
        },
        timeout=180
    )
    response.raise_for_status()
    return response.json()["message"]["content"].strip()


def answer_question(question: str, top_k: int = 4) -> dict:
    """End-to-end retrieval + generation for one question."""
    matches = retrieve_context(question, top_k=top_k)
    answer = generate_answer(question, matches)

    sources = []
    seen = set()
    for item in matches:
        key = (item["source"], item["chunk_index"])
        if key not in seen:
            seen.add(key)
            sources.append({
                "file": item["source"],
                "chunk": item["chunk_index"],
                "distance": item["distance"]
            })

    return {
        "question": question,
        "answer": answer,
        "sources": sources
    }
