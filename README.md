# HR Policy RAG Assistant (`HR-Policy-Rag-Project`)

A local-first Retrieval-Augmented Generation (RAG) prototype that indexes HR policy documents (`.txt` and text-based `.pdf`) into ChromaDB and answers employee policy questions using locally hosted Ollama models via a FastAPI REST API.

## Architecture & Tech Stack

- **API Layer:** FastAPI + Uvicorn (`GET /health`, `POST /ask`, Swagger UI at `/docs`)
- **Vector Database:** ChromaDB (`PersistentClient` stored locally in `./chroma_db`, cosine distance)
- **Local Model Runtime:** Ollama (`http://localhost:11434`)
  - **Embeddings:** `nomic-embed-text` via `/api/embed`
  - **Generation:** `llama3.2:1b` via `/api/chat`
- **Document Parsing:** PyMuPDF (`fitz`) for text-based PDFs and UTF-8 file reading for `.txt` files

### How It Works

1. **Ingestion (`ingest.py`):** Reads `.txt` and `.pdf` files from `data/documents/`, extracts text, splits it into overlapping character windows (`chunk_size=900`, `overlap=150`), generates embeddings with `nomic-embed-text`, and stores text, vectors, and metadata (`source`, `chunk_index`) in ChromaDB.
2. **Question Answering (`main.py` + `rag_engine.py`):** Embeds the incoming question, retrieves the top-`k` nearest chunks from ChromaDB, and prompts `llama3.2:1b` to answer concisely from the retrieved context while returning source references.

## Quick Start (Windows / PowerShell)

1. Ensure [Ollama](https://ollama.com/) is running and pull the required models:
   ```powershell
   ollama pull nomic-embed-text
   ollama pull llama3.2:1b
   ```
2. Create and activate a Python 3.10+ virtual environment and install dependencies:
   ```powershell
   py -3.10 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
3. Index the sample HR policy in `data/documents/`:
   ```powershell
   python ingest.py
   ```
4. Start the FastAPI server:
   ```powershell
   uvicorn main:app --reload
   ```
5. Test via Swagger UI at `http://127.0.0.1:8000/docs` or Postman:
   - `GET http://127.0.0.1:8000/health`
   - `POST http://127.0.0.1:8000/ask` with JSON body:
     ```json
     {
       "question": "How many paid leaves are available annually?",
       "top_k": 4
     }
     ```

## Prototype Limitations

> **Note:** This is a local learning prototype, not a production-secure HR system.
> - `data/documents/hr_policy.txt` contains fictional training content.
> - Does not implement authentication, role-based access control, audit logging, or duplicate-safe re-indexing.
> - Does not include OCR for scanned PDFs or hybrid/reranked retrieval.
