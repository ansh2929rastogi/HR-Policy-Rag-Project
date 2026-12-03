# HR Policy RAG Assistant (`hr-policy-rag`)

Local Retrieval-Augmented Generation (RAG) prototype built with Python, FastAPI, Ollama (`nomic-embed-text` and `llama3.2:1b`), ChromaDB, and PyMuPDF.

> **Note:** This is a local learning prototype, not a production-secure HR system. It does not implement authentication, role-based access control, audit logging, or duplicate-safe re-indexing, and `data/documents/hr_policy.txt` contains fictional training content.

## Setup & Run Order

1. Ensure Ollama is running and the required models are pulled:
   ```powershell
   ollama pull nomic-embed-text
   ollama pull llama3.2:1b
   ollama list
   ```
2. Activate the Python virtual environment and install dependencies:
   ```powershell
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Ingest documents from `data/documents/`:
   ```powershell
   python ingest.py
   ```
4. Start the FastAPI server:
   ```powershell
   uvicorn main:app --reload
   ```
5. Open Swagger UI at `http://127.0.0.1:8000/docs` or query `GET /health` and `POST /ask`.
