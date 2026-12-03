from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import requests

from rag_engine import answer_question

app = FastAPI(
    title="HR Policy RAG API",
    description="Local RAG assistant using Ollama and ChromaDB",
    version="1.0.0"
)


class QuestionRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    top_k: int = Field(default=4, ge=1, le=10)


@app.get("/health")
def health():
    """Basic service and Ollama connectivity check."""
    try:
        response = requests.get(
            "http://localhost:11434/api/tags",
            timeout=5
        )
        response.raise_for_status()
        return {"status": "ok", "ollama": "reachable"}
    except requests.RequestException:
        return {
            "status": "degraded",
            "ollama": "not reachable; start Ollama first"
        }


@app.post("/ask")
def ask(request: QuestionRequest):
    """Retrieve HR policy passages and generate an answer."""
    try:
        return answer_question(
            request.question,
            top_k=request.top_k
        )
    except requests.RequestException as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Ollama service error: {exc}"
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
