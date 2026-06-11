"""
Agentic RAG Pipeline — FastAPI REST Service
"""
import os, sys
from typing import List, Optional
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

from src.rag_pipeline import RAGPipeline
from src.document_loader import generate_sample_documents
from src.agent import AgenticRAGOrchestrator

app = FastAPI(
    title="Agentic RAG Pipeline API",
    description="Enterprise document Q&A with multi-step agentic retrieval",
    version="1.0.0",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_pipeline: Optional[RAGPipeline] = None
_agent: Optional[AgenticRAGOrchestrator] = None
_raw_docs = []

def get_pipeline():
    global _pipeline, _agent, _raw_docs
    if _pipeline is None:
        _raw_docs = generate_sample_documents(n=100)
        _pipeline = RAGPipeline()
        _pipeline.ingest(_raw_docs)
        _agent = AgenticRAGOrchestrator(_pipeline, _raw_docs)
    return _pipeline, _agent

# ── Schemas ───────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str
    k: int = 5
    use_agent: bool = False

class IngestRequest(BaseModel):
    documents: List[dict]

# ── Endpoints ─────────────────────────────────────────────────

@app.on_event("startup")
async def startup():
    get_pipeline()  # warm up index

@app.get("/health")
async def health():
    return {"status": "ok", "pipeline_ready": _pipeline is not None}

@app.post("/query")
async def query(req: QueryRequest):
    pipeline, agent = get_pipeline()
    if req.use_agent:
        return agent.run(req.question)
    return pipeline.query(req.question, k=req.k)

@app.post("/ingest")
async def ingest(req: IngestRequest, background_tasks: BackgroundTasks):
    def _ingest():
        global _pipeline, _agent
        _pipeline = RAGPipeline()
        _pipeline.ingest(req.documents)
        _agent = AgenticRAGOrchestrator(_pipeline, req.documents)
    background_tasks.add_task(_ingest)
    return {"message": f"Ingesting {len(req.documents)} documents in background."}

@app.get("/query/logs")
async def get_query_logs(limit: int = 20):
    log_path = "data/query_log.jsonl"
    if not os.path.exists(log_path):
        return {"logs": []}
    import json
    with open(log_path) as f:
        lines = f.readlines()
    logs = [json.loads(l) for l in lines[-limit:]]
    return {"logs": logs, "total": len(lines)}

@app.get("/stats")
async def stats():
    pipeline, _ = get_pipeline()
    return {
        "index_path": pipeline.store.index_path,
        "embedding_model": "text-embedding-ada-002" if os.getenv("OPENAI_API_KEY") else "all-MiniLM-L6-v2",
        "llm": "gpt-4" if os.getenv("OPENAI_API_KEY") else "none (retrieval-only mode)",
    }

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8001, reload=True)
