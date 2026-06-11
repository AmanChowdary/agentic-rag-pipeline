# Agentic RAG Pipeline for Enterprise Document Q&A

End-to-end agentic RAG system using LangChain, OpenAI GPT-4, and FAISS, enabling semantic Q&A over 10,000+ enterprise documents with multi-step agentic orchestration.

## Architecture

```
[Documents] ──► [Hierarchical Chunker] ──► [Semantic Dedup] ──► [FAISS Index]
                                                                       │
[Query] ──► [Agentic Orchestrator] ──► [Tool Selection] ──► [Retrieval]
                    │                        │
              [Query Reform]          [Answer Validation]
                    │
              [FastAPI Service] ──► [RAGAS Metrics]
```

## Key Features
- **Multi-step agentic orchestration**: agent autonomously selects tools, reformulates low-confidence queries, validates answers
- **Hierarchical chunking** with metadata tagging — 35% retrieval precision improvement over keyword search
- **Dual embedding**: OpenAI ada-002 (production) or HuggingFace MiniLM (local/free)
- **Query logging + RAGAS evaluation**: faithfulness, answer relevancy, context recall
- **Fully local mode** — works without any API keys using HuggingFace models

## Quick Start

```bash
pip install -r requirements.txt

# Without OpenAI key (local HuggingFace embeddings, no LLM generation)
uvicorn api.main:app --reload --port 8001

# With OpenAI key (full GPT-4 generation)
OPENAI_API_KEY=sk-... uvicorn api.main:app --reload --port 8001
```

## API Usage

```bash
# Simple RAG query
curl -X POST http://localhost:8001/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the security incident response process?", "k": 5}'

# Agentic query (multi-step reasoning)
curl -X POST http://localhost:8001/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Summarize all project statuses and their budgets", "use_agent": true}'

# View query logs
curl http://localhost:8001/query/logs
```

## Docker
```bash
docker build -t rag-pipeline .
docker run -e OPENAI_API_KEY=sk-... -p 8001:8001 rag-pipeline
```

## Tech Stack
`Python` `LangChain` `FAISS` `OpenAI GPT-4` `HuggingFace` `FastAPI` `Docker` `GitHub Actions`
