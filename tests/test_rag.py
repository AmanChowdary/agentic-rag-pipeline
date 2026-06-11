"""Tests for the agentic RAG pipeline."""
import pytest, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.document_loader import generate_sample_documents
from src.rag_pipeline import (RAGPipeline, chunk_documents,
                               deduplicate_chunks, FAISSVectorStore)

@pytest.fixture(scope="module")
def sample_docs():
    return generate_sample_documents(n=20)

@pytest.fixture(scope="module")
def pipeline(sample_docs):
    p = RAGPipeline(index_path="data/test_faiss_index")
    p.ingest(sample_docs)
    return p

def test_document_generation(sample_docs):
    assert len(sample_docs) == 20
    assert all("content" in d for d in sample_docs)
    assert all("doc_id" in d for d in sample_docs)
    assert all(len(d["content"]) > 50 for d in sample_docs)

def test_chunking(sample_docs):
    try:
        from langchain.schema import Document
        chunks = chunk_documents(sample_docs)
        assert len(chunks) >= len(sample_docs), "Should produce at least as many chunks as docs"
    except ImportError:
        pytest.skip("LangChain not installed")

def test_deduplication():
    try:
        from langchain.schema import Document
        docs = [Document(page_content="same content here") for _ in range(5)]
        docs += [Document(page_content="unique content " + str(i)) for i in range(5)]
        unique = deduplicate_chunks(docs)
        assert len(unique) == 6   # 1 deduped + 5 unique
    except ImportError:
        pytest.skip("LangChain not installed")

def test_pipeline_query(pipeline):
    result = pipeline.query("What is the security incident response process?")
    assert "question" in result
    assert "answer" in result
    assert "latency_ms" in result
    assert result["latency_ms"] > 0

def test_pipeline_returns_sources(pipeline):
    result = pipeline.query("project status")
    assert "sources" in result

def test_pipeline_multiple_queries(pipeline):
    questions = [
        "What are the HR policies?",
        "What is the API rate limit?",
        "Describe the escalation path.",
    ]
    for q in questions:
        result = pipeline.query(q)
        assert "answer" in result
        assert len(result["answer"]) > 0
