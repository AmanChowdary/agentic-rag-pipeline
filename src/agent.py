"""
Agentic Orchestration Layer
Multi-step LLM agent that autonomously selects retrieval tools,
reformulates queries on low-confidence results, and validates answers.
Mirrors AWS Bedrock Agents architecture.
"""
import os, json, logging
from typing import List, Dict, Any, Optional
from datetime import datetime

log = logging.getLogger(__name__)

try:
    from langchain.agents import AgentExecutor, create_react_agent
    from langchain.tools import Tool, BaseTool
    from langchain.schema import AgentAction, AgentFinish
    from langchain.prompts import PromptTemplate
    from langchain_openai import ChatOpenAI
    from langchain.callbacks.base import BaseCallbackHandler
    LANGCHAIN_AVAILABLE = True
    OPENAI_AVAILABLE = bool(os.getenv("OPENAI_API_KEY"))
except ImportError:
    LANGCHAIN_AVAILABLE = False
    OPENAI_AVAILABLE = False

# ── Tool Definitions ──────────────────────────────────────────

class RetrievalTool:
    """Semantic retrieval from FAISS index."""
    def __init__(self, pipeline):
        self.pipeline = pipeline

    def run(self, query: str) -> str:
        results = self.pipeline.store.similarity_search(query, k=5)
        if not results:
            return "No relevant documents found."
        passages = []
        for i, r in enumerate(results, 1):
            src = r.get("source", "unknown")
            passages.append(f"[{i}] (source: {src})\n{r['content'][:400]}")
        return "\n\n".join(passages)

class KeywordSearchTool:
    """Fallback keyword search over document store."""
    def __init__(self, docs: List[Dict]):
        self.docs = docs

    def run(self, query: str) -> str:
        terms = query.lower().split()
        scored = []
        for doc in self.docs:
            content = doc.get("content", "").lower()
            score = sum(t in content for t in terms)
            if score > 0:
                scored.append((score, doc))
        scored.sort(reverse=True)
        top3 = scored[:3]
        if not top3:
            return "No keyword matches found."
        return "\n\n".join(
            f"[Score:{s}] {d.get('content','')[:300]}" for s, d in top3
        )

class AnswerValidationTool:
    """Validates answer quality and checks for hallucination signals."""
    def run(self, answer_and_context: str) -> str:
        # Heuristic validation (in production: use LLM-as-judge)
        parts = answer_and_context.split("|||")
        answer = parts[0] if parts else answer_and_context
        checks = {
            "not_empty": len(answer.strip()) > 20,
            "not_uncertain": "i don't know" not in answer.lower(),
            "has_content": any(c.isalpha() for c in answer),
        }
        passed = sum(checks.values())
        quality = "HIGH" if passed == 3 else "MEDIUM" if passed >= 2 else "LOW"
        return json.dumps({"quality": quality, "checks": checks})

# ── Agent Trace Logger ────────────────────────────────────────

class AgentTraceLogger:
    def __init__(self):
        self.traces = []
        self.current = {}

    def log_action(self, tool: str, input_: str, output: str, step: int):
        self.traces.append({
            "step": step,
            "tool": tool,
            "input": input_[:200],
            "output": output[:300],
            "timestamp": datetime.utcnow().isoformat(),
        })

    def summary(self) -> Dict:
        return {
            "total_steps": len(self.traces),
            "tools_used": list({t["tool"] for t in self.traces}),
            "trace": self.traces,
        }

# ── Agentic Orchestrator ──────────────────────────────────────

AGENT_SYSTEM_PROMPT = """You are an enterprise document Q&A agent. You have access to these tools:

{tools}

To answer a question:
1. Use `semantic_retrieval` first for conceptual queries
2. Use `keyword_search` for specific terms, names, or IDs
3. Use `validate_answer` to check your final answer quality
4. If retrieval confidence is low, reformulate the query and try again
5. Synthesize a final answer from retrieved context

Use this format:
Thought: <reasoning>
Action: <tool name>
Action Input: <tool input>
Observation: <tool output>
... (repeat up to 5 times)
Thought: I have enough information.
Final Answer: <answer>

Tool names: {tool_names}
Question: {input}
{agent_scratchpad}"""

class AgenticRAGOrchestrator:
    def __init__(self, pipeline, raw_docs: List[Dict] = None):
        self.pipeline = pipeline
        self.raw_docs = raw_docs or []
        self.tracer = AgentTraceLogger()
        self.agent_executor = None
        self._build_agent()

    def _build_agent(self):
        if not (LANGCHAIN_AVAILABLE and OPENAI_AVAILABLE):
            log.warning("LangChain/OpenAI unavailable — using rule-based agent fallback.")
            return

        retrieval_tool = RetrievalTool(self.pipeline)
        keyword_tool = KeywordSearchTool(self.raw_docs)
        validation_tool = AnswerValidationTool()

        tools = [
            Tool(name="semantic_retrieval",
                 func=retrieval_tool.run,
                 description="Semantic search over enterprise documents. Input: query string."),
            Tool(name="keyword_search",
                 func=keyword_tool.run,
                 description="Keyword-based search. Input: keywords or specific terms."),
            Tool(name="validate_answer",
                 func=validation_tool.run,
                 description="Validate answer quality. Input: answer|||context"),
        ]

        llm = ChatOpenAI(model="gpt-4", temperature=0, max_tokens=1024)
        prompt = PromptTemplate(
            input_variables=["tools", "tool_names", "input", "agent_scratchpad"],
            template=AGENT_SYSTEM_PROMPT,
        )
        agent = create_react_agent(llm, tools, prompt)
        self.agent_executor = AgentExecutor(
            agent=agent, tools=tools, verbose=True,
            max_iterations=5, early_stopping_method="generate",
        )

    def _rule_based_agent(self, question: str) -> Dict:
        """Fallback multi-step agent without LLM."""
        log.info("Step 1: Semantic retrieval")
        step1 = self.pipeline.query(question)
        confidence = step1.get("confidence", 0)

        if confidence < 0.3:
            log.info("Step 2: Low confidence (%.2f) — keyword reformulation", confidence)
            kw_tool = KeywordSearchTool(self.raw_docs)
            keywords = " ".join(question.split()[:4])
            kw_result = kw_tool.run(keywords)
            step1["answer"] += f"\n\n[Keyword results]\n{kw_result[:400]}"

        log.info("Step 3: Validating answer quality")
        val = AnswerValidationTool().run(step1["answer"])
        validation = json.loads(val)

        self.tracer.log_action("semantic_retrieval", question, step1["answer"], 1)
        self.tracer.log_action("validate_answer", step1["answer"], val, 3)

        return {
            "question": question,
            "answer": step1["answer"],
            "sources": step1["sources"],
            "validation": validation,
            "agent_trace": self.tracer.summary(),
            "agentic": True,
        }

    def run(self, question: str) -> Dict:
        if self.agent_executor:
            try:
                result = self.agent_executor({"input": question})
                return {
                    "question": question,
                    "answer": result.get("output", ""),
                    "agentic": True,
                    "agent_trace": self.tracer.summary(),
                }
            except Exception as e:
                log.warning("Agent executor failed (%s) — falling back.", e)
        return self._rule_based_agent(question)
