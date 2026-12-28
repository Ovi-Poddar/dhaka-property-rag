"""Run and trace the Dhaka research workflow using LangGraph."""

import json
import os
from threading import Lock
from time import perf_counter
from unicodedata import normalize
from uuid import uuid4

from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context
from typing_extensions import TypedDict

from .embeddings import EMBEDDING_MODELS
from .evidence import PROPERTY_CHECK, UNINDEXED_RESEARCH, claim_response, research_abstention, select_research_evidence
from .providers import generate, generate_openai
from .retrieval import HybridRetriever
from .sources import Chunk, load_corpus


TRACE_LOCK = Lock()


class RequestState(TypedDict, total=False):
    query: str
    mode: str
    chunks: list[Chunk]
    selected_chunks: list[Chunk]
    stats: dict
    response: dict
    usage: dict | None
    decision: str
    retrieval_ms: float


class Assistant:
    def __init__(self, *, vector_directory, model=None, openai_model=None, embedding_model=None):
        if model and openai_model:
            raise ValueError("Choose one answer provider.")
        self.model = openai_model or model
        self.answer_mode = "openai" if openai_model else "ollama" if model else "extractive"
        if embedding_model and embedding_model not in EMBEDDING_MODELS:
            raise ValueError("Choose a supported OpenAI embedding model.")
        self.embedding_model = embedding_model
        self.openai_key = os.environ.get("OPENAI_API_KEY", "").strip() if openai_model or embedding_model else ""
        if (openai_model or embedding_model) and not self.openai_key:
            raise ValueError("Set OPENAI_API_KEY to use OpenAI generation or embeddings.")
        self.manifest, self.chunks = load_corpus()
        self.retriever = HybridRetriever(self.chunks, embedding_model, self.openai_key, vector_directory)
        self.modes = self.retriever.modes
        self.vector_store = self.retriever.vector_store
        workflow = StateGraph(RequestState)
        workflow.add_node("scope_check", self._scope_check)
        workflow.add_node("retrieve", self._retrieve)
        workflow.add_node("evidence_check", self._evidence_check)
        workflow.add_node("generate", self._generate)
        workflow.add_edge(START, "scope_check")
        workflow.add_conditional_edges("scope_check", lambda state: state["decision"] == "in_scope",
                                       {True: "retrieve", False: END})
        workflow.add_edge("retrieve", "evidence_check")
        workflow.add_conditional_edges("evidence_check", lambda state: state["decision"] == "generate",
                                       {True: "generate", False: END})
        workflow.add_edge("generate", END)
        self.workflow = workflow.compile()

    def _scope_check(self, state):
        query = state["query"]
        normalized = normalize("NFC", query)
        decision = "in_scope"
        if PROPERTY_CHECK.search(normalized):
            decision = "property_records_required"
        elif UNINDEXED_RESEARCH.search(normalized):
            decision = "outside_indexed_scope"
        return {"response": research_abstention(query, requires_records=decision == "property_records_required"),
                "decision": decision}

    def _retrieve(self, state):
        started = perf_counter()
        chunks, stats = self.retriever.retrieve(state["query"], state["mode"])
        return {"chunks": chunks, "stats": stats, "retrieval_ms": (perf_counter() - started) * 1000}

    def _evidence_check(self, state):
        chunks = state["chunks"]
        if not chunks:
            return {"decision": "no_candidates"}
        query = state["query"]
        selected = select_research_evidence(query, chunks)
        if not selected:
            return {"response": research_abstention(query), "decision": "insufficient_evidence"}
        stats = {**state["stats"], "selected_sources": [chunk.file for chunk in selected]}
        if self.model:
            return {"selected_chunks": selected, "stats": stats, "decision": "generate"}
        claims = [{"text": chunk.passage, "citations": [chunk.citation()]} for chunk in selected]
        return {"response": claim_response(claims), "stats": stats, "decision": "cited_sources"}

    def _generate(self, state):
        query, chunks = state["query"], state.get("selected_chunks", state["chunks"])
        if self.answer_mode == "openai":
            response, usage = generate_openai(self.model, self.openai_key, query, chunks)
        else:
            response, usage = generate(self.model, query, chunks)
        return {"response": response, "usage": usage,
                "decision": "cited_sources" if response["citations"] else "provider_abstained"}

    def ask(self, query, mode="hybrid", trace_path=None):
        query = query.strip()
        if not 1 <= len(query) <= 800 or mode not in self.modes:
            raise ValueError("Enter a question of up to 800 characters and a valid retrieval mode.")
        started = perf_counter()
        state = RequestState(query=query, mode=mode, chunks=[], stats={"bm25_candidates": 0, "dense_candidates": 0})
        nodes = []
        try:
            with tracing_context(enabled=False):
                for update in self.workflow.stream(state, stream_mode="updates"):
                    for node, values in update.items():
                        nodes.append(node)
                        state.update(values)
            response = state["response"]
            status = "answered" if response["citations"] else "abstained"
            decision = state["decision"]
        except Exception:
            status = "error"
            decision = "retrieval_error" if nodes == ["scope_check"] else "answer_error"
            raise
        finally:
            total_ms = (perf_counter() - started) * 1000
            retrieval_ms = state.get("retrieval_ms", total_ms if decision == "retrieval_error" else 0)
            chunks = state["chunks"]
            trace = {
                "request_id": uuid4().hex, "revision": self.manifest["revision"], "mode": mode,
                "answer_policy": self.manifest.get("answer_policy"),
                "answer_mode": self.answer_mode, "model": self.model, "status": status,
                "embedding_model": self.embedding_model, "vector_store": self.vector_store,
                "decision": decision, "workflow_nodes": nodes,
                "retrieval_ms": round(retrieval_ms, 3),
                "answer_ms": round(total_ms - retrieval_ms, 3),
                "total_ms": round(total_ms, 3),
                "result_sources": [chunk.citation() for chunk in chunks], "usage": state.get("usage"), **state["stats"],
            }
            if trace_path:
                with TRACE_LOCK, trace_path.open("a", encoding="utf-8") as log:
                    log.write(json.dumps(trace) + "\n")
        if response["citations"]:
            cited = {citation["file"] for citation in response["citations"]}
            response["evidence"] = [{**chunk.citation(), "en": chunk.text, "bn": chunk.bangla,
                                     "passage": chunk.passage, "passage_language": chunk.passage_language}
                                    for chunk in chunks if chunk.file in cited]
        return {**response, "trace": trace}
