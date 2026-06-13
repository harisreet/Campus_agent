"""
agent.py  —  Full Agentic Campus Help Agent (LangGraph)
========================================================

Graph Topology:
  Input → Validator → Classifier
                          ├─ greeting    → DirectAnswer
                          ├─ out_of_scope→ ScopeResponse
                          ├─ unclear     → Clarifier
                          ├─ sensitive   → HumanApproval → Retriever
                          └─ general     → Retriever
                                              │
                                         (poor quality?)
                                              ├─ yes → QueryRewriter → Retriever (retry ≤2)
                                              └─ no  → LLMGenerator
                                                           │
                                                      AnswerGrader
                                                      (retry ≤2 if poor)
                                                           │
                                                      MemoryUpdate → AuditLog → END
"""

from __future__ import annotations

import os
import re
from typing import TypedDict, Annotated, List, Optional
from operator import add

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langgraph.graph import StateGraph, END

load_dotenv()

# ── Constants ─────────────────────────────────────────────────────────────────
CHROMA_DIR   = "chroma_db"
EMBED_MODEL  = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL   = "llama-3.1-8b-instant"
MAX_RETRIES  = 2

SENSITIVE_KEYWORDS = {
    "disciplinary", "suspend", "expel", "legal", "complaint",
    "scholarship dispute", "harassment", "misconduct", "grievance",
    "appeal", "penalty", "fine", "terminated", "rusticated",
    "dismiss", "banned", "ragging", "abuse", "assault",
}

GREETINGS = {"hi", "hello", "hey", "good morning", "good afternoon",
             "good evening", "howdy", "greetings", "sup", "what's up"}

CAMPUS_TOPICS = {
    "fee", "hostel", "warden", "placement", "attendance",
    "exam", "schedule", "timetable", "course", "semester",
    "library", "canteen", "admission", "result", "mark",
    "circular", "notice", "scholarship", "rules", "regulation",
}

# ── Shared Resource Singletons ─────────────────────────────────────────────────
_embedding = None
_retriever = None
_llm       = None
_chroma_ok = None


def get_embedding():
    global _embedding
    if _embedding is None:
        _embedding = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    return _embedding


def get_retriever():
    global _retriever, _chroma_ok
    if _retriever is None:
        import os
        if not os.path.exists(CHROMA_DIR):
            _chroma_ok = False
            return None
        try:
            db = Chroma(
                persist_directory=CHROMA_DIR,
                embedding_function=get_embedding(),
            )
            _retriever = db.as_retriever(
                search_type="similarity_score_threshold",
                search_kwargs={"k": 4, "score_threshold": 0.2},
            )
            _chroma_ok = True
        except Exception:
            _chroma_ok = False
    return _retriever


def get_llm():
    global _llm
    if _llm is None:
        _llm = ChatGroq(model_name=GROQ_MODEL, temperature=0.2)
    return _llm


def safe_llm_call(prompt: str, fallback: str = "") -> str:
    """Call LLM with error handling."""
    try:
        return get_llm().invoke(prompt).content.strip()
    except Exception as e:
        return fallback or f"[LLM Error: {e}]"


# ── Agent State ───────────────────────────────────────────────────────────────
class AgentState(TypedDict):
    # Core
    query:              str
    original_query:     str
    intent:             str          # general | sensitive | unclear | out_of_scope | greeting | error
    # Retrieval
    context:            str
    sources:            List[str]
    retrieval_quality:  str          # good | poor | none
    rewritten_query:    str
    # Generation
    answer:             str
    confidence:         str          # High | Medium | Low
    # Control flow
    approval_status:    str          # pending | approved | rejected
    retry_count:        int
    max_retries:        int
    # Clarification
    clarification_needed:   bool
    clarification_question: str
    # Memory & trace
    messages:           Annotated[List[BaseMessage], add]
    node_trace:         Annotated[List[str], add]
    error:              str


def _default_state(query: str, history: list | None = None) -> AgentState:
    return AgentState(
        query=query,
        original_query=query,
        intent="general",
        context="",
        sources=[],
        retrieval_quality="none",
        rewritten_query="",
        answer="",
        confidence="Medium",
        approval_status="pending",
        retry_count=0,
        max_retries=MAX_RETRIES,
        clarification_needed=False,
        clarification_question="",
        messages=history or [],
        node_trace=[],
        error="",
    )


# ── Node 1: Input ─────────────────────────────────────────────────────────────
def input_node(state: AgentState) -> dict:
    """Sanitize and normalize the incoming query."""
    raw = state["query"].strip()
    # collapse multiple spaces/newlines
    clean = re.sub(r"\s+", " ", raw)
    return {"query": clean, "original_query": clean, "node_trace": ["input"]}


# ── Node 2: Query Validator ───────────────────────────────────────────────────
def validator_node(state: AgentState) -> dict:
    """
    Handle edge cases before the main pipeline:
    - Empty / too short
    - Too long (truncate)
    - Abusive language (basic check)
    """
    query = state["query"]
    node_trace = ["validator"]

    # Empty
    if not query:
        return {
            "intent": "error",
            "answer": "Please type a question so I can help you.",
            "node_trace": node_trace,
            "confidence": "High",
        }

    # Too short
    if len(query) < 4:
        return {
            "intent": "error",
            "answer": "Your question is too short. Could you please provide more detail?",
            "node_trace": node_trace,
            "confidence": "High",
        }

    # Too long — truncate gracefully
    if len(query) > 500:
        truncated = query[:497] + "..."
        return {
            "query": truncated,
            "node_trace": node_trace,
            "error": "Query was truncated to 500 characters.",
        }

    # Basic abuse detection
    abuse_words = {"idiot", "stupid", "dumb", "fool", "moron", "shut up", "hate"}
    if any(w in query.lower() for w in abuse_words):
        return {
            "intent": "error",
            "answer": "I'm here to assist with campus-related questions. Please keep the conversation respectful.",
            "node_trace": node_trace,
            "confidence": "High",
        }

    return {"node_trace": node_trace}


# ── Node 3: Classifier ────────────────────────────────────────────────────────
def classifier_node(state: AgentState) -> dict:
    """
    5-way intent classification:
      greeting | out_of_scope | unclear | sensitive | general
    """
    query = state["query"].lower().strip()
    node_trace = ["classifier"]

    # 1. Already resolved by validator
    if state.get("intent") == "error":
        return {"node_trace": node_trace}

    # 2. Greeting check
    if any(g == query or query.startswith(g) for g in GREETINGS):
        return {"intent": "greeting", "node_trace": node_trace}

    # 3. Sensitive keyword check
    if any(kw in query for kw in SENSITIVE_KEYWORDS):
        return {"intent": "sensitive", "node_trace": node_trace}

    # 4. LLM-based classification
    history_preview = ""
    if state.get("messages"):
        last = state["messages"][-2:]
        history_preview = "\n".join(
            ("Student: " if isinstance(m, HumanMessage) else "Agent: ") + m.content[:80]
            for m in last
        )

    prompt = f"""You are classifying a student's query for a university campus assistant.

Conversation context (if any):
{history_preview}

Student query: "{state['query']}"

Campus topics include: fees, hostel, warden, placement, timetable, exams, schedules,
attendance, courses, scholarships, circulars, rules, regulations, library, admission.

Classify the query as exactly one of:
- "sensitive"   : involves disciplinary action, legal matters, harassment, misconduct, complaints
- "unclear"     : too vague or ambiguous to answer without more context
- "out_of_scope": completely unrelated to campus/university topics (e.g. coding help, cooking recipes)
- "general"     : a clear, answerable campus-related question

Reply with exactly one word."""

    result = safe_llm_call(prompt, fallback="general")
    intent = "general"
    for candidate in ("sensitive", "unclear", "out_of_scope", "general"):
        if candidate in result.lower():
            intent = candidate
            break

    return {"intent": intent, "node_trace": node_trace}


# ── Node 4a: Direct Answer (greeting / error) ─────────────────────────────────
def direct_answer_node(state: AgentState) -> dict:
    """Handle greetings with a warm, helpful response."""
    answer = (
        "Hello! I'm your Campus Help Agent. I can answer questions about:\n\n"
        "- **Fee structure** and payment details\n"
        "- **Hostel** rules and warden contact\n"
        "- **Placement training** programme details\n\n"
        "What would you like to know today?"
    )
    return {
        "answer": answer,
        "confidence": "High",
        "node_trace": ["direct_answer"],
    }


# ── Node 4b: Scope Response ───────────────────────────────────────────────────
def scope_response_node(state: AgentState) -> dict:
    """Politely redirect out-of-scope queries."""
    answer = (
        f"I'm designed specifically as a **Campus Help Agent** for university-related queries.\n\n"
        f"Your question — *\"{state['query']}\"* — appears to be outside my knowledge area.\n\n"
        f"I can help you with: **fees, hostel rules, placement training, circulars, "
        f"academic regulations**, and other official campus matters.\n\n"
        f"Is there anything campus-related I can assist you with?"
    )
    return {
        "answer": answer,
        "confidence": "High",
        "node_trace": ["scope_response"],
    }


# ── Node 4c: Clarifier ────────────────────────────────────────────────────────
def clarifier_node(state: AgentState) -> dict:
    """Generate a clarifying question for ambiguous queries."""
    prompt = f"""A student asked an unclear question: "{state['query']}"

Generate a single, helpful follow-up question to clarify what they need.
Be concise and friendly. Do NOT answer the question itself."""

    cq = safe_llm_call(prompt, fallback="Could you please provide more details about your question?")
    return {
        "clarification_needed": True,
        "clarification_question": cq,
        "answer": cq,
        "confidence": "High",
        "node_trace": ["clarifier"],
    }


# ── Node 5: Human Approval ────────────────────────────────────────────────────
def human_approval_node(state: AgentState) -> dict:
    """
    In Streamlit mode this node is bypassed — the UI handles approval.
    In CLI mode, prompt the terminal.
    """
    print("\n[HUMAN APPROVAL REQUIRED]")
    print(f"  Query: {state['query']}")
    decision = input("  Approve this sensitive query? (yes/no): ").strip().lower()
    status = "approved" if decision in ("yes", "y") else "rejected"
    return {"approval_status": status, "node_trace": ["human_approval"]}


# ── Node 6: Retriever ─────────────────────────────────────────────────────────
def retriever_node(state: AgentState) -> dict:
    """Retrieve relevant document chunks; score retrieval quality."""
    node_trace = ["retriever"]

    # Short-circuit for rejected sensitive queries
    if state.get("approval_status") == "rejected":
        return {
            "answer": (
                "This query has been reviewed and cannot be processed at this time. "
                "Please contact the campus administration office directly for assistance."
            ),
            "confidence": "High",
            "node_trace": node_trace,
        }

    retriever = get_retriever()
    if retriever is None:
        return {
            "intent": "error",
            "answer": (
                "The knowledge base is not available. "
                "Please run `python ingest.py` to build the document database first."
            ),
            "confidence": "High",
            "node_trace": node_trace,
        }

    # Use rewritten query if available
    search_query = state.get("rewritten_query") or state["query"]

    try:
        docs = retriever.invoke(search_query)
    except Exception as e:
        return {
            "intent": "error",
            "answer": f"I encountered an error searching the documents. Please try again. ({e})",
            "node_trace": node_trace,
        }

    if not docs:
        quality = "none"
        context = ""
        sources = []
    else:
        quality = "good" if len(docs) >= 2 else "poor"
        context = "\n\n---\n\n".join(
            f"[Source: {d.metadata.get('source','?')}]\n{d.page_content}"
            for d in docs
        )
        sources = list({d.metadata.get("source", "?") for d in docs})

    return {
        "context":           context,
        "sources":           sources,
        "retrieval_quality": quality,
        "node_trace":        node_trace,
    }


# ── Node 7: Query Rewriter ────────────────────────────────────────────────────
def query_rewriter_node(state: AgentState) -> dict:
    """Reformulate the query to improve retrieval on retry."""
    prompt = f"""The following student query did not retrieve good results from university documents.
Please rewrite it to be more specific and retrieval-friendly.

Original query: "{state['query']}"
University topics: fees, hostel, warden, placement training, attendance, exams, circulars.

Return ONLY the rewritten query, nothing else."""

    rewritten = safe_llm_call(prompt, fallback=state["query"])
    return {
        "rewritten_query": rewritten,
        "retry_count":     state["retry_count"] + 1,
        "node_trace":      ["query_rewriter"],
    }


# ── Node 8: LLM Generator ────────────────────────────────────────────────────
def llm_generator_node(state: AgentState) -> dict:
    """Generate the final answer using retrieved context + conversation history."""
    node_trace = ["llm_generator"]

    # Already answered (e.g. rejection, error)
    if state.get("answer"):
        return {"node_trace": node_trace}

    if not state.get("context"):
        return {
            "answer": (
                "I searched the university documents but could not find relevant information "
                f"about: *\"{state['query']}\"*.\n\n"
                "Please try rephrasing your question, or contact the campus office directly."
            ),
            "confidence": "Low",
            "node_trace": node_trace,
        }

    # Build conversation history
    history_lines = []
    for msg in state.get("messages", [])[-6:]:
        role = "Student" if isinstance(msg, HumanMessage) else "Assistant"
        history_lines.append(f"{role}: {msg.content}")
    history_str = "\n".join(history_lines)

    rewrite_note = ""
    if state.get("rewritten_query"):
        rewrite_note = f"\n(Note: Query was reformulated to: \"{state['rewritten_query']}\")\n"

    prompt = f"""You are a knowledgeable and helpful Campus Help Agent for a university.

INSTRUCTIONS:
- Answer ONLY using the provided official document context below.
- If the context does not contain the answer, say: "I could not find that information in the official documents."
- Always cite the source document name at the end of your answer in the format: **Source: [filename]**
- Be clear, concise, and student-friendly.
- Use bullet points for lists.
- Do NOT make up information not present in the context.

{rewrite_note}
CONVERSATION HISTORY:
{history_str}

OFFICIAL DOCUMENT CONTEXT:
{state['context']}

STUDENT QUESTION: {state['query']}

ANSWER:"""

    answer = safe_llm_call(
        prompt,
        fallback="I'm having trouble generating a response. Please try again in a moment."
    )
    return {"answer": answer, "node_trace": node_trace}


# ── Node 9: Answer Grader ─────────────────────────────────────────────────────
def answer_grader_node(state: AgentState) -> dict:
    """
    Self-reflection: check if the generated answer is relevant and complete.
    Sets confidence and flags for retry if needed.
    """
    node_trace = ["answer_grader"]
    answer = state.get("answer", "")

    # Skip grading for special cases
    if not answer or state.get("intent") in ("greeting", "out_of_scope", "unclear", "error"):
        return {"confidence": "High", "node_trace": node_trace}

    # Quick heuristic — if LLM said it couldn't find info, flag as Low
    no_info_phrases = [
        "could not find", "not available", "not in the documents",
        "no information", "unable to find", "not mentioned"
    ]
    if any(p in answer.lower() for p in no_info_phrases):
        confidence = "Low"
    elif len(answer) < 80:
        confidence = "Low"
    elif len(answer) < 200:
        confidence = "Medium"
    else:
        confidence = "High"

    return {"confidence": confidence, "node_trace": node_trace}


# ── Node 10: Memory Update ────────────────────────────────────────────────────
def memory_update_node(state: AgentState) -> dict:
    """Append Q/A to conversation memory; write to audit log."""
    from audit import log_interaction

    new_msgs = [
        HumanMessage(content=state["original_query"]),
        AIMessage(content=state.get("answer", "")),
    ]

    # Audit log
    try:
        log_interaction(
            query=state["original_query"],
            intent=state.get("intent", "unknown"),
            answer=state.get("answer", ""),
            sources=state.get("sources", []),
            node_trace=state.get("node_trace", []),
            retry_count=state.get("retry_count", 0),
            approval_status=state.get("approval_status", "n/a"),
            confidence=state.get("confidence", "n/a"),
            rewritten_query=state.get("rewritten_query", ""),
        )
    except Exception:
        pass  # Never let logging break the agent

    return {"messages": new_msgs, "node_trace": ["memory_update"]}


# ── Routing Functions ─────────────────────────────────────────────────────────
def route_after_validator(state: AgentState) -> str:
    if state.get("intent") == "error":
        return "done"
    return "classifier"


def route_after_classifier(state: AgentState) -> str:
    intent = state.get("intent", "general")
    return {
        "greeting":     "direct_answer",
        "out_of_scope": "scope_response",
        "unclear":      "clarifier",
        "sensitive":    "human_approval",
        "general":      "retriever",
        "error":        "done",
    }.get(intent, "retriever")


def route_after_retriever(state: AgentState) -> str:
    # Already has a final answer (rejection, error, KB missing)
    if state.get("answer"):
        return "done"
    quality = state.get("retrieval_quality", "none")
    retry   = state.get("retry_count", 0)
    max_r   = state.get("max_retries", MAX_RETRIES)
    if quality in ("poor", "none") and retry < max_r:
        return "query_rewriter"
    return "llm_generator"


def route_after_grader(state: AgentState) -> str:
    """Retry if confidence is Low and retries remain."""
    confidence = state.get("confidence", "High")
    retry      = state.get("retry_count", 0)
    max_r      = state.get("max_retries", MAX_RETRIES)
    if confidence == "Low" and retry < max_r and state.get("context"):
        return "query_rewriter"
    return "memory_update"


def route_terminal(state: AgentState) -> str:
    """Terminal node — go straight to memory update."""
    return "memory_update"


# ── Build the Graph ───────────────────────────────────────────────────────────
def build_graph():
    wf = StateGraph(AgentState)

    # Register nodes
    wf.add_node("input",          input_node)
    wf.add_node("validator",      validator_node)
    wf.add_node("classifier",     classifier_node)
    wf.add_node("direct_answer",  direct_answer_node)
    wf.add_node("scope_response", scope_response_node)
    wf.add_node("clarifier",      clarifier_node)
    wf.add_node("human_approval", human_approval_node)
    wf.add_node("retriever",      retriever_node)
    wf.add_node("query_rewriter", query_rewriter_node)
    wf.add_node("llm_generator",  llm_generator_node)
    wf.add_node("answer_grader",  answer_grader_node)
    wf.add_node("memory_update",  memory_update_node)

    # Entry
    wf.set_entry_point("input")

    # Edges
    wf.add_edge("input", "validator")

    wf.add_conditional_edges(
        "validator",
        route_after_validator,
        {"classifier": "classifier", "done": "memory_update"},
    )

    wf.add_conditional_edges(
        "classifier",
        route_after_classifier,
        {
            "direct_answer":  "direct_answer",
            "scope_response": "scope_response",
            "clarifier":      "clarifier",
            "human_approval": "human_approval",
            "retriever":      "retriever",
            "done":           "memory_update",
        },
    )

    # Terminal nodes → memory_update → END
    for terminal in ("direct_answer", "scope_response", "clarifier"):
        wf.add_edge(terminal, "memory_update")

    wf.add_edge("human_approval", "retriever")

    wf.add_conditional_edges(
        "retriever",
        route_after_retriever,
        {
            "query_rewriter": "query_rewriter",
            "llm_generator":  "llm_generator",
            "done":           "memory_update",
        },
    )

    wf.add_edge("query_rewriter", "retriever")
    wf.add_edge("llm_generator",  "answer_grader")

    wf.add_conditional_edges(
        "answer_grader",
        route_after_grader,
        {
            "query_rewriter": "query_rewriter",
            "memory_update":  "memory_update",
        },
    )

    wf.add_edge("memory_update", END)

    return wf.compile()


# ── Public API ────────────────────────────────────────────────────────────────
_graph = None


def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


def ask(query: str, history: list | None = None) -> AgentState:
    """Run the agent; returns the final AgentState dict."""
    state = _default_state(query, history)
    return get_graph().invoke(state)


# ── CLI Entry Point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 65)
    print("  Campus Help Agent  |  LangGraph + Groq Llama 3.1")
    print("=" * 65)
    print("Type 'exit' to quit | 'trace' to see last node trace\n")

    history = []
    last_trace = []

    while True:
        try:
            query = input("Student: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not query:
            continue
        if query.lower() in ("exit", "quit"):
            break
        if query.lower() == "trace":
            print(f"Last trace: {' → '.join(last_trace)}\n")
            continue

        result = ask(query, history=history)
        last_trace = result.get("node_trace", [])

        print(f"\nAgent [{result.get('confidence','?')} confidence]: {result['answer']}")
        if result.get("sources"):
            print(f"Sources: {', '.join(result['sources'])}")
        print(f"Intent: {result.get('intent')}  |  Trace: {' → '.join(last_trace)}")
        if result.get("rewritten_query"):
            print(f"Query was rewritten to: {result['rewritten_query']}")
        print("-" * 65)

        history = list(result.get("messages", []))
