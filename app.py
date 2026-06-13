"""
app.py  —  Campus Help Agent  |  Streamlit UI
=============================================
Run with:  streamlit run app.py
"""

import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Campus Help Agent",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

*, *::before, *::after { box-sizing: border-box; font-family: 'Inter', sans-serif; }

/* ─── Background ─── */
.stApp {
    background: radial-gradient(ellipse at 20% 20%, #1a1040 0%, #0d0820 40%, #050310 100%);
    color: #e2e0f0;
    min-height: 100vh;
}

/* ─── Sidebar ─── */
section[data-testid="stSidebar"] {
    background: rgba(255,255,255,0.03) !important;
    border-right: 1px solid rgba(108,99,255,0.2);
    backdrop-filter: blur(20px);
}
section[data-testid="stSidebar"] * { color: #c8c5e0 !important; }
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 { color: #fff !important; }

/* ─── Hero Banner ─── */
.hero {
    background: linear-gradient(135deg, rgba(108,99,255,0.25) 0%, rgba(72,202,228,0.15) 100%);
    border: 1px solid rgba(108,99,255,0.35);
    border-radius: 20px;
    padding: 28px 36px;
    margin-bottom: 20px;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute;
    inset: 0;
    background: linear-gradient(90deg, transparent, rgba(108,99,255,0.08), transparent);
    animation: shimmer 3s infinite;
}
@keyframes shimmer {
    0%   { transform: translateX(-100%); }
    100% { transform: translateX(100%); }
}
.hero h1 { color: #fff; font-size: 1.9rem; font-weight: 800; margin: 0 0 6px; }
.hero p  { color: rgba(255,255,255,0.7); margin: 0; font-size: 0.9rem; }

/* ─── Chat Messages ─── */
.msg-wrap { display: flex; gap: 12px; margin: 14px 0; align-items: flex-start; }
.msg-wrap.user-wrap { flex-direction: row-reverse; }

.avatar {
    width: 38px; height: 38px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 1rem; flex-shrink: 0;
    box-shadow: 0 4px 16px rgba(0,0,0,0.4);
}
.avatar-bot  { background: linear-gradient(135deg, #6c63ff, #48cae4); }
.avatar-user { background: linear-gradient(135deg, #f093fb, #f5576c); }

.bubble {
    max-width: 74%; padding: 14px 18px; border-radius: 18px;
    line-height: 1.65; font-size: 0.91rem;
    animation: popIn 0.25s cubic-bezier(0.175, 0.885, 0.32, 1.275);
    position: relative;
}
@keyframes popIn {
    from { opacity: 0; transform: scale(0.95) translateY(6px); }
    to   { opacity: 1; transform: scale(1) translateY(0); }
}
.bubble-bot {
    background: rgba(108,99,255,0.12);
    border: 1px solid rgba(108,99,255,0.28);
    border-top-left-radius: 4px;
    color: #e8e6f8;
}
.bubble-user {
    background: rgba(245,87,108,0.12);
    border: 1px solid rgba(245,87,108,0.28);
    border-top-right-radius: 4px;
    color: #f8e8ec;
}

/* ─── Meta row (badges + sources) ─── */
.meta-row { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }

.badge {
    display: inline-flex; align-items: center; gap: 4px;
    border-radius: 20px; padding: 2px 10px;
    font-size: 0.72rem; font-weight: 600; letter-spacing: 0.02em;
}
.badge-general   { background: rgba(80,200,120,0.15); border: 1px solid #50c878; color: #50c878; }
.badge-sensitive { background: rgba(255,165,0,0.15);  border: 1px solid orange;  color: orange; }
.badge-unclear   { background: rgba(100,180,255,0.15);border: 1px solid #64b4ff; color: #64b4ff; }
.badge-scope     { background: rgba(200,100,255,0.15);border: 1px solid #c864ff; color: #c864ff; }
.badge-greeting  { background: rgba(255,220,80,0.15); border: 1px solid #ffdc50; color: #ffdc50; }
.badge-error     { background: rgba(255,80,80,0.15);  border: 1px solid #ff5050; color: #ff5050; }

.conf-high   { background: rgba(80,200,120,0.15); border: 1px solid #50c878; color: #50c878; }
.conf-medium { background: rgba(255,200,50,0.15); border: 1px solid #ffc832; color: #ffc832; }
.conf-low    { background: rgba(255,100,80,0.15); border: 1px solid #ff6450; color: #ff6450; }

.source-pill {
    background: rgba(72,202,228,0.12); border: 1px solid rgba(72,202,228,0.35);
    color: #48cae4; border-radius: 20px; padding: 2px 10px;
    font-size: 0.72rem; font-weight: 500;
}
.rewrite-note {
    background: rgba(255,200,50,0.08); border: 1px solid rgba(255,200,50,0.3);
    border-radius: 8px; padding: 6px 12px; font-size: 0.78rem;
    color: #ffd050; margin-top: 8px;
}

/* ─── Node trace ─── */
.trace-row {
    display: flex; flex-wrap: wrap; align-items: center;
    gap: 0; margin-top: 8px;
}
.trace-node {
    background: rgba(108,99,255,0.12);
    border: 1px solid rgba(108,99,255,0.3);
    color: #9d96ff; border-radius: 6px; padding: 2px 8px;
    font-size: 0.68rem; font-family: monospace;
}
.trace-arrow { color: rgba(108,99,255,0.5); font-size: 0.75rem; padding: 0 3px; }

/* ─── Approval Card ─── */
.approval-card {
    background: linear-gradient(135deg, rgba(255,165,0,0.08), rgba(255,100,0,0.05));
    border: 1px solid rgba(255,165,0,0.45);
    border-radius: 16px; padding: 20px 24px; margin: 12px 0;
    animation: pulse-border 2s ease-in-out infinite;
}
@keyframes pulse-border {
    0%, 100% { border-color: rgba(255,165,0,0.45); box-shadow: 0 0 0 0 rgba(255,165,0,0); }
    50%       { border-color: rgba(255,165,0,0.7);  box-shadow: 0 0 16px 2px rgba(255,165,0,0.1); }
}
.approval-title { font-size: 1rem; font-weight: 700; color: orange; margin-bottom: 8px; }
.approval-query { color: #e2d8c0; font-style: italic; }
.approval-note  { color: rgba(255,255,255,0.55); font-size: 0.82rem; margin-top: 6px; }

/* ─── Clarification card ─── */
.clarify-card {
    background: rgba(100,180,255,0.07); border: 1px solid rgba(100,180,255,0.3);
    border-radius: 14px; padding: 16px 20px; margin: 8px 0 16px;
}

/* ─── Metric cards ─── */
.metric-card {
    background: rgba(255,255,255,0.04); border: 1px solid rgba(255,255,255,0.09);
    border-radius: 14px; padding: 14px 10px; text-align: center;
    transition: transform 0.2s, box-shadow 0.2s;
}
.metric-card:hover { transform: translateY(-2px); box-shadow: 0 8px 24px rgba(108,99,255,0.15); }
.metric-value { font-size: 1.7rem; font-weight: 800; color: #6c63ff; }
.metric-label { font-size: 0.72rem; color: #888; margin-top: 2px; }

/* ─── Inputs ─── */
.stChatInput textarea,
.stTextInput input,
.stTextArea textarea {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(108,99,255,0.35) !important;
    color: #e8e8f8 !important;
    border-radius: 14px !important;
}
.stChatInput textarea:focus,
.stTextInput input:focus { border-color: rgba(108,99,255,0.7) !important; }

/* ─── Buttons ─── */
.stButton > button {
    background: linear-gradient(135deg, #6c63ff, #48cae4) !important;
    color: #fff !important; border: none !important;
    border-radius: 12px !important; font-weight: 600 !important;
    transition: all 0.25s ease !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 24px rgba(108,99,255,0.4) !important;
}
.stButton > button:active { transform: translateY(0) !important; }

/* reject button */
button[data-testid="baseButton-secondary"] {
    background: rgba(255,80,80,0.15) !important;
    border: 1px solid rgba(255,80,80,0.5) !important;
    color: #ff6464 !important;
}

/* ─── Expander ─── */
.streamlit-expanderHeader { color: #9d96ff !important; }

/* ─── Divider ─── */
hr { border-color: rgba(255,255,255,0.07) !important; }

/* ─── Scrollbar ─── */
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(108,99,255,0.3); border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# ── Lazy-load agent ───────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading Campus Help Agent…")
def load_agent():
    from agent import get_graph
    return get_graph()


# ── Session State ─────────────────────────────────────────────────────────────
def _init_state():
    defaults = {
        "messages":          [],   # list of dicts for display
        "lc_messages":       [],   # LangChain BaseMessage history
        "pending":           None, # pending sensitive query dict
        "query_count":       0,
        "sensitive_count":   0,
        "retry_count_total": 0,
        "rewrite_count":     0,
        "prefill":           "",
        "clarify_ctx":       None, # dict with clarification question
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()


# ── Helpers ───────────────────────────────────────────────────────────────────
def intent_badge(intent: str) -> str:
    mapping = {
        "general":     ("badge-general",  "✅ General"),
        "sensitive":   ("badge-sensitive","⚠️ Sensitive"),
        "unclear":     ("badge-unclear",  "❓ Unclear"),
        "out_of_scope":("badge-scope",    "🔭 Out of Scope"),
        "greeting":    ("badge-greeting", "👋 Greeting"),
        "error":       ("badge-error",    "⚠️ Error"),
    }
    cls, label = mapping.get(intent, ("badge-general", intent))
    return f"<span class='badge {cls}'>{label}</span>"


def confidence_badge(conf: str) -> str:
    mapping = {
        "High":   ("conf-high",   "🟢 High confidence"),
        "Medium": ("conf-medium", "🟡 Medium confidence"),
        "Low":    ("conf-low",    "🔴 Low confidence"),
    }
    cls, label = mapping.get(conf, ("conf-medium", conf))
    return f"<span class='badge {cls}'>{label}</span>"


def node_trace_html(trace: list[str]) -> str:
    if not trace:
        return ""
    parts = []
    for i, node in enumerate(trace):
        parts.append(f"<span class='trace-node'>{node}</span>")
        if i < len(trace) - 1:
            parts.append("<span class='trace-arrow'>→</span>")
    return f"<div class='trace-row'>{''.join(parts)}</div>"


def render_message(msg: dict):
    is_user = msg["role"] == "user"
    avatar_cls = "avatar-user" if is_user else "avatar-bot"
    bubble_cls = "bubble-user" if is_user else "bubble-bot"
    wrap_cls   = "user-wrap"   if is_user else ""
    icon       = "👤" if is_user else "🎓"

    content = msg["content"]
    meta_html = ""

    if not is_user:
        badges = intent_badge(msg.get("intent", "general"))
        badges += " " + confidence_badge(msg.get("confidence", "Medium"))

        sources = msg.get("sources", [])
        if sources:
            pills = "".join(f"<span class='source-pill'>📄 {s}</span>" for s in sources)
            badges += " " + pills

        rewrite = msg.get("rewritten_query", "")
        rewrite_html = ""
        if rewrite:
            rewrite_html = f"<div class='rewrite-note'>🔄 Query reformulated to: <em>\"{rewrite}\"</em></div>"

        trace = node_trace_html(msg.get("node_trace", []))
        meta_html = f"<div class='meta-row'>{badges}</div>{rewrite_html}{trace}"

    st.markdown(f"""
    <div class='msg-wrap {wrap_cls}'>
        <div class='avatar {avatar_cls}'>{icon}</div>
        <div class='bubble {bubble_cls}'>
            {content}
            {meta_html}
        </div>
    </div>
    """, unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎓 Campus Help Agent")
    st.markdown("*LangGraph · Groq · ChromaDB*")
    st.markdown("---")

    # Stats
    st.markdown("### 📊 Session Stats")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"""<div class='metric-card'>
            <div class='metric-value'>{st.session_state.query_count}</div>
            <div class='metric-label'>Queries</div></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class='metric-card'>
            <div class='metric-value'>{st.session_state.sensitive_count}</div>
            <div class='metric-label'>Sensitive</div></div>""", unsafe_allow_html=True)

    c3, c4 = st.columns(2)
    with c3:
        st.markdown(f"""<div class='metric-card'>
            <div class='metric-value'>{st.session_state.rewrite_count}</div>
            <div class='metric-label'>Rewrites</div></div>""", unsafe_allow_html=True)
    with c4:
        st.markdown(f"""<div class='metric-card'>
            <div class='metric-value'>{st.session_state.retry_count_total}</div>
            <div class='metric-label'>Retries</div></div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 📚 Knowledge Base")
    for doc in [
        ("💰", "Fee Circular — Odd Sem 2026"),
        ("🏠", "Hostel / Deputy Warden"),
        ("💼", "Placement Training Programme"),
    ]:
        st.markdown(f"{doc[0]} {doc[1]}")

    st.markdown("---")
    st.markdown("### 🧠 Agent Nodes")
    nodes = [
        ("🔵", "Input"),
        ("🟣", "Validator"),
        ("🟡", "Classifier"),
        ("🟢", "Retriever"),
        ("🔄", "Query Rewriter"),
        ("🤖", "LLM Generator"),
        ("📊", "Answer Grader"),
        ("💾", "Memory Update"),
    ]
    for icon, name in nodes:
        st.markdown(f"{icon} `{name}`")

    st.markdown("---")
    # Audit log viewer
    with st.expander("📋 Audit Log (last 5)"):
        try:
            from audit import read_audit_log
            logs = read_audit_log(5)
            if logs:
                for rec in reversed(logs):
                    st.markdown(f"""
**{rec['timestamp'][:19]}**
- Query: *{rec['query'][:60]}*
- Intent: `{rec['intent']}` | Conf: `{rec['confidence']}`
- Nodes: `{' → '.join(rec.get('node_trace', []))}`
---""")
            else:
                st.caption("No interactions logged yet.")
        except Exception:
            st.caption("Audit log not available.")

    st.markdown("---")
    if st.button("🗑️ Clear Chat", use_container_width=True):
        for k in ["messages", "lc_messages", "pending", "clarify_ctx",
                  "query_count", "sensitive_count", "retry_count_total", "rewrite_count"]:
            st.session_state[k] = [] if isinstance(st.session_state[k], list) else \
                                   0  if isinstance(st.session_state[k], int) else None
        st.rerun()


# ── Main ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class='hero'>
    <h1>🎓 Campus Help Agent</h1>
    <p>Powered by LangGraph &nbsp;·&nbsp; Groq Llama 3.1 &nbsp;·&nbsp; ChromaDB RAG &nbsp;·&nbsp; HuggingFace Embeddings</p>
</div>
""", unsafe_allow_html=True)

# Example queries
with st.expander("💡 Try these example questions", expanded=False):
    cols = st.columns(3)
    examples = [
        "What is the fee structure for odd semester 2026?",
        "Who is the deputy warden and what are hostel rules?",
        "What is the placement training schedule?",
        "What are the payment deadlines for fees?",
        "What skills are covered in the placement programme?",
        "Hi there!",
        "Can a student be expelled for misconduct?",
        "Tell me about quantum physics",
        "hmm",
    ]
    for i, ex in enumerate(examples):
        with cols[i % 3]:
            if st.button(ex, key=f"ex_{i}", use_container_width=True):
                st.session_state.prefill = ex
                st.rerun()

st.markdown("---")

# ── Render chat history ───────────────────────────────────────────────────────
for msg in st.session_state.messages:
    render_message(msg)

# ── Human Approval UI ─────────────────────────────────────────────────────────
if st.session_state.pending:
    pq = st.session_state.pending["query"]
    st.markdown(f"""
    <div class='approval-card'>
        <div class='approval-title'>⚠️ Human Approval Required</div>
        <div class='approval-query'>"{pq}"</div>
        <div class='approval-note'>
            This query has been flagged as <b>sensitive</b> (disciplinary / legal / grievance topic).
            An administrator must approve before the agent responds.
        </div>
    </div>
    """, unsafe_allow_html=True)

    col_a, col_b, _ = st.columns([1, 1, 5])
    with col_a:
        if st.button("✅ Approve", key="approve_btn", use_container_width=True):
            st.session_state.pending["approved"] = True
            st.rerun()
    with col_b:
        if st.button("❌ Reject", key="reject_btn", use_container_width=True):
            st.session_state.pending["approved"] = False
            st.rerun()

# ── Process approved / rejected sensitive query ────────────────────────────────
if st.session_state.pending and st.session_state.pending.get("approved") is not None:
    pend     = st.session_state.pending
    approved = pend["approved"]
    query    = pend["query"]

    from agent import retriever_node, llm_generator_node, answer_grader_node, memory_update_node, _default_state

    state = _default_state(query, list(st.session_state.lc_messages))
    state["intent"]          = "sensitive"
    state["approval_status"] = "approved" if approved else "rejected"

    with st.spinner("Processing approved query…"):
        state = retriever_node(state)
        if not state.get("answer"):
            state = llm_generator_node(state)
        state = answer_grader_node(state)
        state = memory_update_node(state)

    st.session_state.messages.append({
        "role":           "assistant",
        "content":        state["answer"],
        "intent":         "sensitive",
        "sources":        state.get("sources", []),
        "confidence":     state.get("confidence", "Medium"),
        "node_trace":     state.get("node_trace", []),
        "rewritten_query": state.get("rewritten_query", ""),
    })
    st.session_state.lc_messages = list(state.get("messages", []))
    st.session_state.sensitive_count += 1
    st.session_state.pending = None
    st.rerun()

# ── Clarification follow-up ───────────────────────────────────────────────────
if st.session_state.clarify_ctx:
    ctx = st.session_state.clarify_ctx
    st.markdown(f"""
    <div class='clarify-card'>
        <b>❓ I need a bit more detail:</b><br>
        <em>{ctx['question']}</em>
    </div>
    """, unsafe_allow_html=True)

# ── Chat Input ────────────────────────────────────────────────────────────────
prefill = st.session_state.pop("prefill", "") if st.session_state.get("prefill") else ""
query   = st.chat_input("Ask a campus-related question…")

if not query and prefill:
    query = prefill

if query:
    # If in clarification mode, prepend context
    if st.session_state.clarify_ctx:
        ctx_q = st.session_state.clarify_ctx.get("original_query", "")
        if ctx_q:
            query = f"{ctx_q} — more specifically: {query}"
        st.session_state.clarify_ctx = None

    # Add user message to display
    st.session_state.messages.append({"role": "user", "content": query})
    st.session_state.query_count += 1

    # ── Run Agent ──────────────────────────────────────────────────────────
    load_agent()   # ensure loaded

    from agent import (
        input_node, validator_node, classifier_node,
        retriever_node, query_rewriter_node, llm_generator_node,
        answer_grader_node, memory_update_node,
        direct_answer_node, scope_response_node, clarifier_node,
        _default_state,
    )

    with st.spinner("🔍 Thinking…"):
        state = _default_state(query, list(st.session_state.lc_messages))

        # Step through nodes manually so we can intercept for Streamlit UI
        state = input_node(state)
        state = validator_node(state)

        if state.get("intent") != "error":
            state = classifier_node(state)

        intent = state.get("intent", "general")

        if intent == "error":
            pass  # answer already set

        elif intent == "greeting":
            state = direct_answer_node(state)

        elif intent == "out_of_scope":
            state = scope_response_node(state)

        elif intent == "unclear":
            state = clarifier_node(state)
            # Store clarification context for follow-up
            st.session_state.clarify_ctx = {
                "question":       state["clarification_question"],
                "original_query": query,
            }

        elif intent == "sensitive":
            # Pause — hand over to Streamlit approval UI
            st.session_state.pending = {"query": query, "approved": None}
            state = memory_update_node(state)   # log the query
            st.session_state.lc_messages = list(state.get("messages", []))
            st.rerun()

        else:
            # General — run full retrieval pipeline with retry
            for attempt in range(state["max_retries"] + 1):
                state = retriever_node(state)
                if state.get("answer"):           # error from retriever
                    break
                quality = state.get("retrieval_quality", "none")
                if quality in ("poor", "none") and attempt < state["max_retries"]:
                    state = query_rewriter_node(state)
                    st.session_state.rewrite_count += 1
                    continue
                break

            if not state.get("answer"):
                state = llm_generator_node(state)
            state = answer_grader_node(state)

            # Retry if low confidence
            if (state.get("confidence") == "Low"
                    and state.get("retry_count", 0) < MAX_RETRIES
                    and state.get("context")):
                state = query_rewriter_node(state)
                st.session_state.retry_count_total += 1
                st.session_state.rewrite_count += 1
                state = retriever_node(state)
                state["answer"] = ""           # force regeneration
                state = llm_generator_node(state)
                state = answer_grader_node(state)

        # Memory update
        state = memory_update_node(state)

    # Save result to display
    st.session_state.messages.append({
        "role":            "assistant",
        "content":         state.get("answer", "I'm sorry, I encountered an issue. Please try again."),
        "intent":          state.get("intent", "general"),
        "sources":         state.get("sources", []),
        "confidence":      state.get("confidence", "Medium"),
        "node_trace":      state.get("node_trace", []),
        "rewritten_query": state.get("rewritten_query", ""),
    })
    st.session_state.lc_messages = list(state.get("messages", []))

    if intent == "sensitive" and not st.session_state.pending:
        st.session_state.sensitive_count += 1

    st.rerun()