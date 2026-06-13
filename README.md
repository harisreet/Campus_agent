# 🎓 Campus Help Agent

> A fully agentic AI assistant for university students — built with **LangGraph**, **Groq (Llama 3.1)**, **ChromaDB**, and **Streamlit**.

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![LangGraph](https://img.shields.io/badge/LangGraph-0.1%2B-purple)
![Groq](https://img.shields.io/badge/LLM-Groq%20Llama%203.1-orange)
![ChromaDB](https://img.shields.io/badge/VectorDB-ChromaDB-green)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)

---

## 📌 Overview

The **Campus Help Agent** answers student queries by retrieving information from official university documents using **Retrieval-Augmented Generation (RAG)**. It features a full **LangGraph agentic pipeline** with intent classification, self-reflection, human approval for sensitive queries, and conversation memory.

---

## 🧠 LangGraph Agent Architecture

```
Input Node
    │
    ▼
Query Validator  ──► (empty / abusive / too long → instant response)
    │
    ▼
Classifier  ─────────────────────────────────────────────────────┐
    │                                                             │
    ├─ greeting     → Direct Answer ──────────────────────────┐  │
    ├─ out_of_scope → Scope Response ─────────────────────────┤  │
    ├─ unclear      → Clarifier (follow-up question) ─────────┤  │
    ├─ sensitive    → Human Approval (Streamlit UI card) ─────┤  │
    └─ general      ─────────────────────────────────────────┐│  │
                                                             ▼▼  │
                                                         Retriever◄─┘
                                                             │
                                               (poor retrieval quality?)
                                               ├─ yes → Query Rewriter ↺ (max 2×)
                                               └─ no  → LLM Generator (Groq)
                                                               │
                                                         Answer Grader
                                                     (self-reflection check)
                                                         ├─ Low → retry ↺
                                                         └─ OK  → Memory Update
                                                                      │
                                                               Audit Logger
                                                                      │
                                                                  Final Answer
```

### Node Descriptions

| # | Node | Role |
|---|------|------|
| 1 | **Input** | Sanitize and normalize the query |
| 2 | **Query Validator** | Handle empty, too-short, too-long, abusive queries |
| 3 | **Classifier** | 5-way intent detection (keyword + LLM) |
| 4 | **Direct Answer** | Instant response for greetings |
| 5 | **Scope Response** | Polite redirect for off-topic queries |
| 6 | **Clarifier** | LLM-generated follow-up question for ambiguous queries |
| 7 | **Human Approval** | Admin approve/reject gate for sensitive topics |
| 8 | **Retriever** | ChromaDB similarity search with quality scoring |
| 9 | **Query Rewriter** | Reformulates query if retrieval quality is poor (max 2 retries) |
| 10 | **LLM Generator** | Groq Llama 3.1 RAG answer with source citation |
| 11 | **Answer Grader** | Self-reflection: High / Medium / Low confidence + retry |
| 12 | **Memory Update** | Appends Q/A to conversation history + audit log |

---

## 📁 Project Structure

```
Campus_agent/
├── agent.py          # 🧠 Full LangGraph agent (12 nodes, all routing logic)
├── app.py            # 🎨 Streamlit frontend (chat UI, approval cards, traces)
├── ingest.py         # 📄 PDF loader → text extraction → ChromaDB builder
├── audit.py          # 📋 Audit logger → logs/audit.jsonl
├── rag.py            # (legacy — superseded by agent.py)
├── requirements.txt  # 📦 All Python dependencies
├── .env              # 🔑 GROQ_API_KEY
├── data/
│   └── university_docs/
│       ├── CIRCULAR ODD SEM 26 - FEE.pdf
│       ├── Dr.M.VIVEK -Dy-WARDEN.pdf
│       └── Placement Trg. Programme.pdf
├── chroma_db/        # 🗄️ Persisted vector store (auto-generated)
└── logs/
    └── audit.jsonl   # 📝 Interaction audit trail (auto-generated)
```

---

## ⚡ Quick Start

### 1. Clone and set up virtual environment

```bash
git clone <your-repo-url>
cd Campus_agent
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure your Groq API key

Edit `.env`:
```env
GROQ_API_KEY=your_groq_api_key_here
```

Get a free key at [console.groq.com](https://console.groq.com)

### 4. Add your PDF documents

Place university PDFs in:
```
data/university_docs/
```

### 5. Build the vector database

```bash
python ingest.py
```

> ⚠️ The PDFs in this project are scanned images, so OCR is used automatically via `pytesseract` + `pdf2image`.
> Ensure [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) and [Poppler](https://github.com/oschwartz10612/poppler-windows/releases/) are installed.

### 6. Launch the app

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## 🛠 Tech Stack

| Component | Technology |
|-----------|-----------|
| **LLM** | Groq — Llama 3.1 8B Instant |
| **Agent Framework** | LangGraph 0.1+ |
| **Vector Database** | ChromaDB |
| **Embeddings** | HuggingFace `all-MiniLM-L6-v2` |
| **PDF Parsing** | pdfplumber + pytesseract (OCR fallback) |
| **Frontend** | Streamlit |
| **Memory** | LangChain `HumanMessage` / `AIMessage` history |
| **Audit** | Custom JSONL logger |

---

## 📚 Knowledge Base

The agent answers questions from these official university documents:

| Document | Topics Covered |
|----------|---------------|
| `CIRCULAR ODD SEM 26 - FEE.pdf` | Semester fee structure, payment deadlines, fine details |
| `Dr.M.VIVEK -Dy-WARDEN.pdf` | Hostel rules, deputy warden contact, warden duties |
| `Placement Trg. Programme.pdf` | Placement training schedule, skills covered, eligibility |

---

## 🔐 Sensitive Query Handling

Certain queries are flagged as **sensitive** and require administrator approval before the agent responds:

**Triggered by keywords including:**
`disciplinary`, `suspend`, `expel`, `harassment`, `misconduct`, `legal`, `complaint`, `grievance`, `appeal`, `penalty`, `ragging`, `abuse`

**Flow:**
1. Classifier detects sensitive intent
2. Streamlit shows an **approval card** (pulsing amber border)
3. Admin clicks **✅ Approve** or **❌ Reject**
4. If approved → retrieval + LLM answer
5. If rejected → "Please contact campus administration directly"

---

## 🛡️ Edge Cases Handled

| Scenario | Behaviour |
|----------|-----------|
| Empty query | Friendly prompt to type a question |
| Query < 4 chars | Request for more detail |
| Query > 500 chars | Silent truncation |
| Abusive language | Polite refusal |
| Greeting ("hi", "hello") | Warm welcome with topic list |
| Out-of-scope topics | Polite redirect to campus topics |
| Ambiguous query | LLM generates a clarifying follow-up question |
| Poor document retrieval | Query Rewriter reformulates + retries (max 2×) |
| Low-confidence answer | Self-reflection retry (max 2×) |
| Groq API error | Graceful fallback message |
| ChromaDB not built | Clear error pointing to `ingest.py` |

---

## 🎨 UI Features

- **Dark glassmorphism** design with animated hero banner
- **Chat bubbles** with pop-in animation for each message
- **Intent badges**: ✅ General · ⚠️ Sensitive · ❓ Unclear · 🔭 Out of Scope · 👋 Greeting
- **Confidence badges**: 🟢 High · 🟡 Medium · 🔴 Low
- **Node trace breadcrumb**: shows every node the query passed through
- **Source citations**: document filename pills on each answer
- **Query rewrite notification**: when the agent reformulated your question
- **Human Approval card**: inline admin gate with pulsing animation
- **Clarification UI**: inline follow-up question with response input
- **Session stats**: live counters for Queries / Sensitive / Rewrites / Retries
- **Audit Log viewer** in sidebar (last 5 interactions)
- **Example questions** covering all 5 intent paths

---

## 📋 Audit Log

Every interaction is logged to `logs/audit.jsonl`:

```json
{
  "timestamp": "2026-06-13T10:30:00",
  "query": "What is the fee for odd semester?",
  "rewritten_query": "",
  "intent": "general",
  "approval_status": "n/a",
  "sources": ["CIRCULAR ODD SEM 26 - FEE.pdf"],
  "node_trace": ["input", "validator", "classifier", "retriever", "llm_generator", "answer_grader", "memory_update"],
  "retry_count": 0,
  "confidence": "High",
  "answer_preview": "The fee structure for Odd Semester 2026..."
}
```

---

## 🖥️ CLI Mode

Run the agent without Streamlit for quick testing:

```bash
python agent.py
```

Commands:
- Type any question to query the agent
- Type `trace` to see the last node traversal path
- Type `exit` to quit

---

## 📦 Dependencies

```
langchain>=0.2.0
langchain-community>=0.2.0
langchain-groq>=0.1.0
langchain-huggingface>=0.0.3
langchain-chroma>=0.1.0
langgraph>=0.1.0
chromadb>=0.5.0
pypdf>=4.0.0
pdfplumber
sentence-transformers>=2.7.0
python-dotenv>=1.0.0
streamlit>=1.35.0
```

---

## 🎯 Success Criteria

| Metric | Target | Notes |
|--------|--------|-------|
| Query accuracy | ≥ 90% | RAG from official docs only |
| Sensitive query safety | 100% | Human approval gate |
| Edge case coverage | 13 cases | Validator + Classifier |
| Response time | < 5s | Groq Llama 3.1 8B Instant |
| Conversation memory | Full session | HumanMessage/AIMessage history |

---

## 👤 Author

Built as part of a LangGraph Agent Design assignment.

**Design covers all assignment components:**
- ✅ **Goal** — Answer student queries from official documents
- ✅ **Tool** — Document retriever (ChromaDB RAG)
- ✅ **Memory** — Conversational message history
- ✅ **Approval Point** — Human gate for sensitive queries
- ✅ **Success Criteria** — Accuracy, efficiency, satisfaction
