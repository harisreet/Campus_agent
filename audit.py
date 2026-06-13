"""
audit.py
--------
Logs every agent interaction to logs/audit.jsonl for auditing and analytics.
"""

import json
import os
from datetime import datetime
from pathlib import Path

LOG_DIR  = Path("logs")
LOG_FILE = LOG_DIR / "audit.jsonl"


def log_interaction(
    query: str,
    intent: str,
    answer: str,
    sources: list[str],
    node_trace: list[str],
    retry_count: int = 0,
    approval_status: str = "n/a",
    confidence: str = "n/a",
    rewritten_query: str = "",
) -> None:
    """Append one interaction record to the audit log."""
    LOG_DIR.mkdir(exist_ok=True)

    record = {
        "timestamp":       datetime.now().isoformat(),
        "query":           query,
        "rewritten_query": rewritten_query,
        "intent":          intent,
        "approval_status": approval_status,
        "sources":         sources,
        "node_trace":      node_trace,
        "retry_count":     retry_count,
        "confidence":      confidence,
        "answer_preview":  answer[:200] + ("…" if len(answer) > 200 else ""),
    }

    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def read_audit_log(last_n: int = 50) -> list[dict]:
    """Read the last N records from the audit log."""
    if not LOG_FILE.exists():
        return []
    records = []
    with open(LOG_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return records[-last_n:]
