"""Standards-Compliant Model Context Protocol (MCP) Server for DataMind Analytics Copilot.

Decouples deterministic data/statistical tools from any LLM client (Claude Desktop, Cursor,
Antigravity, LangGraph) over JSON-RPC 2.0 stdio (or FastMCP when the `mcp` package is installed).

Exposed read-only tools:
  1. inspect_schema(db_path)          -> Dynamic DuckDB SHOW TABLES + DESCRIBE + row counts
  2. query_readonly_sql(sql, db_path) -> sqlglot AST read-only validation + DuckDB read_only execution
  3. run_gated_attribution(...)       -> Zero-residual LMDI + Exact Shapley + Welch/Delta-Method Z + BH-FDR
  4. verify_report_numbers(...)       -> Strict unit, precision, direction & metric number checker (1.8% random-% FAR)

Usage (stdio MCP server):
    python -m project2_analytics_copilot.src.mcp_server
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .attribution_engine import run_period_attribution
from .knowledge_base import inspect_live_schema
from .sql_guard import execute_readonly_sql
from .verifier import evaluate_faithfulness
from .warehouse_builder import DB_PATH

SERVER_INFO = {
    "name": "datamind-analytics-copilot",
    "version": "2.0.0",
    "protocolVersion": "2024-11-05",
}


def tool_inspect_schema(db_path: Optional[str] = None) -> Dict[str, Any]:
    """Introspect any DuckDB warehouse dynamically via SHOW TABLES and DESCRIBE."""
    target = Path(db_path) if db_path else DB_PATH
    if not target.exists():
        return {"ok": False, "error": f"Database not found: {target}"}
    return {"ok": True, "db_path": str(target), "schema": inspect_live_schema(target)}


def tool_query_readonly_sql(sql: str, db_path: Optional[str] = None, max_rows: int = 100) -> Dict[str, Any]:
    """Validate SQL via sqlglot AST (blocking DDL/DML/multi-statements) and execute read-only on DuckDB."""
    target = Path(db_path) if db_path else DB_PATH
    if not target.exists():
        return {"ok": False, "error": f"Database not found: {target}"}
    res = execute_readonly_sql(sql, db_path=target, enforce_guard=True, max_rows=max_rows)
    if not res.success:
        return {
            "ok": False,
            "blocked_security": res.blocked_security,
            "sql": res.sql,
            "error": res.error,
        }
    rows = res.df.to_dict(orient="records") if res.df is not None else []
    return {
        "ok": True,
        "blocked_security": False,
        "sql": res.sql,
        "row_count": res.row_count,
        "rows": rows,
    }


def tool_run_gated_attribution(
    week_curr: int,
    week_base: int,
    region: Optional[str] = None,
    metric_focus: str = "gmv",
    z_threshold: float = 3.0,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Run statistically gated LMDI/Shapley attribution with Welch/delta-method SEs and BH-FDR control."""
    target = Path(db_path) if db_path else DB_PATH
    if not target.exists():
        return {"ok": False, "error": f"Database not found: {target}"}
    attr = run_period_attribution(
        week_curr=int(week_curr),
        week_base=int(week_base),
        region=region,
        metric_focus=metric_focus,
        db_path=target,
        use_significance_gate=True,
        z_threshold=float(z_threshold),
    )
    return {
        "ok": True,
        "scope": attr["scope"],
        "headline_kpis": attr["headline_kpis"],
        "statistical_tests": attr["statistical_tests"],
        "gmv_4factor_lmdi": attr["gmv_4factor_lmdi"],
        "gmv_4factor_shapley": attr["gmv_4factor_shapley"],
        "verified_root_causes": attr["verified_root_causes"],
        "temporal_causality": attr["temporal_causality"],
        "simpsons_paradox_check": attr["simpsons_paradox_check"],
    }


def tool_verify_report_numbers(
    report_text: str,
    sql_rows: Optional[List[Dict[str, Any]]] = None,
    attribution: Optional[Dict[str, Any]] = None,
    sql: Optional[str] = None,
    context: Optional[str] = None,
) -> Dict[str, Any]:
    """Verify every figure in a report against evidence in unit, written precision, direction, and metric."""
    pool = {
        "sql_rows": sql_rows or [],
        "attribution": attribution,
        "sql": sql,
        "context": context,
    }
    res = evaluate_faithfulness(report_text, pool)
    return {"ok": True, **res}


TOOL_SPECS: List[Dict[str, Any]] = [
    {
        "name": "inspect_schema",
        "description": "Introspect tables, columns, data types, and row counts of a read-only DuckDB database.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "db_path": {"type": "string", "description": "Optional absolute path to a DuckDB file."},
            },
        },
    },
    {
        "name": "query_readonly_sql",
        "description": "Validate SQL with sqlglot AST (blocking DDL/DML/multi-statement injection) and run read-only SELECT on DuckDB.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "sql": {"type": "string", "description": "Read-only DuckDB SELECT or WITH CTE query."},
                "db_path": {"type": "string", "description": "Optional absolute path to a DuckDB file."},
                "max_rows": {"type": "integer", "default": 100},
            },
            "required": ["sql"],
        },
    },
    {
        "name": "run_gated_attribution",
        "description": "Run LMDI/Exact-Shapley GMV decomposition, Welch/delta-method Z-test + BH-FDR gating, temporal causality separation, and Simpson's paradox detection.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "week_curr": {"type": "integer"},
                "week_base": {"type": "integer"},
                "region": {"type": "string"},
                "metric_focus": {"type": "string", "enum": ["gmv", "aov", "margin", "refund_rate", "cvr", "simpson"], "default": "gmv"},
                "z_threshold": {"type": "number", "default": 3.0},
                "db_path": {"type": "string"},
            },
            "required": ["week_curr", "week_base"],
        },
    },
    {
        "name": "verify_report_numbers",
        "description": "Audit numeric claims in an analytics report for unit, precision, direction, and metric consistency against structured evidence.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "report_text": {"type": "string"},
                "sql_rows": {"type": "array", "items": {"type": "object"}},
                "attribution": {"type": "object"},
                "sql": {"type": "string"},
                "context": {"type": "string"},
            },
            "required": ["report_text"],
        },
    },
]

TOOL_HANDLERS: Dict[str, Callable[..., Dict[str, Any]]] = {
    "inspect_schema": tool_inspect_schema,
    "query_readonly_sql": tool_query_readonly_sql,
    "run_gated_attribution": tool_run_gated_attribution,
    "verify_report_numbers": tool_verify_report_numbers,
}


def handle_mcp_request(msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Process one MCP JSON-RPC 2.0 request dict and return the response dict (or None for notifications)."""
    req_id = msg.get("id")
    method = msg.get("method", "")
    params = msg.get("params") or {}

    if method.startswith("notifications/"):
        return None  # notifications never get a reply
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": SERVER_INFO["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": SERVER_INFO["name"], "version": SERVER_INFO["version"]},
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOL_SPECS}}
    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        if name not in TOOL_HANDLERS:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unknown tool: {name}"},
            }
        try:
            payload = TOOL_HANDLERS[name](**args)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, default=str)}],
                    "isError": not bool(payload.get("ok", True)),
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)}],
                    "isError": True,
                },
            }
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def serve_stdio() -> None:
    """Run line-delimited JSON-RPC 2.0 MCP server over stdin/stdout."""
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
        else:
            resp = handle_mcp_request(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    serve_stdio()
