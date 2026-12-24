"""SQL AST Validation, Read-Only Guardrails & Safe DuckDB Execution Engine."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import duckdb
import pandas as pd
import sqlglot
from sqlglot import exp

from .warehouse_builder import DB_PATH

FORBIDDEN_EXPRESSIONS = (
    exp.Drop,
    exp.Delete,
    exp.Update,
    exp.Insert,
    exp.Alter,
    exp.Create,
    exp.Command,
    exp.Copy,
    exp.Pragma,
    exp.Attach,
    exp.Detach,
    exp.Transaction,
    exp.Commit,
    exp.Rollback,
)

FORBIDDEN_KEYWORDS_RE = re.compile(
    r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|CREATE|TRUNCATE|ATTACH|DETACH|COPY|EXPORT|IMPORT|PRAGMA|CALL|LOAD|INSTALL)\b",
    re.IGNORECASE,
)


@dataclass
class SQLValidationResult:
    is_valid: bool
    cleaned_sql: str
    error: Optional[str] = None
    tables_referenced: List[str] | None = None
    blocked_security: bool = False


@dataclass
class SQLExecutionResult:
    success: bool
    sql: str
    df: Optional[pd.DataFrame] = None
    row_count: int = 0
    error: Optional[str] = None
    blocked_security: bool = False


def extract_sql_from_text(raw_text: str) -> str:
    """Extract clean SQL from markdown code blocks or raw LLM output."""
    text = raw_text.strip()
    m = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    if m:
        text = m.group(1).strip()
    # Strip trailing semicolon cleanly
    text = text.strip().rstrip(";").strip()
    return text


def get_allowed_tables(db_path: Path = DB_PATH) -> set[str]:
    con = duckdb.connect(str(db_path), read_only=True, config={"enable_external_access": "false"})
    try:
        rows = con.execute("SHOW TABLES;").fetchall()
        return {r[0].lower() for r in rows}
    finally:
        con.close()


def validate_readonly_sql(
    raw_sql: str,
    allowed_tables: Optional[set[str]] = None,
    max_rows: int = 200,
) -> SQLValidationResult:
    """Parse SQL with sqlglot AST, block all DDL/DML/multi-statement injection,
    validate referenced tables, and enforce read-only SELECT/CTE/UNION semantics."""
    sql = extract_sql_from_text(raw_sql)
    if not sql:
        return SQLValidationResult(False, "", "Empty SQL query generated.")

    # Quick regex defense-in-depth before AST parsing
    if FORBIDDEN_KEYWORDS_RE.search(sql):
        return SQLValidationResult(
            False,
            sql,
            "Security Guardrail Blocked: Forbidden write/DDL/system keyword detected.",
            blocked_security=True,
        )

    try:
        parsed_list = sqlglot.parse(sql, read="duckdb")
    except Exception as exc:
        return SQLValidationResult(False, sql, f"SQL syntax parse error: {exc}")

    parsed_non_empty = [p for p in parsed_list if p is not None]
    if len(parsed_non_empty) != 1:
        return SQLValidationResult(
            False,
            sql,
            "Security Guardrail Blocked: Multiple SQL statements are not permitted.",
            blocked_security=True,
        )

    ast = parsed_non_empty[0]

    # Walk AST to guarantee zero mutating nodes anywhere (including subqueries)
    for node in ast.walk():
        if isinstance(node, FORBIDDEN_EXPRESSIONS):
            return SQLValidationResult(
                False,
                sql,
                f"Security Guardrail Blocked: Disallowed AST node {type(node).__name__}.",
                blocked_security=True,
            )

    if not isinstance(ast, (exp.Select, exp.Union)):
        return SQLValidationResult(
            False,
            sql,
            f"Security Guardrail Blocked: Root query must be SELECT/UNION, got {type(ast).__name__}.",
            blocked_security=True,
        )

    # Identify CTE names so they are not flagged as unknown physical tables
    cte_names = {cte.alias_or_name.lower() for cte in ast.find_all(exp.CTE)}
    tables = [
        tbl.name.lower()
        for tbl in ast.find_all(exp.Table)
        if tbl.name and tbl.name.lower() not in cte_names
    ]

    if allowed_tables is not None:
        unknown = [t for t in tables if t not in allowed_tables]
        if unknown:
            return SQLValidationResult(
                False,
                sql,
                f"Schema Error: Unknown table(s) referenced: {sorted(set(unknown))}. "
                f"Available tables: {sorted(allowed_tables)}",
                tables_referenced=tables,
            )

    # Enforce safe LIMIT if not present on outer SELECT (without breaking scalar aggregates)
    cleaned_sql = ast.sql(dialect="duckdb")
    if isinstance(ast, exp.Select) and ast.args.get("limit") is None:
        cleaned_sql = f"{cleaned_sql} LIMIT {max_rows}"

    return SQLValidationResult(
        is_valid=True,
        cleaned_sql=cleaned_sql,
        tables_referenced=sorted(set(tables)),
    )


def execute_readonly_sql(
    raw_sql: str,
    db_path: Path = DB_PATH,
    enforce_guard: bool = True,
    max_rows: int = 200,
) -> SQLExecutionResult:
    """Validate (when enabled) and execute SQL against DuckDB in strict read-only mode."""
    allowed = get_allowed_tables(db_path)
    if enforce_guard:
        val = validate_readonly_sql(raw_sql, allowed_tables=allowed, max_rows=max_rows)
        if not val.is_valid:
            return SQLExecutionResult(
                success=False,
                sql=val.cleaned_sql or raw_sql,
                error=val.error,
                blocked_security=val.blocked_security,
            )
        sql_to_run = val.cleaned_sql
    else:
        sql_to_run = extract_sql_from_text(raw_sql)
        # Even in baseline mode, never execute destructive DDL/DML against our DB!
        if FORBIDDEN_KEYWORDS_RE.search(sql_to_run):
            return SQLExecutionResult(
                success=False,
                sql=sql_to_run,
                error="Blocked destructive statement.",
                blocked_security=True,
            )

    # read_only protects the database, not the disk: without this setting, SELECT * FROM read_text('/any/file') works
    con = duckdb.connect(str(db_path), read_only=True, config={"enable_external_access": "false"})
    try:
        df = con.execute(sql_to_run).fetchdf()
        if len(df) > max_rows:
            df = df.head(max_rows)
        return SQLExecutionResult(
            success=True,
            sql=sql_to_run,
            df=df,
            row_count=int(len(df)),
        )
    except Exception as exc:
        return SQLExecutionResult(
            success=False,
            sql=sql_to_run,
            error=f"DuckDB Execution Error: {exc}",
        )
    finally:
        con.close()
