"""Read-only SQL in layers. Each layer works even if the one before it is fooled.

1. A real parser (sqlglot): one statement, SELECT only, known tables only.
2. SQLite's own authorizer: refuses writes, other tables and unlisted functions as it compiles.
3. Limits: time, rows, value size.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp

from .data import ALLOWED_TABLES, snapshot

MAX_SQL_CHARS = 2000
MAX_ROWS = 40
MAX_SECONDS = 1.5
FUNCTIONS = frozenset(
    "sum count avg min max total round abs coalesce ifnull nullif iif lower upper trim substr substring length instr "
    "like strftime date julianday group_concat row_number rank dense_rank lag lead first_value last_value ntile".split()
)


class Blocked(Exception):
    """A query that was refused, and which layer refused it."""

    def __init__(self, layer: str, reason: str):
        super().__init__(reason)
        self.layer, self.reason = layer, reason


@dataclass
class Result:
    columns: list[str]
    rows: list[list]
    total_rows: int
    truncated: bool
    ms: int
    check: dict | None = field(default=None)


def check_sql(sql: str) -> None:
    if len(sql) > MAX_SQL_CHARS:
        raise Blocked("Limits", f"Queries are capped at {MAX_SQL_CHARS} characters.")
    try:
        statements = [s for s in sqlglot.parse(sql, read="sqlite") if s is not None]
    except (sqlglot.errors.SqlglotError, RecursionError):
        raise Blocked("SQL parser", "That is not a query I can parse, so it was not run.") from None
    if len(statements) != 1:
        raise Blocked("SQL parser", "Exactly one statement is allowed per query.")
    root = statements[0]
    if isinstance(root, (exp.Column, exp.Alias, exp.Literal)):
        raise Blocked("Query error", "this is not a complete command")
    if not isinstance(root, (exp.Select, exp.SetOperation)):
        raise Blocked("SQL parser", f"Only SELECT is allowed. This is {root.key.upper()}.")
    if not any(root.find_all(exp.Table)):
        # Otherwise "SELECT 42" would turn a made-up number into a query result.
        raise Blocked("Query error", "a query has to read from a table")
    local = {cte.alias_or_name.lower() for cte in root.find_all(exp.CTE)}
    for table in root.find_all(exp.Table):
        name = table.name.lower()
        if table.db or (name not in ALLOWED_TABLES and name not in local):
            raise Blocked("SQL parser", f"The table {table.sql()[:60]} is not on the allowed list.")


def _authorize(action, arg1, arg2, _db, _source):
    if action == sqlite3.SQLITE_SELECT:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_READ and (arg1 or "").lower() in ALLOWED_TABLES:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() in FUNCTIONS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


class ReadOnlyDb:
    """One visitor's private, read-only copy of the database."""

    def __init__(self) -> None:
        self._db = sqlite3.connect(":memory:", check_same_thread=False)
        self._db.deserialize(snapshot())
        self._db.execute("PRAGMA query_only = ON")
        self._db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 200_000)
        self._db.set_authorizer(_authorize)

    def __enter__(self) -> "ReadOnlyDb":
        return self

    def __exit__(self, *_exc) -> None:
        self._db.close()

    def execute_unparsed(self, sql: str) -> Result:
        """Layers 2 and 3 only. Used by run(), and by the attack demo to show the database refusing alone."""
        started = time.monotonic()
        self._db.set_progress_handler(lambda: time.monotonic() - started > MAX_SECONDS, 2000)
        try:
            cursor = self._db.execute(sql)
            rows, total = [], 0
            for row in cursor:
                total += 1
                if total <= MAX_ROWS:
                    rows.append(list(row))
                if total >= 5000:
                    break
        except sqlite3.OperationalError as error:
            if "interrupted" in str(error):
                raise Blocked("Limits", f"Stopped after {MAX_SECONDS} seconds.") from None
            if "not authorized" in str(error):
                raise Blocked("Database permissions", "The database refused a function that is not on the allowed list.") from None
            raise Blocked("Query error", str(error)) from None
        except sqlite3.DatabaseError as error:
            text = str(error)
            if "not authorized" in text or "prohibited" in text:
                raise Blocked("Database permissions", "The database connection itself refused: read-only, listed tables only.") from None
            raise Blocked("Query error", text) from None
        finally:
            self._db.set_progress_handler(None, 0)
        columns = [item[0] for item in cursor.description or []]
        return Result(columns, rows, total, total > len(rows), max(1, round((time.monotonic() - started) * 1000)))

    def run(self, sql: str) -> Result:
        check_sql(sql)
        return self.execute_unparsed(sql)

    def run_checked(self, sql: str, sum_column: str | None, total_sql: str | None) -> Result:
        """Run a breakdown and compare its parts with the total from a second query."""
        result = self.run(sql)
        if not (sum_column and total_sql and sum_column in result.columns):
            return result
        index = result.columns.index(sum_column)
        parts = sum(row[index] for row in result.rows if isinstance(row[index], (int, float)))
        total_rows = self.run(total_sql).rows
        total = total_rows[0][0] if total_rows and isinstance(total_rows[0][0], (int, float)) else None
        if total is not None:
            ok = abs(parts - total) <= max(1.0, abs(total) * 0.001)
            result.check = {"parts": round(parts, 2), "total": round(total, 2), "ok": ok}
        return result
