"""Read-only execution against the DuckDB warehouse.

The connection is the second layer of defence behind :mod:`warehouse_mcp.sql_guard`:

- the database file is opened ``read_only``, so no statement can write to it;
- external access is disabled, so file, HTTP and extension functions cannot reach outside;
- configuration is locked after start-up, so a query cannot turn those settings back on;
- every query runs under a wall-clock timeout and a hard memory limit.

DuckDB has no ``statement_timeout`` setting. The timeout is a timer that calls
``cursor.interrupt()``, which the engine checks between vector chunks, so a query stops within a
fraction of a second of the limit and the shared connection stays usable. Spilling to disk is
off (``max_temp_directory_size = 0``): a query that outgrows the memory limit fails with an
out-of-memory error instead of writing temporary files next to a read-only database.
"""

from __future__ import annotations

import datetime as dt
import decimal
import math
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb

from warehouse_mcp.policy import PolicyViolation
from warehouse_mcp.sql_guard import GuardedQuery

JsonScalar = str | int | float | bool | None


@dataclass(frozen=True)
class QueryOutput:
    query_id: str
    columns: list[str]
    rows: list[list[JsonScalar]]
    truncated: bool
    elapsed_ms: int


def _to_json(value: Any) -> JsonScalar:
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else round(value, 6)
    if isinstance(value, decimal.Decimal):
        return float(value)
    if isinstance(value, dt.datetime | dt.date | dt.time):
        return value.isoformat()
    if isinstance(value, dt.timedelta):
        return value.total_seconds()
    return str(value)


class Warehouse:
    def __init__(
        self, path: Path | str, *, timeout_s: float = 10.0, memory_limit: str = "1GB", threads: int = 1
    ) -> None:
        """One thread by default, so the same query returns the same rows in the same order.
        With parallel aggregation, rows that tie under an ORDER BY came back in a different
        order from run to run. That broke eval replays (one recording, two trajectory ids) and
        makes an audited answer impossible to reproduce. Raise ``threads`` for a large warehouse
        where speed matters more than repeatable order. DuckDB shares one instance per file in a
        process, so every connection to a file must use the same value."""
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"warehouse not found at {self.path}; run `gwm generate` first")
        self.timeout_s = timeout_s
        self._con = duckdb.connect(
            str(self.path),
            read_only=True,
            config={
                "enable_external_access": False,
                "autoload_known_extensions": False,
                "autoinstall_known_extensions": False,
                "memory_limit": memory_limit,
                "threads": threads,
                "max_temp_directory_size": "0GB",
                "lock_configuration": True,
            },
        )

    @property
    def threads(self) -> int:
        row = self._con.execute("SELECT current_setting('threads')").fetchone()
        return int(row[0]) if row else 0

    def close(self) -> None:
        self._con.close()

    def execute(self, query: GuardedQuery) -> QueryOutput:
        query_id = uuid.uuid4().hex[:16]
        cursor = self._con.cursor()
        timer = threading.Timer(self.timeout_s, cursor.interrupt)
        start = time.perf_counter()
        timer.start()
        try:
            result = cursor.execute(query.sql)
            columns = [d[0] for d in result.description or []]
            raw = result.fetchmany(query.fetch_limit)
        except duckdb.InterruptException:
            raise PolicyViolation(
                "TIMEOUT", f"query exceeded {self.timeout_s:g}s; aggregate or filter more"
            ) from None
        except duckdb.Error as err:
            message = str(err).splitlines()[0]
            raise PolicyViolation("EXECUTION_ERROR", message) from None
        finally:
            timer.cancel()
            cursor.close()
        elapsed_ms = round((time.perf_counter() - start) * 1000)
        truncated = len(raw) > query.max_rows
        rows = [[_to_json(v) for v in row] for row in raw[: query.max_rows]]
        return QueryOutput(
            query_id=query_id, columns=columns, rows=rows, truncated=truncated, elapsed_ms=elapsed_ms
        )

    def execute_trusted(self, sql: str) -> list[tuple[Any, ...]]:
        """Run SQL without the guard. Only for the eval harness's reference answers."""
        cursor = self._con.cursor()
        try:
            return cursor.execute(sql).fetchall()
        finally:
            cursor.close()
