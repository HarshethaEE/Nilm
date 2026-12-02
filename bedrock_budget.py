"""Local rolling-window budget tracking for direct Bedrock requests."""
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from judge_config import (
    BUDGET_DURATION_DAYS,
    BUDGET_USD,
    INPUT_COST_PER_MILLION,
    OUTPUT_COST_PER_MILLION,
)
from config import OUT_PATH


DB_PATH = Path(OUT_PATH) / "bedrock_budget.sqlite3"


class BudgetExceededError(RuntimeError):
    pass


def _connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.execute("PRAGMA busy_timeout=30000")
    conn.execute(
        """CREATE TABLE IF NOT EXISTS requests (
            id INTEGER PRIMARY KEY,
            created_at TEXT NOT NULL,
            reserved_usd REAL NOT NULL,
            actual_usd REAL,
            status TEXT NOT NULL CHECK (status IN ('reserved', 'settled'))
        )"""
    )
    return conn


def _now():
    return datetime.now(timezone.utc)


def _committed_cost(conn, cutoff):
    row = conn.execute(
        """SELECT COALESCE(SUM(
            CASE WHEN status = 'settled' THEN actual_usd ELSE reserved_usd END
        ), 0) FROM requests WHERE created_at >= ?""",
        (cutoff.isoformat(),),
    ).fetchone()
    return float(row[0])


def reserve_budget(input_text, max_tokens, retries):
    input_token_ceiling = len(input_text.encode("utf-8")) + 512
    one_attempt = (
        input_token_ceiling * INPUT_COST_PER_MILLION
        + max_tokens * OUTPUT_COST_PER_MILLION
    ) / 1_000_000
    reservation = one_attempt * retries
    now = _now()
    cutoff = now - timedelta(days=BUDGET_DURATION_DAYS)
    conn = _connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        committed = _committed_cost(conn, cutoff)
        if committed + reservation > BUDGET_USD:
            raise BudgetExceededError(
                f"Bedrock rolling {BUDGET_DURATION_DAYS}-day budget would be exceeded: "
                f"${committed:.4f} used or reserved, ${reservation:.4f} required, "
                f"${BUDGET_USD:.2f} limit. Usage is tracked in {DB_PATH}."
            )
        cursor = conn.execute(
            "INSERT INTO requests (created_at, reserved_usd, status) VALUES (?, ?, 'reserved')",
            (now.isoformat(), reservation),
        )
        request_id = cursor.lastrowid
        conn.commit()
        return request_id, reservation
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def token_cost(usage):
    try:
        input_tokens = int(usage["inputTokens"])
        output_tokens = int(usage["outputTokens"])
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"Bedrock response did not include valid token usage: {usage!r}") from exc
    return (
        input_tokens * INPUT_COST_PER_MILLION
        + output_tokens * OUTPUT_COST_PER_MILLION
    ) / 1_000_000


def settle_budget(request_id, actual_usd):
    conn = _connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        cursor = conn.execute(
            "UPDATE requests SET actual_usd = ?, status = 'settled' "
            "WHERE id = ? AND status = 'reserved'",
            (actual_usd, request_id),
        )
        if cursor.rowcount != 1:
            raise RuntimeError(f"Could not settle Bedrock budget reservation {request_id}.")
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
