from __future__ import annotations

import json
import math
import os
import sqlite3
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

# Streamlit Community Cloud's app directory is not a durable database volume.
# /tmp is writable there; set AEROSENSE_DB_PATH to a mounted volume or managed
# database adapter path when running in an environment with persistent storage.
_DEFAULT_DB = Path(tempfile.gettempdir()) / "aerosense_history.db"
DB_PATH = Path(os.environ.get("AEROSENSE_DB_PATH", str(_DEFAULT_DB))).expanduser()


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    """Open a short-lived SQLite connection with bounded lock waiting."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 30000")
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Create the history schema and indexes if they do not already exist."""
    with connect() as con:
        con.execute("PRAGMA journal_mode = WAL")
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS observations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                engine_id INTEGER NOT NULL,
                cycle INTEGER NOT NULL,
                predicted_rul REAL NOT NULL,
                health_status TEXT NOT NULL,
                sensor_snapshot TEXT NOT NULL DEFAULT '{}'
            )
            """
        )
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                engine_id INTEGER NOT NULL,
                cycle INTEGER NOT NULL,
                predicted_rul REAL NOT NULL,
                severity TEXT NOT NULL
            )
            """
        )
        con.execute(
            "CREATE INDEX IF NOT EXISTS idx_observations_created "
            "ON observations(created_at DESC)"
        )
        con.execute(
            "CREATE INDEX IF NOT EXISTS idx_observations_engine_cycle "
            "ON observations(engine_id, cycle)"
        )
        con.execute(
            "CREATE INDEX IF NOT EXISTS idx_alerts_created "
            "ON alerts(created_at DESC)"
        )


def _validated_values(
    engine_id: int,
    cycle: int,
    predicted_rul: float,
    health_status: str,
    sensor_snapshot: dict[str, Any] | None,
) -> tuple[int, int, float, str, str]:
    def positive_integer(value: Any, field_name: str) -> int:
        if isinstance(value, bool):
            raise ValueError(f"{field_name} must be a positive integer.")
        try:
            numeric = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{field_name} must be a positive integer.") from exc
        if not math.isfinite(numeric) or numeric <= 0 or not numeric.is_integer():
            raise ValueError(f"{field_name} must be a positive integer.")
        return int(numeric)

    engine_id = positive_integer(engine_id, "engine_id")
    cycle = positive_integer(cycle, "cycle")
    predicted_rul = float(predicted_rul)
    health_status = str(health_status)
    if not math.isfinite(predicted_rul) or predicted_rul < 0:
        raise ValueError("predicted_rul must be a finite, non-negative number.")
    if health_status not in {"Healthy", "Warning", "Critical"}:
        raise ValueError("health_status must be Healthy, Warning, or Critical.")
    snapshot_json = json.dumps(sensor_snapshot or {}, allow_nan=False)
    return engine_id, cycle, predicted_rul, health_status, snapshot_json


def save_observation(
    engine_id: int,
    cycle: int,
    predicted_rul: float,
    health_status: str,
    sensor_snapshot: dict[str, Any] | None = None,
) -> None:
    """Persist one prediction and, when applicable, its alert in one transaction."""
    values = _validated_values(
        engine_id, cycle, predicted_rul, health_status, sensor_snapshot
    )
    engine_id, cycle, predicted_rul, health_status, snapshot_json = values
    with connect() as con:
        con.execute(
            """
            INSERT INTO observations
                (engine_id, cycle, predicted_rul, health_status, sensor_snapshot)
            VALUES (?, ?, ?, ?, ?)
            """,
            (engine_id, cycle, predicted_rul, health_status, snapshot_json),
        )
        if health_status in {"Warning", "Critical"}:
            con.execute(
                """
                INSERT INTO alerts (engine_id, cycle, predicted_rul, severity)
                VALUES (?, ?, ?, ?)
                """,
                (engine_id, cycle, predicted_rul, health_status),
            )


def load_history(limit: int = 500) -> pd.DataFrame:
    limit = max(1, min(int(limit), 5000))
    with connect() as con:
        return pd.read_sql_query(
            """
            SELECT id, created_at, engine_id, cycle, predicted_rul, health_status
            FROM observations ORDER BY id DESC LIMIT ?
            """,
            con,
            params=(limit,),
        )


def load_alerts(limit: int = 300) -> pd.DataFrame:
    limit = max(1, min(int(limit), 5000))
    with connect() as con:
        return pd.read_sql_query(
            """
            SELECT id, created_at, engine_id, cycle, predicted_rul, severity
            FROM alerts ORDER BY id DESC LIMIT ?
            """,
            con,
            params=(limit,),
        )
