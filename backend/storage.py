from __future__ import annotations
import json
import sqlite3
from pathlib import Path
import pandas as pd

DB_PATH = Path(__file__).resolve().parents[1] / "aerosense_history.db"

def connect():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with connect() as con:
        con.execute("""
        CREATE TABLE IF NOT EXISTS observations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            engine_id INTEGER NOT NULL,
            cycle INTEGER NOT NULL,
            predicted_rul REAL NOT NULL,
            health_status TEXT NOT NULL,
            sensor_snapshot TEXT
        )""")
        con.execute("""
        CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            engine_id INTEGER NOT NULL,
            cycle INTEGER NOT NULL,
            predicted_rul REAL NOT NULL,
            severity TEXT NOT NULL
        )""")

def save_observation(engine_id, cycle, predicted_rul, health_status, sensor_snapshot=None):
    with connect() as con:
        con.execute("""INSERT INTO observations
        (engine_id,cycle,predicted_rul,health_status,sensor_snapshot)
        VALUES (?,?,?,?,?)""",
        (int(engine_id), int(cycle), float(predicted_rul), str(health_status),
         json.dumps(sensor_snapshot or {})))
        if health_status in ("Warning", "Critical"):
            con.execute("""INSERT INTO alerts (engine_id,cycle,predicted_rul,severity)
            VALUES (?,?,?,?)""", (int(engine_id), int(cycle), float(predicted_rul), str(health_status)))

def load_history(limit=500):
    with connect() as con:
        return pd.read_sql_query(
            "SELECT id,created_at,engine_id,cycle,predicted_rul,health_status FROM observations ORDER BY id DESC LIMIT ?",
            con, params=(int(limit),))

def load_alerts(limit=300):
    with connect() as con:
        return pd.read_sql_query(
            "SELECT id,created_at,engine_id,cycle,predicted_rul,severity FROM alerts ORDER BY id DESC LIMIT ?",
            con, params=(int(limit),))
