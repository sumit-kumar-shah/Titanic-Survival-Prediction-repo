"""
database.py — SQLite prediction history.
Built-in sqlite3 — available in all Python versions.
"""
import sqlite3
import json
from pathlib import Path
from datetime import datetime

DB = Path(__file__).parent.parent / 'data' / 'predictions.db'


def init_db():
    con = sqlite3.connect(str(DB))
    con.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            ts          TEXT,
            pclass      INTEGER,
            sex         INTEGER,
            age         REAL,
            sibsp       INTEGER,
            parch       INTEGER,
            fare        REAL,
            embarked    INTEGER,
            title       INTEGER,
            family_size INTEGER,
            is_alone    INTEGER,
            fare_band   INTEGER,
            survival    TEXT,
            probability REAL,
            chance_level TEXT
        )
    """)
    con.commit()
    con.close()


def insert(data):
    con = sqlite3.connect(str(DB))
    con.execute("""
        INSERT INTO predictions
        (ts,pclass,sex,age,sibsp,parch,fare,embarked,title,
         family_size,is_alone,fare_band,survival,probability,chance_level)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    """, (
        datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S'),
        data['pclass'], data['sex'], data['age'],
        data['sibsp'],  data['parch'], data['fare'],
        data['embarked'], data['title'], data['family_size'],
        data['is_alone'], data['fare_band'],
        data['survival'], data['probability'], data['chance_level'],
    ))
    con.commit()
    con.close()


def get_history(limit=20):
    con = sqlite3.connect(str(DB))
    con.row_factory = sqlite3.Row
    rows = con.execute(
        'SELECT * FROM predictions ORDER BY id DESC LIMIT ?', (limit,)
    ).fetchall()
    con.close()
    return [dict(r) for r in rows]
