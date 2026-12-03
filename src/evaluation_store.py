import sqlite3
from contextlib import closing
from pathlib import Path
from datetime import datetime


DEFAULT_DB_PATH = Path(__file__).resolve().parents[1] / "outputs" / "riwayat_penilaian.sqlite3"


def initialize_store(db_path=DEFAULT_DB_PATH):
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(str(db_path))) as connection:
        with connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS evaluations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    employee_name TEXT NOT NULL,
                    division TEXT NOT NULL,
                    period_month TEXT NOT NULL,
                    evaluated_on TEXT NOT NULL,
                    productivity INTEGER NOT NULL CHECK (productivity BETWEEN 0 AND 100),
                    discipline INTEGER NOT NULL CHECK (discipline BETWEEN 0 AND 100),
                    score REAL NOT NULL,
                    category TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
            """)


def save_evaluation(
    employee_name,
    division,
    period_month,
    evaluated_on,
    productivity,
    discipline,
    score,
    category,
    db_path=DEFAULT_DB_PATH,
):
    initialize_store(db_path)
    with closing(sqlite3.connect(str(db_path))) as connection:
        with connection:
            connection.execute("""
                INSERT INTO evaluations (
                    employee_name, division, period_month, evaluated_on,
                    productivity, discipline, score, category, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                employee_name,
                division,
                period_month,
                evaluated_on,
                int(productivity),
                int(discipline),
                float(score),
                category,
                datetime.now().isoformat(timespec="seconds"),
            ))


def get_evaluations(db_path=DEFAULT_DB_PATH):
    initialize_store(db_path)
    with closing(sqlite3.connect(str(db_path))) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute("""
            SELECT id, employee_name, division, period_month, evaluated_on,
                   productivity, discipline, score, category, created_at
            FROM evaluations
            ORDER BY created_at DESC, id DESC
        """).fetchall()
    return [dict(row) for row in rows]
