import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evaluation_store import get_evaluations, save_evaluation


def test_same_employee_month_assessments_are_kept(tmp_path):
    db_path = tmp_path / "evaluations.sqlite3"

    save_evaluation(
        "Budi Santoso", "IT", "2026-12", "2026-12-01",
        60, 65, 62.5, "Baik", db_path,
    )
    save_evaluation(
        "Budi Santoso", "IT", "2026-12", "2026-12-15",
        70, 75, 72.5, "Baik", db_path,
    )

    records = get_evaluations(db_path)

    assert len(records) == 2
    assert [record["evaluated_on"] for record in records] == ["2026-12-15", "2026-12-01"]
    assert [record["productivity"] for record in records] == [70, 60]
