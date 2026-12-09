"""End-to-end invariant and determinism tests on listings.csv."""

import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dlf.cli import run_pipeline
from dlf.config import load_config
from dlf.match import check_hard_conflict

ROOT = Path(__file__).resolve().parents[1]


def test_groups_csv_invariants_and_determinism(tmp_path: Path) -> None:
    cfg = load_config(ROOT / "config.yaml")
    out1 = tmp_path / "groups1.csv"
    rev1 = tmp_path / "review1.csv"
    out2 = tmp_path / "groups2.csv"
    rev2 = tmp_path / "review2.csv"

    records1, groups1, assignments1, _, review1, summary1 = run_pipeline(
        input_path=ROOT / "listings.csv",
        out_path=out1,
        review_path=rev1,
        cfg=cfg,
        gold_path=ROOT / "tests" / "gold_labels.csv",
    )
    _, _, _, _, _, summary2 = run_pipeline(
        input_path=ROOT / "listings.csv",
        out_path=out2,
        review_path=rev2,
        cfg=cfg,
        gold_path=ROOT / "tests" / "gold_labels.csv",
    )

    # Exact determinism across runs
    assert out1.read_text(encoding="utf-8") == out2.read_text(encoding="utf-8")
    assert rev1.read_text(encoding="utf-8") == rev2.read_text(encoding="utf-8")
    assert summary1.distinct_products == summary2.distinct_products

    with (ROOT / "listings.csv").open("r", encoding="utf-8", newline="") as handle:
        input_ids = [row["id"] for row in csv.DictReader(handle)]

    with out1.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == ["id", "group_id"]
        out_rows = list(reader)

    assert len(out_rows) == 500
    out_ids = [r["id"] for r in out_rows]
    assert len(set(out_ids)) == 500
    assert set(out_ids) == set(input_ids)
    assert all(r["group_id"].startswith("G-") for r in out_rows)

    # No group may contain any pair violating a hard rule
    rec_map = {r.id: r for r in records1}
    for g in groups1:
        for i in range(len(g.member_ids)):
            for j in range(i + 1, len(g.member_ids)):
                conflict = check_hard_conflict(
                    rec_map[g.member_ids[i]],
                    rec_map[g.member_ids[j]],
                    merge_colours=False,
                )
                assert conflict is None, f"Group {g.group_id} violated {conflict}"

    # Suspicious Lumio TVs must be flagged in review_queue.csv
    reviewed_ids = {r["id"] for r in review1}
    for tv_id in ("L-087", "L-115", "L-171", "L-248", "L-257", "L-359"):
        assert tv_id in reviewed_ids

    # Gold-set quality sanity check
    assert summary1.gold_metrics is not None
    assert summary1.gold_metrics.f1 >= 0.95
