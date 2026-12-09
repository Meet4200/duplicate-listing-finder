"""CLI entry point for Duplicate Listing Finder."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import random

from dlf.brands import resolve_brands, resolve_models
from dlf.cluster import GroupResult, ListingAssignment, cluster_listings
from dlf.config import Config, load_config
from dlf.extract import ListingRecord, extract_listing
from dlf.match import PairEvaluation, build_blocks, score_pair
from dlf.report import (
    SummaryReport,
    build_review_queue,
    build_summary,
    evaluate_gold_labels,
    format_report,
    format_samples,
)


def _read_listings_csv(path: Path) -> list[dict[str, str]]:
    """Read listings CSV using pandas if available, else stdlib csv."""
    try:
        import pandas as pd  # type: ignore

        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        return df.to_dict(orient="records")
    except Exception:
        with path.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    """Write rows to CSV deterministically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_pipeline(
    input_path: Path,
    out_path: Path,
    review_path: Path,
    cfg: Config,
    gold_path: Path | None = None,
) -> tuple[
    list[ListingRecord],
    list[GroupResult],
    list[ListingAssignment],
    list[PairEvaluation],
    list[dict[str, str]],
    SummaryReport,
]:
    """Execute the full duplicate-listing matching pipeline end-to-end."""
    random.seed(cfg.flags.seed)
    raw_rows = _read_listings_csv(input_path)

    extracted = [extract_listing(row, cfg) for row in raw_rows]
    brand_resolved, _ = resolve_brands(extracted, cfg)
    records = resolve_models(brand_resolved, cfg)

    blocks = build_blocks(records)
    evaluations: list[PairEvaluation] = []
    for _, block_records in blocks.items():
        for i in range(len(block_records)):
            for j in range(i + 1, len(block_records)):
                evaluations.append(score_pair(block_records[i], block_records[j], cfg))

    groups, assignments, evaluations = cluster_listings(records, evaluations, cfg)

    group_rows = [{"id": a.id, "group_id": a.group_id} for a in assignments]
    _write_csv(out_path, ["id", "group_id"], group_rows)

    review_rows = build_review_queue(assignments, cfg)
    _write_csv(review_path, ["id", "group_id", "reason"], review_rows)

    gold_metrics = (
        evaluate_gold_labels(assignments, gold_path) if gold_path is not None else None
    )
    summary = build_summary(groups, assignments, review_rows, gold_metrics)
    return records, groups, assignments, evaluations, review_rows, summary


def build_parser() -> argparse.ArgumentParser:
    """Construct CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="dlf",
        description="Group duplicate marketplace product listings into canonical groups.",
    )
    parser.add_argument(
        "--input",
        default="listings.csv",
        help="Path to input listings CSV (default: listings.csv)",
    )
    parser.add_argument(
        "--out",
        default="groups.csv",
        help="Path to output groups CSV (default: groups.csv)",
    )
    parser.add_argument(
        "--review-out",
        default="review_queue.csv",
        help="Path to output review queue CSV (default: review_queue.csv)",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to YAML configuration file (default: config.yaml)",
    )
    parser.add_argument(
        "--gold",
        default="tests/gold_labels.csv",
        help="Optional path to hand-labelled gold CSV for validation",
    )
    parser.add_argument(
        "--merge-colours",
        action="store_true",
        help="Merge listings that differ only by colour",
    )
    parser.add_argument(
        "--show-samples",
        action="store_true",
        help="Print the 10 largest groups and 10 closest rejected near-miss pairs",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)

    cfg = load_config(
        args.config,
        merge_colours=True if args.merge_colours else None,
    )
    gold_path = Path(args.gold) if args.gold else None
    records, groups, assignments, evaluations, _, summary = run_pipeline(
        input_path=Path(args.input),
        out_path=Path(args.out),
        review_path=Path(args.review_out),
        cfg=cfg,
        gold_path=gold_path,
    )
    print(format_report(summary, args.review_out))
    if args.show_samples:
        print(format_samples(records, groups, evaluations, assignments, top_n=10))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
