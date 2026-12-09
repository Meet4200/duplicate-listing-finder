"""Reporting, confidence aggregation, gold-set evaluation, and review queue generation."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from rapidfuzz import fuzz

from dlf.cluster import GroupResult, ListingAssignment
from dlf.config import Config
from dlf.extract import ListingRecord
from dlf.match import PairEvaluation


@dataclass(frozen=True)
class GoldMetrics:
    """Pairwise evaluation metrics on a hand-labelled subset."""

    labelled_count: int
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True)
class SummaryReport:
    """Aggregate clustering and quality summary."""

    listings_read: int
    distinct_products: int
    multi_listing_groups: int
    singleton_listings: int
    overall_confidence: float
    low_confidence_count: int
    gold_metrics: GoldMetrics | None


def build_review_queue(
    assignments: list[ListingAssignment], cfg: Config
) -> list[dict[str, str]]:
    """Collect low-confidence listings (< threshold) for human review."""
    rows: list[dict[str, str]] = []
    for item in assignments:
        if item.confidence < cfg.thresholds.low_confidence_review:
            reason = "; ".join(item.review_reasons) if item.review_reasons else "low_confidence"
            rows.append(
                {
                    "id": item.id,
                    "group_id": item.group_id,
                    "reason": reason,
                }
            )
    return rows


def evaluate_gold_labels(
    assignments: list[ListingAssignment], gold_path: Path
) -> GoldMetrics | None:
    """Compute pairwise precision, recall, and F1 against a gold-label CSV."""
    if not gold_path.exists():
        return None
    gold_map: dict[str, str] = {}
    with gold_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            lid = str(row["id"]).strip()
            gprod = str(row["gold_product"]).strip()
            if lid and gprod:
                gold_map[lid] = gprod

    pred_map = {a.id: a.group_id for a in assignments}
    ids = sorted(lid for lid in gold_map if lid in pred_map)
    if len(ids) < 2:
        return None

    tp = fp = fn = 0
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            u, v = ids[i], ids[j]
            gold_same = gold_map[u] == gold_map[v]
            pred_same = pred_map[u] == pred_map[v]
            if gold_same and pred_same:
                tp += 1
            elif pred_same and not gold_same:
                fp += 1
            elif gold_same and not pred_same:
                fn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return GoldMetrics(
        labelled_count=len(ids),
        tp=tp,
        fp=fp,
        fn=fn,
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
    )


def build_summary(
    groups: list[GroupResult],
    assignments: list[ListingAssignment],
    review_rows: list[dict[str, str]],
    gold_metrics: GoldMetrics | None,
) -> SummaryReport:
    """Build final summary metrics."""
    multi = sum(1 for g in groups if len(g.member_ids) > 1)
    singletons = sum(1 for g in groups if len(g.member_ids) == 1)
    overall_conf = mean(a.confidence for a in assignments) if assignments else 0.0
    return SummaryReport(
        listings_read=len(assignments),
        distinct_products=len(groups),
        multi_listing_groups=multi,
        singleton_listings=singletons,
        overall_confidence=round(overall_conf, 4),
        low_confidence_count=len(review_rows),
        gold_metrics=gold_metrics,
    )


def format_report(summary: SummaryReport, review_out: str) -> str:
    """Format the console summary report."""
    lines = [
        f"Listings read:                 {summary.listings_read}",
        f"Distinct products found:       {summary.distinct_products}",
        f"Groups with >1 listing:        {summary.multi_listing_groups}",
        f"Singleton listings:            {summary.singleton_listings}",
        f"Overall confidence:            {summary.overall_confidence:.2f}",
        f"Low-confidence listings:       {summary.low_confidence_count} (see {review_out})",
    ]
    if summary.gold_metrics is not None:
        gm = summary.gold_metrics
        lines.extend(
            [
                "",
                f"Gold-set validation ({gm.labelled_count} labelled listings):",
                f"  Pairwise Precision:          {gm.precision:.4f} (TP={gm.tp}, FP={gm.fp})",
                f"  Pairwise Recall:             {gm.recall:.4f} (FN={gm.fn})",
                f"  Pairwise F1:                 {gm.f1:.4f}",
            ]
        )
    return "\n".join(lines)


def format_samples(
    records: list[ListingRecord],
    groups: list[GroupResult],
    evaluations: list[PairEvaluation],
    assignments: list[ListingAssignment],
    top_n: int = 10,
) -> str:
    """Format the N largest groups and N closest rejected near-miss pairs."""
    rec_map = {r.id: r for r in records}
    group_map = {a.id: a.group_id for a in assignments}

    lines = [f"\n--- Top {top_n} Largest Groups ---"]
    largest = sorted(groups, key=lambda g: (-len(g.member_ids), g.group_id))[:top_n]
    for g in largest:
        sample_rec = rec_map[g.member_ids[0]]
        lines.append(
            f"{g.group_id} (size={len(g.member_ids)}, conf={g.group_confidence:.2f}, "
            f"brand={sample_rec.brand}, model={sample_rec.model}):"
        )
        for mid in g.member_ids[:4]:
            r = rec_map[mid]
            lines.append(f"  {r.id} [{r.price:.0f}] {r.raw_title} || {r.raw_details}")
        if len(g.member_ids) > 4:
            lines.append(f"  ... (+{len(g.member_ids) - 4} more)")

    # Near-misses: rejected pairs (different final group) with highest raw title token similarity
    rejected: list[tuple[float, PairEvaluation]] = []
    for ev in evaluations:
        if group_map.get(ev.id_a) != group_map.get(ev.id_b):
            ra, rb = rec_map[ev.id_a], rec_map[ev.id_b]
            sim = fuzz.token_set_ratio(ra.clean_title, rb.clean_title)
            rejected.append((sim, ev))

    rejected.sort(key=lambda x: (-x[0], x[1].id_a, x[1].id_b))
    lines.append(f"\n--- Top {top_n} Closest Rejected Near-Miss Pairs ---")
    seen_pairs: set[tuple[str, str]] = set()
    shown = 0
    for sim, ev in rejected:
        ra, rb = rec_map[ev.id_a], rec_map[ev.id_b]
        # Deduplicate by (model_a, model_b, conflict) for diverse examples
        sig = (
            min(ra.model, rb.model),
            max(ra.model, rb.model),
            ev.conflict or "low_score",
        )
        if sig in seen_pairs and len(rejected) > top_n:
            continue
        seen_pairs.add(sig)
        reason = ev.conflict or f"score={ev.score:.2f}"
        lines.append(f"[{reason} | title_sim={sim:.0f}%]")
        lines.append(f"  A: {ra.id} ({ra.brand}) | {ra.raw_title} || {ra.raw_details}")
        lines.append(f"  B: {rb.id} ({rb.brand}) | {rb.raw_title} || {rb.raw_details}")
        shown += 1
        if shown >= top_n:
            break

    return "\n".join(lines)
