"""Blocking, hard-rule conflict checking, and soft similarity scoring."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from rapidfuzz import fuzz

from dlf.config import Config
from dlf.extract import ListingRecord


@dataclass(frozen=True)
class PairEvaluation:
    """Result of comparing two candidate listings."""

    id_a: str
    id_b: str
    score: float
    decision: str  # "confident", "uncertain", "no_match"
    conflict: str | None
    title_sim: float
    attr_agreement: float
    price_proximity: float
    strict_attr_complete: bool


def build_blocks(records: list[ListingRecord]) -> dict[tuple[str, str], list[ListingRecord]]:
    """Group listings deterministically by (brand, category_family)."""
    blocks: dict[tuple[str, str], list[ListingRecord]] = defaultdict(list)
    for rec in sorted(records, key=lambda r: r.id):
        blocks[(rec.brand, rec.category_family)].append(rec)
    return dict(sorted(blocks.items(), key=lambda kv: kv[0]))


def check_hard_conflict(
    a: ListingRecord, b: ListingRecord, *, merge_colours: bool = False
) -> str | None:
    """Return a conflict reason if a and b must NEVER merge, else None."""
    if a.brand and b.brand and a.brand != b.brand:
        return "different_brand"
    if a.is_accessory != b.is_accessory:
        return "accessory_vs_product"
    if a.is_accessory and b.is_accessory and a.accessory_target != b.accessory_target:
        return "different_accessory_target"
    if a.model and b.model and a.model != b.model:
        return "different_model"
    if a.pack_count != b.pack_count:
        return "different_pack_count"
    if a.condition != b.condition:
        return "different_condition"
    if a.ram_gb is not None and b.ram_gb is not None and a.ram_gb != b.ram_gb:
        return "different_ram"
    if a.storage_gb is not None and b.storage_gb is not None and a.storage_gb != b.storage_gb:
        return "different_storage"
    if a.capacity is not None and b.capacity is not None and a.capacity != b.capacity:
        return "different_capacity"
    if a.size is not None and b.size is not None and a.size != b.size:
        return "different_size"
    if not merge_colours and a.colour is not None and b.colour is not None and a.colour != b.colour:
        return "different_colour"
    return None


def _compute_attr_agreement(
    a: ListingRecord, b: ListingRecord, *, merge_colours: bool
) -> tuple[float, bool]:
    """Return (attribute_agreement_ratio, all_present_attributes_complete_and_matching)."""
    agreed = 0.0
    total = 0.0
    complete = True

    # Core always-present attributes
    for va, vb in (
        (a.model, b.model),
        (a.pack_count, b.pack_count),
        (a.condition, b.condition),
    ):
        total += 1.0
        if va and vb and va == vb:
            agreed += 1.0
        else:
            complete = False

    # Optional category-specific attributes
    optional_pairs: list[tuple[object, object]] = [
        (a.ram_gb, b.ram_gb),
        (a.storage_gb, b.storage_gb),
        (a.capacity, b.capacity),
        (a.size, b.size),
    ]
    if not merge_colours:
        optional_pairs.append((a.colour, b.colour))

    for va, vb in optional_pairs:
        if va is None and vb is None:
            continue
        total += 1.0
        if va is not None and vb is not None and va == vb:
            agreed += 1.0
        else:
            # Missing on one side: not a hard conflict, but lowers confidence
            complete = False

    ratio = agreed / total if total > 0 else 0.0
    return ratio, complete


def _compute_price_proximity(price_a: float, price_b: float) -> float:
    """Compute a soft 0-1 price proximity bonus; tolerant of 5-15% seller variance."""
    if price_a <= 0 or price_b <= 0:
        return 0.5
    ratio = min(price_a, price_b) / max(price_a, price_b)
    if ratio >= 0.85:
        return 1.0
    if ratio >= 0.70:
        return 0.7
    return max(0.0, ratio)


def score_pair(a: ListingRecord, b: ListingRecord, cfg: Config) -> PairEvaluation:
    """Evaluate a candidate pair using hard-rule gating followed by soft scoring."""
    conflict = check_hard_conflict(a, b, merge_colours=cfg.flags.merge_colours)
    if conflict is not None:
        return PairEvaluation(
            id_a=a.id,
            id_b=b.id,
            score=0.0,
            decision="no_match",
            conflict=conflict,
            title_sim=0.0,
            attr_agreement=0.0,
            price_proximity=0.0,
            strict_attr_complete=False,
        )

    text_a = " ".join(a.title_tokens) or a.clean_title
    text_b = " ".join(b.title_tokens) or b.clean_title
    ts_sort = fuzz.token_sort_ratio(text_a, text_b) / 100.0
    ts_set = fuzz.token_set_ratio(text_a, text_b) / 100.0
    title_sim = 0.5 * ts_sort + 0.5 * ts_set

    attr_agreement, complete = _compute_attr_agreement(
        a, b, merge_colours=cfg.flags.merge_colours
    )
    price_prox = _compute_price_proximity(a.price, b.price)

    w = cfg.weights
    score = (
        w.title_sim * title_sim
        + w.attr_agreement * attr_agreement
        + w.price_proximity * price_prox
    )
    score = round(max(0.0, min(1.0, score)), 6)

    if score >= cfg.thresholds.confident_match:
        decision = "confident"
    elif score >= cfg.thresholds.uncertain_low:
        decision = "uncertain"
    else:
        decision = "no_match"

    return PairEvaluation(
        id_a=a.id,
        id_b=b.id,
        score=score,
        decision=decision,
        conflict=None,
        title_sim=round(title_sim, 4),
        attr_agreement=round(attr_agreement, 4),
        price_proximity=round(price_prox, 4),
        strict_attr_complete=complete,
    )
