"""Unit tests for hard rules, fuzzy model guardrails, matching, and chain-guard clustering."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest

from dlf.brands import is_compatible_model_merge, resolve_brands, resolve_models
from dlf.cluster import cluster_listings
from dlf.config import load_config
from dlf.extract import extract_listing
from dlf.match import check_hard_conflict, score_pair

CFG = load_config(Path(__file__).resolve().parents[1] / "config.yaml")


def _make_records(rows: list[dict[str, str]], cfg=CFG):
    ext = [extract_listing(r, cfg) for r in rows]
    br, _ = resolve_brands(ext, cfg)
    return resolve_models(br, cfg)


def test_model_fuzzy_guardrails() -> None:
    assert not is_compatible_model_merge("p7", "p8")
    assert not is_compatible_model_merge("p7", "p7 pro")
    assert not is_compatible_model_merge("note 11", "note 11 pro")
    assert not is_compatible_model_merge("z5", "z5s")
    assert not is_compatible_model_merge("z5", "z6")
    assert not is_compatible_model_merge("buds 3", "buds 3 lite")
    assert not is_compatible_model_merge("runner 4", "runner 5")
    assert not is_compatible_model_merge("powergo", "powergo slim")
    assert is_compatible_model_merge("quickboil", "quikboil")


@pytest.mark.parametrize(
    "row_a,row_b,expected_conflict",
    [
        (
            {"id": "1", "brand": "Nexa", "category": "Mobiles", "title": "Nexa P7 5G Smartphone (Black, 8GB/256GB)", "details": "", "price": "19000"},
            {"id": "2", "brand": "Nexa", "category": "Mobiles", "title": "Nexa P7 Pro 5G Smartphone (Black, 8GB/256GB)", "details": "", "price": "26000"},
            "different_model",
        ),
        (
            {"id": "1", "brand": "Trekline", "category": "Footwear", "title": "Trekline Runner 4 Running Shoes for Men (Grey, UK 8)", "details": "", "price": "2400"},
            {"id": "2", "brand": "Trekline", "category": "Footwear", "title": "Trekline Runner 5 Running Shoes for Men (Grey, UK 8)", "details": "", "price": "2500"},
            "different_model",
        ),
        (
            {"id": "1", "brand": "Nexa", "category": "Mobiles", "title": "Nexa P8 5G Smartphone (Black, 8GB/256GB)", "details": "", "price": "19000"},
            {"id": "2", "brand": "Nexa", "category": "Mobiles", "title": "(Renewed) Nexa P8 5G Smartphone (Black, 8GB/256GB)", "details": "", "price": "13000"},
            "different_condition",
        ),
        (
            {"id": "1", "brand": "Nexa", "category": "Mobiles", "title": "Nexa P7 5G Smartphone (Black, 8GB/256GB)", "details": "", "price": "19000"},
            {"id": "2", "brand": "Shieldz", "category": "Mobile Accessories", "title": "Silicone Case Compatible with Nexa P7", "details": "Transparent shockproof cover.", "price": "250"},
            "different_brand",
        ),
        (
            {"id": "1", "brand": "Nexa", "category": "Mobiles", "title": "Nexa P7 5G Smartphone (Black, 8GB/256GB)", "details": "", "price": "19000"},
            {"id": "2", "brand": "Nexa", "category": "Mobiles", "title": "Silicone Case Compatible with Nexa P7", "details": "Transparent cover", "price": "250"},
            "accessory_vs_product",
        ),
        (
            {"id": "1", "brand": "Volta", "category": "Electronics", "title": "Volta PowerGo Slim Power Bank (Black, 20000 mAh)", "details": "", "price": "1800"},
            {"id": "2", "brand": "Volta", "category": "Electronics", "title": "Pack of 2 - Volta PowerGo Slim Power Bank (Black, 20000 mAh)", "details": "", "price": "3500"},
            "different_pack_count",
        ),
    ],
)
def test_hard_rule_conflicts(row_a: dict[str, str], row_b: dict[str, str], expected_conflict: str) -> None:
    recs = _make_records([row_a, row_b])
    conflict = check_hard_conflict(recs[0], recs[1], merge_colours=False)
    assert conflict == expected_conflict


def test_positive_match_across_typos_word_order_and_synonyms() -> None:
    rows = [
        {"id": "1", "brand": "Nexa", "category": "Mobiles", "title": "5G Smartphone Nexa P8 - 8GB 256GB | Midnight Black | Original | Sealed Pack", "details": "", "price": "18529"},
        {"id": "2", "brand": "Nexa", "category": "Mobiles", "title": "Nexaa P8 5G Smartphoen (Latest 2026 Model)", "details": "Black; 8GB RAM, 256GB Storage", "price": "19100"},
    ]
    recs = _make_records(rows)
    ev = score_pair(recs[0], recs[1], CFG)
    assert ev.conflict is None
    assert ev.decision == "confident"
    assert ev.score >= 0.85


def test_merge_colours_flag() -> None:
    rows = [
        {"id": "1", "brand": "Auralis", "category": "Audio", "title": "Auralis Buds 4 Wireless Earbuds", "details": "Lavender", "price": "1900"},
        {"id": "2", "brand": "Auralis", "category": "Audio", "title": "Auralis Buds 4 Wireless Earbuds", "details": "White", "price": "1950"},
    ]
    recs_strict = _make_records(rows, CFG)
    assert score_pair(recs_strict[0], recs_strict[1], CFG).conflict == "different_colour"

    cfg_merge = load_config(Path(__file__).resolve().parents[1] / "config.yaml", merge_colours=True)
    recs_merge = _make_records(rows, cfg_merge)
    ev = score_pair(recs_merge[0], recs_merge[1], cfg_merge)
    assert ev.conflict is None
    assert ev.decision == "confident"


def test_chain_guard_splits_conflicting_component() -> None:
    # A (Black) ~ B (missing colour) ~ C (White), while A conflicts with C on colour
    rows = [
        {"id": "A", "brand": "Auralis", "category": "Audio", "title": "Auralis Buds 4 Wireless Earbuds (Black)", "details": "", "price": "1900"},
        {"id": "B", "brand": "Auralis", "category": "Audio", "title": "Auralis Buds 4 Wireless Earbuds", "details": "", "price": "1910"},
        {"id": "C", "brand": "Auralis", "category": "Audio", "title": "Auralis Buds 4 Wireless Earbuds (White)", "details": "", "price": "1920"},
    ]
    recs = _make_records(rows)
    # Force strong A-B and B-C edges to test the chain-guard splitting logic directly
    from dlf.match import PairEvaluation

    evals = [
        PairEvaluation("A", "B", 0.90, "confident", None, 0.9, 0.8, 1.0, False),
        PairEvaluation("B", "C", 0.90, "confident", None, 0.9, 0.8, 1.0, False),
        PairEvaluation("A", "C", 0.0, "no_match", "different_colour", 0.0, 0.0, 0.0, False),
    ]
    groups, assignments, _ = cluster_listings(recs, evals, CFG)
    group_map = {a.id: a.group_id for a in assignments}
    assert group_map["A"] != group_map["C"]
    assert len(groups) >= 2
