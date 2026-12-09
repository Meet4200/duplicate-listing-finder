"""Unit tests for text normalization, attribute extraction, and brand resolution."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest

from dlf.brands import resolve_brands
from dlf.config import load_config
from dlf.extract import extract_listing
from dlf.normalize import normalize_text

CFG = load_config(Path(__file__).resolve().parents[1] / "config.yaml")


@pytest.mark.parametrize(
    "title,expected_ram,expected_storage",
    [
        ("Nexa P8 5G Smartphone (Black, 8gb + 256gb)", 8, 256),
        ("5G Smartphone Nexa P8 - 8GB 256GB | Midnight Black", 8, 256),
        ("Zentro Z6 - 6GB/128GB | Sky Blue", 6, 128),
        ("Nexa Note 11 Pro Silver 8GB RAM, 256GB Storage 5G Smartphone", 8, 256),
        ("Zentro Z5s - Graphite | 4gb + 64gb", 4, 64),
    ],
)
def test_ram_storage_formats(title: str, expected_ram: int, expected_storage: int) -> None:
    rec = extract_listing(
        {"id": "T-1", "brand": "Nexa", "category": "Mobiles", "title": title, "details": "", "price": "20000"},
        CFG,
    )
    assert rec.ram_gb == expected_ram
    assert rec.storage_gb == expected_storage


@pytest.mark.parametrize(
    "title,details,expected_cap",
    [
        ("Volta PowerGo Slim 20000mAh Black Power Bank", "", "20000mah"),
        ("Volta PowerGo Slim Power Bank", "20000 mAh; Black", "20000mah"),
        ("Hydra Steel 750ml Insulated Water Bottle", "", "750ml"),
        ("Hydra Steel 1L Insulated Water Bottle", "", "1000ml"),
        ("Pristine QuickBoil Electric Kettle (1.8L)", "", "1800ml"),
        ("Lumio SmartBulb WiFi LED Bulb (12 Watt)", "", "12w"),
        ("Lumio SmartBulb WiFi LED Bulb (9W)", "", "9w"),
        ("Kairo Fit 3 Smartwatch (45mm, Black)", "", "45mm"),
    ],
)
def test_capacity_parsing(title: str, details: str, expected_cap: str) -> None:
    rec = extract_listing(
        {"id": "T-2", "brand": "Test", "category": "Electronics", "title": title, "details": details, "price": "1500"},
        CFG,
    )
    assert rec.capacity == expected_cap


def test_pack_count_and_feature_counts() -> None:
    pack2 = extract_listing(
        {"id": "T-3", "brand": "Hydra", "category": "Home", "title": "Pack of 2 - Steel 750ml Insulated Water Botle", "details": "Silver", "price": "1600"},
        CFG,
    )
    combo2 = extract_listing(
        {"id": "T-4", "brand": "Volta", "category": "Electronics", "title": "PowerGo Slim Power Bank Combo Set of 2", "details": "Black; 20000mAh", "price": "3500"},
        CFG,
    )
    bedsheet = extract_listing(
        {"id": "T-5", "brand": "Snuggle", "category": "Home", "title": "Snuggle Cotton Classic Bedsheet with 2 Pillow Covers", "details": "Double; Indigo", "price": "900"},
        CFG,
    )
    mixer = extract_listing(
        {"id": "T-6", "brand": "Pristine", "category": "Kitchen", "title": "Pristine Mixie Lite 750W Mixer Grinder 3 Jars", "details": "", "price": "3600"},
        CFG,
    )
    assert pack2.pack_count == 2
    assert combo2.pack_count == 2
    assert bedsheet.pack_count == 1
    assert bedsheet.size == "double"
    assert mixer.pack_count == 1
    assert mixer.model == "mixie lite"


def test_uk_shoe_size_parsing() -> None:
    r1 = extract_listing(
        {"id": "T-7", "brand": "Trekline", "category": "Footwear", "title": "Runner 4 Running Shoe for Men", "details": "Size UK 8; Grey", "price": "2400"},
        CFG,
    )
    r2 = extract_listing(
        {"id": "T-8", "brand": "Trekline", "category": "Footwear", "title": "TREKLINE Runner 4 Running Shoes for Men (UK 10, Grey)", "details": "", "price": "2500"},
        CFG,
    )
    assert r1.size == "uk 8"
    assert r2.size == "uk 10"


def test_noise_stripping() -> None:
    raw = "Smartphone ZENTRO Z6 - 6GB/128GB | Sky Blue ✅ Fast Delivery (Latest 2026 Model) [Bill + Warranty] - asli product, sealed | 100% Genuine with 1 Year Warranty"
    cleaned = normalize_text(raw, CFG.noise_phrases)
    for noise_tok in ("genuine", "delivery", "latest", "2026", "warranty", "asli", "sealed"):
        assert noise_tok not in cleaned.split()
    assert "zentro" in cleaned
    assert "z6" in cleaned


def test_typo_tolerant_brand_resolution() -> None:
    rows = [
        {"id": "B-1", "brand": "Trekline", "category": "Footwear", "title": "Trekline Runner 4 Grey UK 8", "details": "", "price": "2400"},
        {"id": "B-2", "brand": "", "category": "Footwear", "title": "Treklinea Runner 4 Grey UK 8", "details": "", "price": "2450"},
        {"id": "B-3", "brand": "Nexa", "category": "Mobiles", "title": "Nexa P7 5G Smartphone 6GB/128GB Black", "details": "", "price": "19000"},
        {"id": "B-4", "brand": "", "category": "Mobiles", "title": "Nexaa P7 5G Smartphone 6GB/128GB Black", "details": "", "price": "19200"},
    ]
    extracted = [extract_listing(r, CFG) for r in rows]
    resolved, _ = resolve_brands(extracted, CFG)
    assert resolved[1].brand == "trekline"
    assert resolved[3].brand == "nexa"


def test_title_details_conflict_flagged() -> None:
    rec = extract_listing(
        {"id": "T-9", "brand": "Nexa", "category": "Mobiles", "title": "Nexa P8 5G Smartphone (Black, 8GB/256GB)", "details": "6GB/128GB; Black", "price": "19000"},
        CFG,
    )
    assert "title_details_conflict:ram_gb" in rec.conflicts
    assert "title_details_conflict:storage_gb" in rec.conflicts
