"""Structured attribute extraction and title/details merging."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import re
from typing import Iterable

from rapidfuzz import fuzz

from dlf.config import Config
from dlf.normalize import clean_punctuation, normalize_raw, strip_noise_phrases

_BASE_COLOURS: tuple[str, ...] = (
    "black",
    "white",
    "silver",
    "grey",
    "gray",
    "blue",
    "navy",
    "green",
    "red",
    "pink",
    "lavender",
    "teal",
    "olive",
    "maroon",
    "indigo",
    "gold",
    "orange",
    "yellow",
    "purple",
    "brown",
)

# Generic marketplace product nouns (fuzzy-matched so typos like "smartphoen", "botle", "earbudss" strip out)
GENERIC_PRODUCT_NOUNS: tuple[str, ...] = (
    "5g",
    "4g",
    "smartphone",
    "phone",
    "mobile",
    "wireless",
    "bluetooth",
    "earbuds",
    "headphones",
    "earphones",
    "mouse",
    "insulated",
    "water",
    "bottle",
    "fitness",
    "band",
    "smartwatch",
    "watch",
    "wifi",
    "led",
    "bulb",
    "tv",
    "electric",
    "kettle",
    "steel",
    "mixer",
    "grinder",
    "jars",
    "jar",
    "induction",
    "cooktop",
    "bedsheet",
    "pillow",
    "covers",
    "laptop",
    "backpack",
    "bag",
    "running",
    "shoes",
    "shoe",
    "men",
    "women",
    "power",
    "bank",
    "air",
    "fryer",
    "transparent",
    "shockproof",
    "silicone",
    "case",
    "cover",
    "compatible",
    "for",
    "with",
    "and",
    "of",
    "in",
)

# Model-forming words that should NOT be stripped as generic nouns when followed by a number
_PROTECTED_MODEL_WORDS = {"band"}

_FEATURE_COUNT_RE = re.compile(r"\b(?:\d+\s+(?:jars?|pillow\s+covers?))\b")

_RAM_STORAGE_PAIR_RE = re.compile(
    r"\b(\d{1,2})\s*gb\s*(?:ram)?\s*[,/+&\s]+\s*(\d{2,4})\s*gb(?:\s*storage)?\b"
)
_RAM_ONLY_RE = re.compile(r"\b(\d{1,2})\s*gb\s*ram\b")
_STORAGE_ONLY_RE = re.compile(r"\b(\d{2,4})\s*gb\s*storage\b")

_MAH_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*mah\b")
_ML_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*ml\b")
_LITER_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:l|litre|litres|liter|liters)\b")
_WATT_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:w|watt|watts)\b")
_MM_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*mm\b")
_INCH_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:inch|inches)\b")

_UK_SIZE_RE = re.compile(r"\b(?:size\s+)?uk\s*(\d+(?:\.\d+)?)\b")
_BED_SIZE_RE = re.compile(r"\b(double|king|queen)\b")
_PACK_RE = re.compile(r"\b(?:pack\s+of|combo\s+set\s+of|set\s+of)\s*(\d+)\b")
_COMPATIBLE_RE = re.compile(r"\bcompatible\s+with\s+([a-z0-9\s]+)")


@dataclass(frozen=True)
class ParsedField:
    """Attributes parsed from a single text field (title or details)."""

    ram_gb: int | None = None
    storage_gb: int | None = None
    capacity: str | None = None
    colour: str | None = None
    size: str | None = None
    pack_count: int | None = None
    condition: str | None = None
    is_accessory: bool = False
    accessory_target: str | None = None
    spans_to_remove: tuple[str, ...] = ()


@dataclass(frozen=True)
class ListingRecord:
    """Normalized and attribute-enriched representation of a marketplace listing."""

    id: str
    seller: str
    raw_brand: str
    raw_category: str
    raw_title: str
    raw_details: str
    price: float
    clean_title: str
    clean_details: str
    brand: str
    category_family: str
    product_line: str
    model: str
    ram_gb: int | None
    storage_gb: int | None
    capacity: str | None
    colour: str | None
    size: str | None
    pack_count: int
    condition: str
    is_accessory: bool
    accessory_target: str | None
    leftover_tokens: tuple[str, ...]
    title_tokens: tuple[str, ...]
    conflicts: tuple[str, ...] = field(default_factory=tuple)
    quality_flags: tuple[str, ...] = field(default_factory=tuple)

    def with_updates(self, **kwargs: object) -> "ListingRecord":
        """Return a copy with updated fields."""
        return replace(self, **kwargs)


def _format_num(value: float) -> str:
    return str(int(value)) if value.is_integer() else f"{value:g}"


def _build_colour_vocab(colour_map: dict[str, str]) -> list[str]:
    vocab = set(_BASE_COLOURS)
    vocab.update(colour_map.keys())
    vocab.update(colour_map.values())
    return sorted(vocab, key=len, reverse=True)


def normalize_colour(raw_colour: str, colour_map: dict[str, str]) -> str:
    """Normalize a colour string using the configured canonical synonym map."""
    c = raw_colour.strip().lower()
    if c == "gray":
        c = "grey"
    return colour_map.get(c, c)


def parse_field_attributes(text: str, cfg: Config) -> ParsedField:
    """Extract structured attributes from a single normalized text string."""
    if not text:
        return ParsedField()

    spans: list[str] = []
    ram_gb: int | None = None
    storage_gb: int | None = None

    m = _RAM_STORAGE_PAIR_RE.search(text)
    if m:
        r_val, s_val = int(m.group(1)), int(m.group(2))
        if r_val <= 64 and s_val >= 16:
            ram_gb, storage_gb = r_val, s_val
            spans.append(m.group(0))
    if ram_gb is None:
        m_r = _RAM_ONLY_RE.search(text)
        if m_r:
            ram_gb = int(m_r.group(1))
            spans.append(m_r.group(0))
    if storage_gb is None:
        m_s = _STORAGE_ONLY_RE.search(text)
        if m_s:
            storage_gb = int(m_s.group(1))
            spans.append(m_s.group(0))

    capacity: str | None = None
    for regex, unit, scale in (
        (_MAH_RE, "mah", 1.0),
        (_ML_RE, "ml", 1.0),
        (_LITER_RE, "ml", 1000.0),
        (_WATT_RE, "w", 1.0),
        (_MM_RE, "mm", 1.0),
        (_INCH_RE, "inch", 1.0),
    ):
        mc = regex.search(text)
        if mc:
            val = float(mc.group(1)) * scale
            capacity = f"{_format_num(val)}{unit}"
            spans.append(mc.group(0))
            break

    size: str | None = None
    mu = _UK_SIZE_RE.search(text)
    if mu:
        size = f"uk {_format_num(float(mu.group(1)))}"
        spans.append(mu.group(0))
    else:
        mb = _BED_SIZE_RE.search(text)
        if mb:
            size = mb.group(1)
            spans.append(mb.group(0))

    pack_count: int | None = None
    mp = _PACK_RE.search(text)
    if mp:
        pack_count = int(mp.group(1))
        spans.append(mp.group(0))

    condition: str | None = None
    for marker in sorted(cfg.renewed_markers, key=len, reverse=True):
        m_cond = re.search(rf"(?<!\w){re.escape(marker)}(?!\w)", text)
        if m_cond:
            condition = "renewed"
            spans.append(m_cond.group(0))
            break

    is_accessory = False
    accessory_target: str | None = None
    m_comp = _COMPATIBLE_RE.search(text)
    if m_comp:
        is_accessory = True
        accessory_target = m_comp.group(1).strip()
        spans.append(m_comp.group(0))
    else:
        for marker in sorted(cfg.accessory_markers, key=len, reverse=True):
            if re.search(rf"(?<!\w){re.escape(marker)}(?!\w)", text):
                is_accessory = True
                break

    colour: str | None = None
    for candidate in _build_colour_vocab(cfg.colour_map):
        mc_col = re.search(rf"(?<!\w){re.escape(candidate)}(?!\w)", text)
        if mc_col:
            colour = normalize_colour(candidate, cfg.colour_map)
            spans.append(mc_col.group(0))
            break

    return ParsedField(
        ram_gb=ram_gb,
        storage_gb=storage_gb,
        capacity=capacity,
        colour=colour,
        size=size,
        pack_count=pack_count,
        condition=condition,
        is_accessory=is_accessory,
        accessory_target=accessory_target,
        spans_to_remove=tuple(spans),
    )


def _is_generic_noun(
    token: str,
    next_token: str | None,
    brand_tokens: set[str],
    brand_fuzzy_threshold: int = 85,
) -> bool:
    """Check if a token is a brand token or generic product-type noun rather than a model identifier."""
    if token in brand_tokens:
        return True
    if len(token) >= 4 and token.isalpha():
        for btok in brand_tokens:
            if len(btok) >= 4 and btok.isalpha() and fuzz.ratio(token, btok) >= brand_fuzzy_threshold:
                return True
    if token in _PROTECTED_MODEL_WORDS and next_token and any(ch.isdigit() for ch in next_token):
        return False
    if token in GENERIC_PRODUCT_NOUNS:
        return True
    if len(token) >= 5 and token.isalpha():
        for noun in GENERIC_PRODUCT_NOUNS:
            if len(noun) >= 5 and noun.isalpha() and fuzz.ratio(token, noun) >= 84:
                return True
    return False


def _remove_spans(text: str, spans: Iterable[str]) -> str:
    out = text
    for span in sorted(set(spans), key=len, reverse=True):
        out = re.sub(rf"(?<!\w){re.escape(span)}(?!\w)", " ", out)
    return re.sub(r"\s+", " ", out).strip()


def _merge_attr(
    name: str,
    title_val: object,
    details_val: object,
    conflicts: list[str],
) -> object:
    if title_val is not None and details_val is not None and title_val != details_val:
        conflicts.append(f"title_details_conflict:{name}")
        return title_val
    return title_val if title_val is not None else details_val


def normalize_category_family(raw_category: str, is_accessory: bool) -> str:
    """Normalize category for blocking; keep accessories isolated."""
    if is_accessory:
        return "accessories"
    cat = normalize_raw(raw_category)
    return cat or "unknown"


def extract_listing(row: dict[str, str], cfg: Config) -> ListingRecord:
    """Parse a raw CSV row into a structured ListingRecord."""
    listing_id = str(row["id"]).strip()
    seller = str(row.get("seller", "")).strip()
    raw_brand = str(row.get("brand", "")).strip()
    raw_category = str(row.get("category", "")).strip()
    raw_title = str(row.get("title", "")).strip()
    raw_details = str(row.get("details", "")).strip()
    price = float(row.get("price", 0) or 0.0)

    title_no_noise = strip_noise_phrases(normalize_raw(raw_title), cfg.noise_phrases)
    details_no_noise = strip_noise_phrases(normalize_raw(raw_details), cfg.noise_phrases)

    clean_title = clean_punctuation(title_no_noise)
    clean_details = clean_punctuation(details_no_noise)

    t_attr = parse_field_attributes(clean_title, cfg)
    d_attr = parse_field_attributes(clean_details, cfg)

    conflicts: list[str] = []
    quality_flags: list[str] = []

    ram_gb = _merge_attr("ram_gb", t_attr.ram_gb, d_attr.ram_gb, conflicts)
    storage_gb = _merge_attr("storage_gb", t_attr.storage_gb, d_attr.storage_gb, conflicts)
    capacity = _merge_attr("capacity", t_attr.capacity, d_attr.capacity, conflicts)
    colour = _merge_attr("colour", t_attr.colour, d_attr.colour, conflicts)
    size = _merge_attr("size", t_attr.size, d_attr.size, conflicts)
    pack_raw = _merge_attr("pack_count", t_attr.pack_count, d_attr.pack_count, conflicts)
    pack_count = int(pack_raw) if pack_raw is not None else 1
    cond_raw = _merge_attr("condition", t_attr.condition, d_attr.condition, conflicts)
    condition = str(cond_raw) if cond_raw is not None else "new"

    is_accessory = (
        t_attr.is_accessory
        or d_attr.is_accessory
        or "accessor" in raw_category.lower()
    )
    accessory_target = t_attr.accessory_target or d_attr.accessory_target

    quality_flags.extend(conflicts)

    # Check suspicious price / category mismatches
    for kw, min_price in cfg.category_min_prices.items():
        if re.search(rf"(?<!\w){re.escape(kw)}(?!\w)", clean_title):
            if price > 0 and price < min_price:
                quality_flags.append("suspicious_low_price")
            if kw == "led tv" and raw_category.strip().lower() == "electronics":
                quality_flags.append("category_mismatch")

    # Tokenize clean title after removing extracted attribute spans and feature counts (e.g. "3 jars", "2 pillow covers")
    stripped_title = _remove_spans(clean_title, t_attr.spans_to_remove)
    stripped_title = _FEATURE_COUNT_RE.sub(" ", stripped_title)
    tokens = [tok for tok in stripped_title.split() if tok]
    brand_tokens = set(clean_punctuation(normalize_raw(raw_brand)).split())

    product_line_tokens: list[str] = []
    leftover: list[str] = []
    for idx, tok in enumerate(tokens):
        nxt = tokens[idx + 1] if idx + 1 < len(tokens) else None
        if _is_generic_noun(tok, nxt, brand_tokens, cfg.thresholds.brand_fuzzy_threshold):
            if tok not in brand_tokens and not any(
                len(bt) >= 4 and bt.isalpha() and fuzz.ratio(tok, bt) >= cfg.thresholds.brand_fuzzy_threshold
                for bt in brand_tokens
            ):
                product_line_tokens.append(tok)
        else:
            leftover.append(tok)

    # Fallback: if all non-brand tokens were generic material/type nouns (e.g. "Hydra Steel"), keep material/series noun
    if not leftover and "steel" in product_line_tokens:
        leftover = ["steel"]
        product_line_tokens = [t for t in product_line_tokens if t != "steel"]

    # For accessories, include the compatible target as the discriminating model key
    if is_accessory and accessory_target:
        model_candidate = f"case for {accessory_target}".strip()
    else:
        model_candidate = " ".join(leftover).strip()

    # Keep full semantic tokens (title + details without noise) for soft title similarity
    full_clean_tokens = tuple(
        tok
        for tok in f"{clean_title} {clean_details}".split()
        if tok and tok not in brand_tokens
    )

    return ListingRecord(
        id=listing_id,
        seller=seller,
        raw_brand=raw_brand,
        raw_category=raw_category,
        raw_title=raw_title,
        raw_details=raw_details,
        price=price,
        clean_title=clean_title,
        clean_details=clean_details,
        brand=clean_punctuation(normalize_raw(raw_brand)),
        category_family=normalize_category_family(raw_category, is_accessory),
        product_line=" ".join(product_line_tokens),
        model=model_candidate,
        ram_gb=ram_gb,  # type: ignore[arg-type]
        storage_gb=storage_gb,  # type: ignore[arg-type]
        capacity=capacity,  # type: ignore[arg-type]
        colour=colour,  # type: ignore[arg-type]
        size=size,  # type: ignore[arg-type]
        pack_count=pack_count,
        condition=condition,
        is_accessory=is_accessory,
        accessory_target=accessory_target,
        leftover_tokens=tuple(leftover),
        title_tokens=full_clean_tokens,
        conflicts=tuple(conflicts),
        quality_flags=tuple(sorted(set(quality_flags))),
    )
