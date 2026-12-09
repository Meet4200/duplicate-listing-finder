"""Brand and model vocabulary building and typo-tolerant resolution."""

from __future__ import annotations

from collections import Counter, defaultdict
import re

from rapidfuzz import fuzz

from dlf.config import Config
from dlf.extract import ListingRecord

VARIANT_MODIFIERS: frozenset[str] = frozenset(
    {"pro", "lite", "max", "slim", "plus", "ultra", "mini", "s", "se", "fe", "5g", "4g"}
)


def _alnum_chunks(text: str) -> list[str]:
    """Split text into alphabetic and numeric runs, e.g. 'z5s' -> ['z', '5', 's']."""
    return re.findall(r"[a-z]+|\d+", text.lower())


def extract_discriminating_signature(model: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return (numbers, variant_modifiers) that must match exactly across a model merge."""
    chunks = _alnum_chunks(model)
    numbers = tuple(c for c in chunks if c.isdigit())
    modifiers = tuple(sorted(c for c in chunks if c in VARIANT_MODIFIERS))
    return numbers, modifiers


def is_compatible_model_merge(m1: str, m2: str, fuzzy_threshold: int = 85) -> bool:
    """Return True iff m1 and m2 can safely normalize to the same product model."""
    a = " ".join(m1.lower().split())
    b = " ".join(m2.lower().split())
    if not a or not b:
        return False
    if a == b:
        return True
    sig1 = extract_discriminating_signature(a)
    sig2 = extract_discriminating_signature(b)
    if sig1 != sig2:
        return False
    if len(a.split()) != len(b.split()):
        return False
    return fuzz.ratio(a, b) >= fuzzy_threshold


def build_brand_vocab(
    records: list[ListingRecord], fuzzy_threshold: int = 85
) -> tuple[list[str], dict[str, str]]:
    """Build canonical brand list and alias mapping from the dataset's brand column."""
    counts = Counter(r.brand for r in records if r.brand)
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))

    canonical: list[str] = []
    alias_map: dict[str, str] = {}
    for brand_name, _ in ordered:
        matched: str | None = None
        for cand in canonical:
            if fuzz.ratio(brand_name, cand) >= max(fuzzy_threshold, 88):
                matched = cand
                break
        if matched is None:
            canonical.append(brand_name)
            alias_map[brand_name] = brand_name
        else:
            alias_map[brand_name] = matched

    return sorted(canonical), alias_map


def _match_brand_in_tokens(
    tokens: tuple[str, ...] | list[str],
    canonical_brands: list[str],
    threshold: int,
) -> tuple[str | None, str | None]:
    """Find (canonical_brand, matched_token) in a token list using exact then fuzzy matching."""
    for tok in tokens:
        if tok in canonical_brands:
            return tok, tok

    best_brand: str | None = None
    best_tok: str | None = None
    best_score = -1.0
    for tok in tokens:
        if len(tok) < 4 or not tok.isalpha():
            continue
        for brand in canonical_brands:
            score = fuzz.ratio(tok, brand)
            if score >= threshold and score > best_score:
                best_score = score
                best_brand = brand
                best_tok = tok
    return best_brand, best_tok


def resolve_brands(records: list[ListingRecord], cfg: Config) -> tuple[list[ListingRecord], list[str]]:
    """Resolve canonical brand per listing, strip fuzzy brand typos from model, and flag anomalies."""
    canonical_brands, brand_alias_map = build_brand_vocab(
        records, cfg.thresholds.brand_fuzzy_threshold
    )
    resolved: list[ListingRecord] = []

    for rec in records:
        flags = list(rec.quality_flags)
        known_brand = brand_alias_map.get(rec.brand, rec.brand)

        # Exclude compatible-with target tokens when checking brand mentions in title
        search_tokens = list(rec.clean_title.split())
        if rec.is_accessory and rec.accessory_target:
            target_set = set(rec.accessory_target.split())
            # Only exclude target tokens after "compatible with"
            title_before_compat = re.split(r"\bcompatible\s+with\b", rec.clean_title, maxsplit=1)[0]
            search_tokens = title_before_compat.split()
            _ = target_set

        title_brand, matched_tok = _match_brand_in_tokens(
            search_tokens, canonical_brands, cfg.thresholds.brand_fuzzy_threshold
        )

        final_brand = known_brand
        if not final_brand and title_brand:
            final_brand = title_brand
        elif final_brand and title_brand and title_brand != final_brand:
            flags.append("brand_mismatch")
        elif final_brand and title_brand is None:
            flags.append("missing_brand_in_title")

        # Remove matched brand token (including typo like "treklinea") from leftover/model
        new_leftover = rec.leftover_tokens
        new_model = rec.model
        if matched_tok and (not known_brand or title_brand == final_brand):
            new_leftover = tuple(t for t in rec.leftover_tokens if t != matched_tok)
            if not (rec.is_accessory and rec.accessory_target):
                new_model = " ".join(new_leftover).strip()

        new_title_tokens = tuple(
            t for t in rec.title_tokens if t != matched_tok and t != final_brand
        )

        resolved.append(
            rec.with_updates(
                brand=final_brand,
                leftover_tokens=new_leftover,
                model=new_model,
                title_tokens=new_title_tokens,
                quality_flags=tuple(sorted(set(flags))),
            )
        )

    return resolved, canonical_brands


def resolve_models(records: list[ListingRecord], cfg: Config) -> list[ListingRecord]:
    """Build per-(brand, category_family) model vocabularies and canonicalize model names."""
    counts_by_block: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    global_model_brands: dict[str, set[str]] = defaultdict(set)

    for rec in records:
        if rec.model:
            counts_by_block[(rec.brand, rec.category_family)][rec.model] += 1
            if rec.brand:
                global_model_brands[rec.model].add(rec.brand)

    vocab_by_block: dict[tuple[str, str], list[str]] = {}
    for key, counter in counts_by_block.items():
        # Deterministic frequency-first ordering
        ordered = [m for m, _ in sorted(counter.items(), key=lambda kv: (-kv[1], -len(kv[0]), kv[0]))]
        canonical_models: list[str] = []
        for cand in ordered:
            if not any(
                is_compatible_model_merge(cand, existing, cfg.thresholds.model_fuzzy_threshold)
                for existing in canonical_models
            ):
                canonical_models.append(cand)
        vocab_by_block[key] = canonical_models

    out: list[ListingRecord] = []
    for rec in records:
        brand = rec.brand
        if not brand and rec.model:
            # Infer brand from global model vocabulary when unique
            matching_brands: set[str] = set()
            for model_str, brands_set in global_model_brands.items():
                if is_compatible_model_merge(
                    rec.model, model_str, cfg.thresholds.model_fuzzy_threshold
                ):
                    matching_brands.update(brands_set)
            if len(matching_brands) == 1:
                brand = next(iter(matching_brands))

        block_vocab = vocab_by_block.get((brand, rec.category_family), [])
        resolved_model = rec.model
        if rec.model and block_vocab:
            for cand in block_vocab:
                if is_compatible_model_merge(
                    rec.model, cand, cfg.thresholds.model_fuzzy_threshold
                ):
                    resolved_model = cand
                    break

        out.append(rec.with_updates(brand=brand, model=resolved_model))

    return out
