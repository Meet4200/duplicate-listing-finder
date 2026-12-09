"""Configuration loader for Duplicate Listing Finder (stdlib YAML-subset parser)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any


def _strip_comment(line: str) -> str:
    """Strip unquoted YAML comments from a line."""
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx]
    return line


def _parse_scalar(raw: str) -> Any:
    """Parse a scalar YAML value into bool, int, float, or str."""
    text = raw.strip()
    if not text:
        return ""
    if (text.startswith('"') and text.endswith('"')) or (
        text.startswith("'") and text.endswith("'")
    ):
        return text[1:-1]
    lowered = text.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in {"null", "none", "~"}:
        return None
    if re.fullmatch(r"-?\d+", text):
        return int(text)
    if re.fullmatch(r"-?\d+\.\d+", text):
        return float(text)
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part) for part in inner.split(",")]
    return text


def parse_yaml_subset(content: str) -> dict[str, Any]:
    """Parse a clean subset of YAML (nested maps, block lists, scalars, comments)."""
    tokens: list[tuple[int, str]] = []
    for raw_line in content.splitlines():
        cleaned = _strip_comment(raw_line).rstrip()
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        tokens.append((indent, cleaned.strip()))

    def parse_block(idx: int, min_indent: int) -> tuple[Any, int]:
        if idx >= len(tokens):
            return {}, idx
        indent, text = tokens[idx]
        if text.startswith("- "):
            items: list[Any] = []
            while idx < len(tokens):
                cur_indent, cur_text = tokens[idx]
                if cur_indent < min_indent or not cur_text.startswith("- "):
                    break
                if cur_indent != indent:
                    break
                items.append(_parse_scalar(cur_text[2:]))
                idx += 1
            return items, idx

        mapping: dict[str, Any] = {}
        while idx < len(tokens):
            cur_indent, cur_text = tokens[idx]
            if cur_indent < min_indent or cur_indent != indent:
                break
            if cur_text.startswith("- "):
                break
            if ":" not in cur_text:
                raise ValueError(f"Invalid config line: {cur_text}")
            key, rest = cur_text.split(":", 1)
            key = key.strip().strip('"').strip("'")
            rest = rest.strip()
            if rest:
                mapping[key] = _parse_scalar(rest)
                idx += 1
            else:
                idx += 1
                if idx < len(tokens) and tokens[idx][0] > cur_indent:
                    child, idx = parse_block(idx, tokens[idx][0])
                    mapping[key] = child
                else:
                    mapping[key] = {}
        return mapping, idx

    if not tokens:
        return {}
    parsed, _ = parse_block(0, tokens[0][0])
    if not isinstance(parsed, dict):
        raise ValueError("Top-level config must be a mapping")
    return parsed


@dataclass(frozen=True)
class ThresholdConfig:
    """Matching and confidence thresholds."""

    confident_match: float = 0.85
    uncertain_low: float = 0.65
    low_confidence_review: float = 0.70
    brand_fuzzy_threshold: int = 85
    model_fuzzy_threshold: int = 85
    price_outlier_ratio: float = 2.5


@dataclass(frozen=True)
class WeightConfig:
    """Soft scoring weights."""

    title_sim: float = 0.55
    attr_agreement: float = 0.35
    price_proximity: float = 0.10


@dataclass(frozen=True)
class FlagConfig:
    """Runtime feature flags."""

    merge_colours: bool = False
    seed: int = 42


@dataclass(frozen=True)
class Config:
    """Full application configuration."""

    thresholds: ThresholdConfig = field(default_factory=ThresholdConfig)
    weights: WeightConfig = field(default_factory=WeightConfig)
    flags: FlagConfig = field(default_factory=FlagConfig)
    noise_phrases: tuple[str, ...] = ()
    colour_map: dict[str, str] = field(default_factory=dict)
    accessory_markers: tuple[str, ...] = ()
    renewed_markers: tuple[str, ...] = ()
    category_min_prices: dict[str, float] = field(default_factory=dict)


def load_config(path: str | Path | None = None, *, merge_colours: bool | None = None) -> Config:
    """Load Config from a YAML file, optionally overriding merge_colours."""
    cfg_path = Path(path) if path is not None else Path("config.yaml")
    raw: dict[str, Any] = {}
    if cfg_path.exists():
        raw = parse_yaml_subset(cfg_path.read_text(encoding="utf-8"))

    t_raw = raw.get("thresholds", {})
    w_raw = raw.get("weights", {})
    f_raw = raw.get("flags", {})

    thresholds = ThresholdConfig(
        confident_match=float(t_raw.get("confident_match", 0.85)),
        uncertain_low=float(t_raw.get("uncertain_low", 0.65)),
        low_confidence_review=float(t_raw.get("low_confidence_review", 0.70)),
        brand_fuzzy_threshold=int(t_raw.get("brand_fuzzy_threshold", 85)),
        model_fuzzy_threshold=int(t_raw.get("model_fuzzy_threshold", 85)),
        price_outlier_ratio=float(t_raw.get("price_outlier_ratio", 2.5)),
    )
    weights = WeightConfig(
        title_sim=float(w_raw.get("title_sim", 0.55)),
        attr_agreement=float(w_raw.get("attr_agreement", 0.35)),
        price_proximity=float(w_raw.get("price_proximity", 0.10)),
    )
    flags = FlagConfig(
        merge_colours=(
            merge_colours if merge_colours is not None else bool(f_raw.get("merge_colours", False))
        ),
        seed=int(f_raw.get("seed", 42)),
    )
    noise_phrases = tuple(str(x).lower() for x in raw.get("noise_phrases", []))
    colour_map = {str(k).lower(): str(v).lower() for k, v in raw.get("colour_map", {}).items()}
    accessory_markers = tuple(str(x).lower() for x in raw.get("accessory_markers", []))
    renewed_markers = tuple(str(x).lower() for x in raw.get("renewed_markers", []))
    category_min_prices = {
        str(k).lower(): float(v) for k, v in raw.get("category_min_prices", {}).items()
    }

    return Config(
        thresholds=thresholds,
        weights=weights,
        flags=flags,
        noise_phrases=noise_phrases,
        colour_map=colour_map,
        accessory_markers=accessory_markers,
        renewed_markers=renewed_markers,
        category_min_prices=category_min_prices,
    )
