"""Graph-based clustering with chain-guard, agglomerative splitting, and confidence scoring."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from statistics import median

from dlf.config import Config
from dlf.extract import ListingRecord
from dlf.match import PairEvaluation, check_hard_conflict


@dataclass(frozen=True)
class GroupResult:
    """Cluster assignment and confidence metadata for a single product group."""

    group_id: str
    member_ids: tuple[str, ...]
    group_confidence: float


@dataclass(frozen=True)
class ListingAssignment:
    """Final per-listing output record."""

    id: str
    group_id: str
    confidence: float
    review_reasons: tuple[str, ...]


def _connected_components(
    node_ids: list[str], edges: dict[tuple[str, str], PairEvaluation]
) -> list[list[str]]:
    """Compute deterministic connected components sorted by lowest member ID."""
    adj: dict[str, list[str]] = defaultdict(list)
    for (u, v), ev in edges.items():
        adj[u].append(v)
        adj[v].append(u)
    for k in adj:
        adj[k].sort()

    visited: set[str] = set()
    components: list[list[str]] = []
    for start in sorted(node_ids):
        if start in visited:
            continue
        comp: list[str] = []
        queue = [start]
        visited.add(start)
        while queue:
            cur = queue.pop(0)
            comp.append(cur)
            for nxt in adj.get(cur, ()):
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        components.append(sorted(comp))
    components.sort(key=lambda c: c[0])
    return components


def _has_internal_conflict(
    members: list[str],
    rec_map: dict[str, ListingRecord],
    merge_colours: bool,
) -> bool:
    """Return True if any pair within members violates a hard rule."""
    for i in range(len(members)):
        for j in range(i + 1, len(members)):
            if (
                check_hard_conflict(
                    rec_map[members[i]],
                    rec_map[members[j]],
                    merge_colours=merge_colours,
                )
                is not None
            ):
                return True
    return False


def _split_chaining_component(
    members: list[str],
    rec_map: dict[str, ListingRecord],
    pair_scores: dict[tuple[str, str], PairEvaluation],
    cfg: Config,
) -> list[list[str]]:
    """Split a component with internal hard conflicts via constrained agglomerative clustering."""
    clusters: list[list[str]] = [[m] for m in sorted(members)]
    min_merge_score = cfg.thresholds.uncertain_low

    while len(clusters) > 1:
        best_pair: tuple[int, int] | None = None
        best_score = -1.0

        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                c1, c2 = clusters[i], clusters[j]
                # Hard-rule gate across all cross-cluster pairs
                conflict = False
                scores: list[float] = []
                for u in c1:
                    for v in c2:
                        if (
                            check_hard_conflict(
                                rec_map[u],
                                rec_map[v],
                                merge_colours=cfg.flags.merge_colours,
                            )
                            is not None
                        ):
                            conflict = True
                            break
                        key = (u, v) if u < v else (v, u)
                        ev = pair_scores.get(key)
                        scores.append(ev.score if ev is not None else 0.0)
                    if conflict:
                        break
                if conflict or not scores:
                    continue
                avg_score = sum(scores) / len(scores)
                if avg_score >= min_merge_score and avg_score > best_score:
                    best_score = avg_score
                    best_pair = (i, j)

        if best_pair is None:
            break
        i, j = best_pair
        merged = sorted(clusters[i] + clusters[j])
        clusters = [c for idx, c in enumerate(clusters) if idx not in (i, j)]
        clusters.append(merged)
        clusters.sort(key=lambda c: c[0])

    return clusters


def _attribute_completeness(
    members: list[str], rec_map: dict[str, ListingRecord], merge_colours: bool
) -> float:
    """Measure how consistently optional attributes are populated across group members."""
    if len(members) <= 1:
        r = rec_map[members[0]]
        return 1.0 if r.model else 0.7

    recs = [rec_map[m] for m in members]
    checks: list[float] = []
    for attr in ("ram_gb", "storage_gb", "capacity", "size"):
        if any(getattr(r, attr) is not None for r in recs):
            present = sum(1 for r in recs if getattr(r, attr) is not None)
            checks.append(present / len(recs))
    if not merge_colours and any(r.colour is not None for r in recs):
        present = sum(1 for r in recs if r.colour is not None)
        checks.append(present / len(recs))
    if not checks:
        return 1.0
    return sum(checks) / len(checks)


def cluster_listings(
    records: list[ListingRecord],
    evaluations: list[PairEvaluation],
    cfg: Config,
) -> tuple[list[GroupResult], list[ListingAssignment], list[PairEvaluation]]:
    """Cluster listings into deterministic product groups with chain-guard and confidence."""
    rec_map = {r.id: r for r in records}
    pair_scores: dict[tuple[str, str], PairEvaluation] = {}
    merge_edges: dict[tuple[str, str], PairEvaluation] = {}

    for ev in evaluations:
        key = (ev.id_a, ev.id_b) if ev.id_a < ev.id_b else (ev.id_b, ev.id_a)
        pair_scores[key] = ev
        if ev.decision == "confident":
            merge_edges[key] = ev
        elif (
            ev.decision == "uncertain"
            and ev.conflict is None
            and ev.strict_attr_complete
        ):
            merge_edges[key] = ev

    raw_components = _connected_components(list(rec_map.keys()), merge_edges)

    final_clusters: list[list[str]] = []
    for comp in raw_components:
        if len(comp) > 1 and _has_internal_conflict(
            comp, rec_map, cfg.flags.merge_colours
        ):
            final_clusters.extend(
                _split_chaining_component(comp, rec_map, pair_scores, cfg)
            )
        else:
            final_clusters.append(comp)

    final_clusters.sort(key=lambda c: c[0])
    pad = max(3, len(str(len(final_clusters))))

    groups: list[GroupResult] = []
    assignments_by_id: dict[str, ListingAssignment] = {}

    for idx, members in enumerate(final_clusters, start=1):
        group_id = f"G-{idx:0{pad}d}"
        completeness = _attribute_completeness(
            members, rec_map, cfg.flags.merge_colours
        )

        if len(members) == 1:
            group_conf = 0.95 if rec_map[members[0]].model else 0.75
        else:
            edge_scores: list[float] = []
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    u, v = members[i], members[j]
                    key = (u, v) if u < v else (v, u)
                    if key in pair_scores:
                        edge_scores.append(pair_scores[key].score)
            min_edge = min(edge_scores) if edge_scores else 0.70
            group_conf = 0.75 * min_edge + 0.25 * completeness

        group_conf = round(max(0.0, min(1.0, group_conf)), 4)
        groups.append(
            GroupResult(
                group_id=group_id,
                member_ids=tuple(members),
                group_confidence=group_conf,
            )
        )

        # Within-group price outlier check
        prices = [rec_map[m].price for m in members if rec_map[m].price > 0]
        med_price = median(prices) if len(prices) >= 2 else None

        for m in members:
            rec = rec_map[m]
            reasons = list(rec.quality_flags)
            conf = group_conf

            if med_price is not None and rec.price > 0:
                if rec.price > med_price * 1.45 or rec.price < med_price / 1.45:
                    reasons.append("price_outlier")

            if not rec.brand:
                reasons.append("missing_brand")
                conf -= 0.15
            if not rec.model:
                reasons.append("missing_model")
                conf -= 0.15

            for flag in reasons:
                if flag == "suspicious_low_price":
                    conf -= 0.25
                elif flag == "category_mismatch":
                    conf -= 0.15
                elif flag == "brand_mismatch":
                    conf -= 0.20
                elif flag.startswith("title_details_conflict"):
                    conf -= 0.20
                elif flag == "price_outlier":
                    conf -= 0.20
                elif flag == "missing_brand_in_title":
                    conf -= 0.03

            conf = round(max(0.0, min(1.0, conf)), 4)
            if conf < cfg.thresholds.low_confidence_review and not any(
                r != "missing_brand_in_title" for r in reasons
            ):
                reasons.append("low_group_confidence")

            assignments_by_id[m] = ListingAssignment(
                id=m,
                group_id=group_id,
                confidence=conf,
                review_reasons=tuple(sorted(set(reasons))),
            )

    # Preserve input listing order
    assignments = [assignments_by_id[r.id] for r in records]
    return groups, assignments, evaluations
