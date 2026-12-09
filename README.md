# Duplicate Listing Finder

Marketplace sellers list the same physical product under wildly inconsistent titles—scrambling word order, injecting promotional boilerplate, splitting specs between `title` and `details`, and introducing brand/product typos—while near-identical variants (`P7` vs `P7 Pro`, `10000mAh` vs `20000mAh`, `Pack of 2` vs single unit, `Renewed` vs new, phone vs compatible case) must stay strictly separate. **Duplicate Listing Finder** is a deterministic, zero-network entity-resolution pipeline that parses structured attributes, resolves brand/model typos safely, blocks candidates, applies hard-rule variant gates before soft fuzzy scoring, and clusters listings into stable `group_id`s with confidence scores and a human-review queue.

---

## Results Summary (`listings.csv`, 500 rows)

| Metric | Value | Notes |
| --- | --- | --- |
| Listings read | **500** | 100% matched to deterministic `group_id`s in [`groups.csv`](groups.csv) |
| Distinct products found | **168** | 87 distinct products when `--merge-colours` is enabled |
| Groups with >1 listing | **129** | Multi-seller duplicate groups (up to 6 listings per group) |
| Singleton listings | **39** | Unique SKUs with no duplicate in the batch |
| Overall confidence | **0.96** | Mean per-listing confidence across all 500 listings |
| Low-confidence review queue | **6** | Flagged in [`review_queue.csv`](review_queue.csv) (`< 0.70` confidence) |
| Gold-set Pairwise Precision / Recall / F1 | **1.0000 / 1.0000 / 1.0000** | Evaluated on 79 hand-labelled listings (TP=45, FP=0, FN=0)* |

> \* **Honest caveat:** The gold set ([`tests/gold_labels.csv`](tests/gold_labels.csv)) is a small hand-labelled sample of 79 listings (15.8% of the dataset) created by reading the raw records across all brands and edge cases. It measures performance on representative patterns rather than serving as an exhaustive ground truth for all 500 rows.

---

## How to Run

### 1. Install dependencies (Python 3.10+)

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the matching CLI

```powershell
# Windows PowerShell
$env:PYTHONPATH = "src"
python -m dlf.cli --input listings.csv --out groups.csv --show-samples
```

```bash
# macOS / Linux
PYTHONPATH=src python -m dlf.cli --input listings.csv --out groups.csv --show-samples
```

Optional flags:
- `--merge-colours`: Group colour variants of the same product together (disabled by default; see [Judgment Calls](#known-limitations-and-judgment-calls)).
- `--review-out <path>`: Path for low-confidence listings CSV (default: `review_queue.csv`).
- `--config <path>`: Path to YAML configuration (default: `config.yaml`).
- `--gold <path>`: Optional gold-label CSV for pairwise precision/recall/F1 reporting (default: `tests/gold_labels.csv`).

**Expected outputs:**
- `groups.csv`: 500 rows (`id,group_id`), preserving input listing order, with deterministic IDs `G-001`..`G-168`.
- `review_queue.csv`: Low-confidence listings (`< 0.70`) with `id,group_id,reason`.
- Console summary with counts, confidence, gold-set metrics, and (with `--show-samples`) the 10 largest groups and 10 closest rejected near-miss pairs.

### 3. Run the test suite

```bash
pytest -q
```

---

## Approach & Pipeline Architecture

**Core design principle:** *Hard rules for variants, fuzzy matching only for typos and word order.*

Fuzzy string similarity alone cannot separate `Nexa P7` from `Nexa P7 Pro` or `Volta PowerGo 10000mAh` from `20000mAh` (whose titles differ by 1–2 characters). Instead, structured attributes act as strict gates before fuzzy token similarity is even evaluated:

```mermaid
flowchart LR
    A["Raw CSV<br/>(listings.csv)"] --> B["Normalize & Strip Noise<br/>(normalize.py)"]
    B --> C["Extract & Merge Attributes<br/>(title + details -> extract.py)"]
    C --> D["Brand & Model Vocab<br/>(typo-tolerant, digit/mod locked -> brands.py)"]
    D --> E["Block by<br/>(brand, category_family)"]
    E --> F["Hard-Rule Gate<br/>(model, RAM/storage, cap, size, pack, cond, accessory, colour)"]
    F -->|Pass| G["Soft Score<br/>(title sim + attr agreement + price prox)"]
    F -->|Fail| H["Reject Pair"]
    G --> I["Graph Clustering + Chain-Guard<br/>(cluster.py)"]
    I --> J["groups.csv + review_queue.csv<br/>+ Summary Report"]
```

1. **Normalize (`src/dlf/normalize.py`)**: NFKC Unicode normalization, lowercasing, emoji/symbol stripping (`✅`), punctuation-tolerant removal of marketplace noise phrases (`100% Genuine`, `Original | Sealed Pack`, `asli product, sealed`, `Latest 2026 Model`, `[Bill + Warranty]`, `Fast Delivery`), and whitespace collapsing.
2. **Extract (`src/dlf/extract.py`)**: Parses `title` and `details` independently for `ram_gb`, `storage_gb`, `capacity` (normalized to `mah`, `ml`, `w`, `mm`, `inch`), `size` (`uk N`, `double`, `king`), `pack_count` (`Pack of N` / `Combo Set of N`, ignoring feature counts like `2 Pillow Covers` or `3 Jars`), `condition` (`new` vs `renewed`), `is_accessory` + `accessory_target`, and canonical `colour`. Merges both fields and flags conflicts.
3. **Brand & Model Resolution (`src/dlf/brands.py`)**: Builds a canonical brand vocabulary from the `brand` column and resolves title typos (`Treklinea` → `trekline`, `Nexaa` → `nexa`) via `rapidfuzz` (`>= 85`). Builds a frequency-ordered model vocabulary per `(brand, category_family)` block; fuzzy merges are permitted **only** when extracted digits and variant modifiers (`pro`, `lite`, `max`, `slim`, `s`, `5g`, etc.) match identically—never turning `P7` into `P8` or dropping `Pro`.
4. **Blocking & Pairwise Scoring (`src/dlf/match.py`)**: Compares pairs only within `(brand, category_family)` blocks (with accessories isolated into `accessories`). Rejects any pair violating a hard rule, then computes a weighted `[0, 1]` score: `0.55 * title_sim + 0.35 * attr_agreement + 0.10 * price_proximity` (confident `>= 0.85`, uncertain `0.65–0.85`, no match `< 0.65`).
5. **Clustering & Chain-Guard (`src/dlf/cluster.py`)**: Takes connected components over confident edges (plus uncertain edges where model and all present attributes agree). If any component exhibits chaining (`A~B`, `B~C`, but `A` conflicts with `C`), it splits the component via constrained agglomerative clustering that forbids cross-cluster hard-rule violations. Assigns deterministic `G-xxx` IDs ordered by lowest member listing ID.

---

## Handled Edge Cases (Real Examples from `listings.csv`)

| Edge Case | Behaviour | Real Example (`listings.csv`) |
| --- | --- | --- |
| **Word-order & punctuation** | Token-sort/set similarity + punctuation cleaning | `L-003` (`5G Smartphone Nexa P8 - 8GB 256GB \| Midnight Black`) ↔ `L-204` (`5G Smartphone Nexa P8 - 8GB/256GB \| Black`) |
| **Brand & product typos** | Fuzzy brand lookup (`>= 85`) & token fuzzy matching | `L-015` (`Treklinea Runner 4`), `L-006` (`Smartphoen`), `L-033` (`Botle`), `L-060` (`Earbudss`) |
| **Noise phrases & emoji** | Regex stripping tolerant of case/delimiters | `L-019` (`✅ Fast Delivery`), `L-050` (`(Latest 2026 Model)`), `L-018` (`[Bill + Warranty]`), `L-013` (`asli product, sealed`) |
| **Split attributes** | `title` and `details` parsed separately and merged | `L-062` (`Nexa P7` in title, `Black; 8GB RAM, 256GB Storage` in details) ↔ `L-037` (all in title) |
| **Colour synonyms** | Canonical map in `config.yaml` | `Midnight Black` / `Matte Black` / `Graphite` → `black`; `Light Blue` → `sky blue`; `Ocean Blue` → `blue`; `Mint Green` → `green`; `Rose Gold` → `pink gold` |
| **Model & spec variants** | Hard rules lock model tokens, RAM/storage, capacity, size | `L-007` (`Note 11 Pro`) ≠ `L-328` (`Note 11`); `L-012` (`20000mAh`) ≠ `L-039` (`10000mAh`); `L-018` (`UK 8`) ≠ `L-123` (`UK 10`) |
| **Accessories** | `compatible with` / `case` isolated into `accessories` block | `L-016` (`Silicone Case Compatible with Nexa P7`, ₹249) ≠ `L-064` (`...Nexa P7 Pro`, ₹319) ≠ `L-037` (Nexa P7 phone) |
| **Renewed / Refurbished** | `condition=renewed` strictly separated from `new` | `L-004` (`Nexa P8 ... Certified Renewed`, ₹12,929) ≠ `L-003` (new `Nexa P8`, ₹18,529) |
| **Pack quantity** | `Pack of N` / `Combo Set of N` separated from single units | `L-033` (`Pack of 2 - Steel 750ml`, ₹1,639) ≠ `L-029` (single 750ml, ₹859); ignores `2 Pillow Covers` (`L-031`) and `3 Jars` (`L-113`) |
| **Suspicious price / category** | Price never forces merges; flags anomalies to `review_queue.csv` | `L-087` (`Vision 32 LED TV`, ₹1,569 under `Lumio / Electronics`) flagged `suspicious_low_price; category_mismatch` |

---

## Known Limitations and Judgment Calls

- **Colour policy (`--merge-colours`)**: By default (`merge_colours: false`), distinct colours (e.g., Lavender vs White earbuds) stay in separate groups because on Indian marketplaces sellers list different-coloured SKUs at different prices and customers filter by colour. Passing `--merge-colours` collapses colour variants into 87 product families when canonical catalog grouping across colours is desired.
- **Colour normalization choices**: `Midnight Black` and `Matte Black` map to `black`, `Graphite` maps to `black`, `Light Blue` maps to `sky blue`, `Ocean Blue` maps to `blue`, `Mint Green` maps to `green`, and `Rose Gold` maps to `pink gold`. These mappings match interchangeable seller naming observed in the catalog (e.g. `L-474` `Rose Gold; 41mm` vs `L-479` `41mm, Pink Gold` for Kairo Fit 2), though a catalog with genuinely distinct `Blue` and `Ocean Blue` SKUs under the same model would need those entries removed from `config.yaml`.
- **Price as a weak signal**: Price contributes only 10% (`price_proximity`) to the soft score and is used to flag intra-group outliers (`> 1.45x` or `< 1/1.45x` group median) or implausibly cheap categories (`category_min_prices`). It never triggers or overrides a hard rule.
- **Missing attributes**: When one listing omits an optional attribute (e.g., missing colour), it is treated as non-conflicting rather than a hard failure, lowering `attr_agreement` and group confidence; uncertain pairs (`0.65–0.85`) only merge if all present attributes are complete and matching.
- **Suspicious listings**: All 6 Lumio Vision LED TV rows (`L-087`, `L-115`, `L-171`, `L-248`, `L-257`, `L-359`, priced ₹1,369–₹2,249 in `Electronics`) are clustered by model (`Vision 32`, `Vision 43`, `Vision 55`) for consistency, **not** silently trusted—each receives a `< 0.70` confidence score (`0.52–0.55`) and is routed to [`review_queue.csv`](review_queue.csv).

---

## Design Note: Scaling to 20 Million Listings + 100,000 New/Day

Running all-pairs comparisons ($O(N^2)$) is impossible at $N = 2 \times 10^7$ ($2 \times 10^{14}$ pairs). Scaling the same precision-first architecture requires six production changes:

1. **Multi-key blocking & candidate generation**: Partition the catalog by `(canonical_brand, category_family)` and sub-block on `(normalized_model_signature, ram_storage, pack_count, condition)`. For listings with missing or noisy model tokens, add a MinHash-LSH / inverted token index over cleaned 2-shingles and title tokens (`top-K = 50` candidates per listing), keeping average comparisons per new listing under ~100 instead of $20\text{M}$.
2. **Incremental daily ingestion + dirty-block re-clustering**: Never re-cluster all 20M listings daily. Stream the 100,000 new/updated listings through stateless normalization and attribute extraction, query only the matching block/LSH buckets to attach to an existing `product_id` (if confident `>= 0.85` and conflict-free against the canonical group profile), and mark only touched blocks as "dirty" for a nightly batch chain-guard re-split if conflicting edges accumulate.
3. **Partitioned storage & distributed compute**: Store extracted `ListingRecord` structs and the `listing_id -> product_id` mapping in a partitioned store (e.g., PostgreSQL/Iceberg partitioned by `brand_bucket` + Redis/DynamoDB lookup for hot blocks). Run daily incremental matching on a stateless worker pool or Spark partitioned by `(brand, category_family)`, using `rapidfuzz.process.cdist` vectorized C++ routines for batch similarity scoring.
4. **Optional ANN embeddings as recall-only candidate generator**: For messy categories with long free-text titles, encode cleaned titles into compact 384-d embeddings (e.g., quantized MiniLM/BGE) indexed in FAISS HNSW/IVF-PQ per category family to retrieve `top-K` semantic candidates—while keeping deterministic hard attribute rules (`model`, `ram`, `capacity`, `pack_count`, `condition`, `is_accessory`) as the **non-negotiable final gate** so embeddings can boost recall without ever merging `P7` with `P7 Pro`.
5. **Quality monitoring, human-in-the-loop & stable IDs**: Route the `0.65–0.85` uncertain band and flagged anomalies (price outliers, title/details conflicts, category mismatches) to a prioritized human-review queue. Track daily merge rate, singleton rate, split rate, precision on weekly audited samples (500 pairs), and drift alerts when unseen brand/model token rates spike. Persist `product_id`s with an append-only merge/split audit log so downstream URLs and price-history charts remain stable across catalog updates.
6. **Idempotency, versioning & cost estimate**: Tag every run with a deterministic `config_hash` + `pipeline_version`; write outputs idempotently keyed by `(listing_id, content_hash)` so retries and partial backfills are safe. At 100k listings/day (~1.2 listings/sec average, ~10/sec peak), attribute extraction + block matching fits comfortably on 4–8 CPU workers (Spark/Kubernetes jobs) at roughly **\$50–\$150/month** in compute plus **\$100–\$200/month** for relational/KV storage and FAISS memory—well under \$350/month without GPU inference unless optional embeddings are enabled.

---

## Project Structure

```text
duplicate-listing-finder/
  README.md
  requirements.txt
  config.yaml            # thresholds, noise phrases, colour map, flags
  listings.csv           # 500 input marketplace listings
  groups.csv             # generated output (id, group_id)
  review_queue.csv       # generated low-confidence review items
  src/dlf/
    __init__.py
    config.py            # stdlib YAML-subset loader & typed Config
    normalize.py         # NFKC, emoji stripping, noise removal
    extract.py           # structured attribute parsing & title/details merge
    brands.py            # brand/model vocabularies & constrained fuzzy resolution
    match.py             # blocking, hard rules, soft scoring
    cluster.py           # connected components, chain-guard split, confidence
    report.py            # console summary, gold-set eval, sample diagnostics
    cli.py               # CLI entry point
  tests/
    test_extract.py
    test_match.py
    test_invariants.py
    gold_labels.csv      # 79 hand-labelled listings for validation
  .gitignore
  LICENSE                # MIT
```

## Future Work
- Add phonetic/keyboard-distance brand & model matching for multi-character typos.
- Incorporate image perceptual hashes / embeddings when product photos are available.
- Support multi-unit pack expressions (`2x`, `Set of 3`, `Twin Pack`) and regional attribute aliases.

## License
[MIT](LICENSE)
