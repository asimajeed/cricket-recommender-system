# Cricket Player Recommender System
**Optimising Fantasy XI Selection — Explainable, Condition-Aware**

CS-4053 Recommender Systems · FAST-NUCES Karachi · Spring 2026
*Abdul Ahad (22K-4221) · Muhammad Umer (22K-4160) · Saiyed Asim Majeed (22K-4535)*

An end-to-end recommender that takes a match context (`format · venue · pitch
type · optional team`) and returns the best 11-player Fantasy XI from
historical Cricsheet data — with a full explanation for every pick.

## Features
- **Parallel YAML parsing** with Parquet caching (~3 min cold, < 5 s warm).
- **Data-driven pitch-type derivation** — venues classified as
  *batting / balanced / bowling* from historical run/wicket distributions.
- **Performance Index Score (PIS)** — fully explainable weighted score
  combining career stats and recent form.
- **Decision Tree** condition-aware adjustment using `(format, pitch_type)`
  rather than raw venue (so it generalises to unseen grounds).
- **Two-pronged evaluation** — benchmark-XI rule comparison across 10 match
  scenarios + held-out per-match validation against actual top scorers.
- **Pitch- and team-aware** recommendation API.

## Quickstart
```bash
pip install -r requirements.txt

# Get the data (one-time)
wget https://cricsheet.org/downloads/all.zip
unzip all.zip -d all_male

# Run the notebook
jupyter notebook cricket_recommender.ipynb
```

The first run parses ~17 k YAML files (~3 min on 8 cores) and caches them as
Parquet. Subsequent runs load the cache instantly.

## Try a recommendation
Edit cell **§ 15 · Try Your Own XI** in the notebook:

```python
my_xi = recommend_xi(
    venue="Eden Gardens",
    match_type="T20",
    pitch_type="batting",          # batting / balanced / bowling / None
    formation={"batsman": 5, "allrounder": 2, "bowler": 4},
    team=None,                      # optional, e.g. "India"
)
```

## File map
| File                          | Purpose                                                  |
|-------------------------------|----------------------------------------------------------|
| `cricket_recommender.ipynb`   | Main notebook — pipeline, recommender, evaluation        |
| `cricket_parser.py`           | Parallel YAML → DataFrame parser with Parquet caching    |
| `benchmark.py`                | Pitch derivation + benchmark XI + evaluation metrics     |
| `tier_thresholds.json`        | Elite / Consistent / Developing thresholds (T20I/ODI)    |
| `viva_explanation.md`         | Detailed system explanation for academic presentation    |
| `requirements.txt`            | Python dependencies                                      |
| `all_male/` *(not tracked)*   | Raw Cricsheet YAML files                                 |

## Evaluation
The notebook evaluates the recommender in two complementary ways:

1. **Benchmark XI comparison.** For 10 match scenarios (T20/ODI × batting/
   balanced/bowling pitches), build a rule-based benchmark XI from raw stats
   and compare against the recommender's XI on `precision_at_11`, role
   balance, tier mix, and PIS quality differential.
2. **Held-out match overlap.** Generate a per-match XI for each of the
   most-recent 10 % of matches; measure overlap with the actual top-11
   scorers in that match.

See `viva_explanation.md § 10` for full methodology.

## Documentation
For a detailed walkthrough of the algorithm, design decisions, and viva
preparation, see [`viva_explanation.md`](viva_explanation.md).
