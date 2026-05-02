"""
Benchmark XI generator and evaluation utilities.

The dataset has no ground-truth Playing XI labels, so we evaluate the
recommender against a *rule-based* benchmark XI built from transparent
domain-knowledge thresholds (avg / strike-rate / economy / wickets-per-inn)
and pitch-type adjustments. The recommender uses a learned Performance
Index Score plus a Decision Tree; the benchmark uses pure thresholds.
A good recommender should track the benchmark on most picks while
legitimately deviating on context-sensitive choices (form, pitch).

Public API:
    derive_pitch_type(matches, deliveries)  -> DataFrame venue -> pitch_type
    generate_benchmark_xi(players, fmt, pitch_type, formation, team) -> DataFrame
    evaluate_xi_pair(recommended, benchmark) -> dict
    run_evaluation_suite(recommend_fn, players, scenarios) -> DataFrame
    held_out_match_overlap(recommend_fn, deliveries, matches, players, n_recent_matches)
"""

from __future__ import annotations
from typing import Optional, Callable

import numpy as np
import pandas as pd


# ── Pitch-type derivation ─────────────────────────────────────────────────────

def derive_pitch_type(
    matches: pd.DataFrame,
    deliveries: pd.DataFrame,
    min_matches_at_venue: int = 5,
) -> pd.DataFrame:
    """
    Classify each venue as 'batting', 'balanced', or 'bowling' from history.

    Method:
      1. For each match, sum runs and wickets across both innings.
      2. Average per venue (require >= min_matches_at_venue).
      3. Use 30/70 percentile cutoffs on (avg_runs, avg_wickets) to label.

    Returns a DataFrame indexed by venue with avg_runs, avg_wickets, n_matches,
    pitch_type. Unknown venues default to 'balanced' at recommend time.
    """
    inn_runs = (deliveries.groupby(["match_id", "batting_team"])["total_runs"]
                .sum().reset_index(name="inn_runs"))
    inn_wkts = (deliveries[deliveries["wicket_kind"] != ""]
                .groupby(["match_id", "batting_team"])
                .size().reset_index(name="inn_wkts"))
    inn = inn_runs.merge(inn_wkts, on=["match_id", "batting_team"], how="left")
    inn["inn_wkts"] = inn["inn_wkts"].fillna(0)

    per_match = inn.groupby("match_id").agg(
        total_runs=("inn_runs", "sum"),
        total_wkts=("inn_wkts", "sum"),
    ).reset_index().merge(matches[["match_id", "venue"]], on="match_id")

    venue_stats = per_match.groupby("venue").agg(
        n_matches=("match_id", "count"),
        avg_runs=("total_runs", "mean"),
        avg_wickets=("total_wkts", "mean"),
    ).reset_index()

    venue_stats["pitch_type"] = "balanced"
    valid = venue_stats[venue_stats["n_matches"] >= min_matches_at_venue]
    if len(valid) >= 10:
        runs_q70 = valid["avg_runs"].quantile(0.70)
        runs_q30 = valid["avg_runs"].quantile(0.30)
        wkts_q70 = valid["avg_wickets"].quantile(0.70)
        wkts_q30 = valid["avg_wickets"].quantile(0.30)

        is_batting = ((venue_stats["avg_runs"] >= runs_q70)
                      & (venue_stats["avg_wickets"] <= wkts_q30))
        is_bowling = ((venue_stats["avg_runs"] <= runs_q30)
                      & (venue_stats["avg_wickets"] >= wkts_q70))
        venue_stats.loc[is_batting, "pitch_type"] = "batting"
        venue_stats.loc[is_bowling, "pitch_type"] = "bowling"

    return venue_stats.set_index("venue")


# ── Format-specific benchmark rules ───────────────────────────────────────────
#
# Each role rule has hard filters (min_avg, min_sr, ...) and a `score` function
# used to rank surviving candidates. Numbers are calibrated to international
# T20 / ODI standards (Cricinfo career-average distributions).

BENCHMARK_RULES = {
    "T20": {
        "batsman": {
            "filters": {"min_avg": 25, "min_sr": 125, "min_inn": 15},
            "score": lambda r: 0.45 * r["batting_avg"]
                              + 0.55 * (r["strike_rate"] / 2.0),
        },
        "bowler": {
            "filters": {"max_eco": 8.5, "min_wpi": 0.7, "min_bowl_inn": 10},
            "score": lambda r: 0.50 * max(0.0, 10 - r["economy"])
                              + 0.50 * (r["wickets_per_inn"] * 8),
        },
        "allrounder": {
            "filters": {"min_avg": 18, "min_wpi": 0.5, "min_inn": 15},
            "score": lambda r: 0.5 * (0.45 * r["batting_avg"] + 0.55 * r["strike_rate"] / 2.0)
                              + 0.5 * (0.5 * max(0.0, 10 - r["economy"]) + 0.5 * r["wickets_per_inn"] * 8),
        },
    },
    "ODI": {
        "batsman": {
            "filters": {"min_avg": 32, "min_sr": 80, "min_inn": 15},
            "score": lambda r: 0.60 * r["batting_avg"]
                              + 0.40 * (r["strike_rate"] / 2.0),
        },
        "bowler": {
            "filters": {"max_eco": 5.5, "min_wpi": 1.0, "min_bowl_inn": 10},
            "score": lambda r: 0.55 * max(0.0, 8 - r["economy"])
                              + 0.45 * (r["wickets_per_inn"] * 6),
        },
        "allrounder": {
            "filters": {"min_avg": 22, "min_wpi": 0.7, "min_inn": 15},
            "score": lambda r: 0.5 * (0.60 * r["batting_avg"] + 0.40 * r["strike_rate"] / 2.0)
                              + 0.5 * (0.55 * max(0.0, 8 - r["economy"]) + 0.45 * r["wickets_per_inn"] * 6),
        },
    },
}

# Pitch-type multipliers — favour the skill class the surface helps.
PITCH_BOOSTS = {
    "batting":  {"batsman": 1.10, "allrounder": 1.05, "bowler": 0.92},
    "balanced": {"batsman": 1.00, "allrounder": 1.00, "bowler": 1.00},
    "bowling":  {"batsman": 0.92, "allrounder": 1.05, "bowler": 1.10},
}

DEFAULT_FORMATION = {"batsman": 5, "allrounder": 2, "bowler": 4}


def _passes_filters(row, filters: dict) -> bool:
    """Check a player row against rule thresholds — readable on inspection."""
    if "min_avg"      in filters and row["batting_avg"]      < filters["min_avg"]:      return False
    if "min_sr"       in filters and row["strike_rate"]      < filters["min_sr"]:       return False
    if "max_eco"      in filters and row["economy"]          > filters["max_eco"]:      return False
    if "min_wpi"      in filters and row["wickets_per_inn"]  < filters["min_wpi"]:      return False
    if "min_inn"      in filters and row.get("innings", 0)   < filters["min_inn"]:      return False
    if "min_bowl_inn" in filters and row.get("bowl_innings", 0) < filters["min_bowl_inn"]: return False
    return True


def generate_benchmark_xi(
    players: pd.DataFrame,
    fmt: str = "T20",
    pitch_type: str = "balanced",
    formation: Optional[dict] = None,
    team: Optional[str] = None,
) -> pd.DataFrame:
    """
    Build a benchmark XI from raw stats with rule-based thresholds + pitch boost.

    Used as a domain-knowledge ground-truth proxy when comparing to the
    learned recommender's choices.
    """
    if formation is None:
        formation = DEFAULT_FORMATION
    fmt = fmt if fmt in BENCHMARK_RULES else "T20"

    df = players.copy()
    if team is not None and "team" in df.columns:
        df = df[df["team"] == team]

    rules  = BENCHMARK_RULES[fmt]
    boosts = PITCH_BOOSTS.get(pitch_type, PITCH_BOOSTS["balanced"])

    chosen_frames, used = [], set()
    for role, n_slots in formation.items():
        rule = rules[role]
        cand = df[df["role"] == role].copy()
        # Apply hard filters
        mask = cand.apply(lambda r: _passes_filters(r, rule["filters"]), axis=1)
        cand = cand[mask]
        if cand.empty:
            # Fall back to top-N in role ignoring filters (avoid empty XI)
            cand = df[df["role"] == role].copy()
        cand = cand[~cand["player"].isin(used)]
        cand["bm_score"] = cand.apply(rule["score"], axis=1) * boosts.get(role, 1.0)
        top = cand.nlargest(n_slots, "bm_score")
        chosen_frames.append(top)
        used.update(top["player"].tolist())

    xi = pd.concat(chosen_frames, ignore_index=True)
    return xi.sort_values("bm_score", ascending=False).reset_index(drop=True)


# ── Pairwise XI comparison metrics ────────────────────────────────────────────

def evaluate_xi_pair(recommended: pd.DataFrame, benchmark: pd.DataFrame) -> dict:
    """
    Compute multi-metric similarity between recommended and benchmark XIs.

    Metrics (all in [0, 1] except perf_diff):
      - overlap            : |R ∩ B| / |R ∪ B|     (Jaccard)
      - precision_at_11    : |R ∩ B| / 11
      - role_balance_match : 1 - sum |role_R - role_B| / 22  (max diff = 22)
      - tier_match_score   : 1 - sum |tier_share_R - tier_share_B| / 2
      - perf_diff          : mean(rec PIS) - mean(benchmark PIS); 0 means equal
    """
    R = set(recommended["player"])
    B = set(benchmark["player"])
    inter = len(R & B)
    union = max(len(R | B), 1)

    rec_roles = recommended["role"].value_counts().to_dict()
    bm_roles  = benchmark["role"].value_counts().to_dict()
    role_diff = sum(abs(rec_roles.get(k, 0) - bm_roles.get(k, 0))
                    for k in set(rec_roles) | set(bm_roles))

    tiers = {"Elite", "Consistent", "Developing"}
    rec_t = recommended["tier"].value_counts(normalize=True).to_dict()
    bm_t  = benchmark["tier"].value_counts(normalize=True).to_dict()
    tier_diff = sum(abs(rec_t.get(t, 0) - bm_t.get(t, 0)) for t in tiers)

    return {
        "overlap":            round(inter / union, 3),
        "precision_at_11":    round(inter / 11.0, 3),
        "role_balance_match": round(1.0 - role_diff / 22.0, 3),
        "tier_match_score":   round(1.0 - tier_diff / 2.0, 3),
        "rec_pis_mean":       round(recommended["pis"].mean(), 2),
        "benchmark_pis_mean": round(benchmark["pis"].mean(), 2),
        "perf_diff":          round(recommended["pis"].mean() - benchmark["pis"].mean(), 2),
    }


# ── Suite runner across multiple scenarios ────────────────────────────────────

def run_evaluation_suite(
    recommend_fn: Callable,
    players: pd.DataFrame,
    scenarios: list,
) -> pd.DataFrame:
    """
    Execute the recommender on each scenario, build a benchmark XI from the
    same scenario, and score the pair. Returns a wide DataFrame of metrics.

    Each scenario dict needs: name, format. Optional: venue, pitch_type, formation.
    """
    rows = []
    for sc in scenarios:
        formation = sc.get("formation") or DEFAULT_FORMATION
        rec = recommend_fn(
            venue=sc.get("venue", "unknown"),
            match_type=sc["format"],
            pitch_type=sc.get("pitch_type", "balanced"),
            formation=formation,
        )
        bm = generate_benchmark_xi(
            players,
            fmt=sc["format"],
            pitch_type=sc.get("pitch_type", "balanced"),
            formation=formation,
        )
        m = evaluate_xi_pair(rec, bm)
        m["scenario"] = sc["name"]
        m["format"]   = sc["format"]
        m["pitch"]    = sc.get("pitch_type", "balanced")
        rows.append(m)
    cols = ["scenario", "format", "pitch", "precision_at_11", "overlap",
            "role_balance_match", "tier_match_score",
            "rec_pis_mean", "benchmark_pis_mean", "perf_diff"]
    return pd.DataFrame(rows)[cols]


# ── Held-out match validation ─────────────────────────────────────────────────

def held_out_match_overlap(
    recommend_fn: Callable,
    deliveries: pd.DataFrame,
    matches: pd.DataFrame,
    venue_pitch_map: pd.DataFrame,
    holdout_frac: float = 0.10,
    top_k: int = 11,
) -> dict:
    """
    Sliding evaluation against actual matches.

    For the most-recent `holdout_frac` of matches, we:
      1. Determine each match's format + venue (-> pitch_type).
      2. Ask the recommender for an XI in that exact context.
      3. Compute the actual top-K performers in that match (by runs scored).
      4. Measure overlap between recommended XI and the top-K performers.

    A higher overlap means the recommender, given only context (no roster),
    successfully picks players who actually performed best there.
    """
    matches = matches.copy()
    matches["date"] = pd.to_datetime(matches["date"], errors="coerce")
    matches = matches.sort_values("date")
    cutoff = int(len(matches) * (1 - holdout_frac))
    holdout = matches.iloc[cutoff:]

    # Per-match runs by batter
    bat_runs = (deliveries.groupby(["match_id", "batsman"])["batsman_runs"]
                .sum().reset_index(name="runs"))

    overlaps, evaluated = [], 0
    for _, mrow in holdout.iterrows():
        mid = mrow["match_id"]
        scorers = bat_runs[bat_runs["match_id"] == mid]
        if len(scorers) < top_k:
            continue
        actual_top = set(scorers.nlargest(top_k, "runs")["batsman"])
        venue = mrow["venue"]
        pitch = (venue_pitch_map.loc[venue, "pitch_type"]
                 if venue in venue_pitch_map.index else "balanced")
        rec = recommend_fn(
            venue=venue,
            match_type=mrow["match_type"],
            pitch_type=pitch,
        )
        rec_set = set(rec["player"])
        overlaps.append(len(rec_set & actual_top) / top_k)
        evaluated += 1
        if evaluated >= 200:  # cap for runtime
            break

    return {
        "matches_evaluated": evaluated,
        "mean_overlap":      round(float(np.mean(overlaps)) if overlaps else 0.0, 3),
        "median_overlap":    round(float(np.median(overlaps)) if overlaps else 0.0, 3),
    }
