import os
import yaml
import pandas as pd
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

# Default configuration from the notebook
MATCH_TYPES = {"T20", "IT20", "ODI"}

# Default cache file paths (same directory as this script)
_SCRIPT_DIR = Path(__file__).parent
DEFAULT_DELIVERIES_CACHE = _SCRIPT_DIR / "cache_deliveries.parquet"
DEFAULT_MATCHES_CACHE    = _SCRIPT_DIR / "cache_matches.parquet"


# ── Core Parsing ──────────────────────────────────────────────────────────────

def parse_match(path: Path) -> tuple[dict, list[dict]]:
    """
    Returns (match_meta, [delivery_rows]).
    Handles v0.91 and v0.92 YAML. Wicket field may be a dict or a list of dicts.
    """
    with open(path, "r", encoding="utf-8") as f:
        doc = yaml.safe_load(f)

    info = doc.get("info", {})
    match_type = info.get("match_type", "")
    if match_type not in MATCH_TYPES:
        return None, []

    match_id       = path.stem
    date           = info.get("dates", [""])[0]
    venue          = info.get("venue", "unknown")
    teams          = info.get("teams", [])
    competition    = info.get("competition", "")
    team_a, team_b = (teams + ["", ""])[:2]

    meta = dict(
        match_id=match_id, date=str(date), venue=venue,
        match_type=match_type, team_a=team_a, team_b=team_b,
        competition=competition,
    )

    rows = []
    for inning in doc.get("innings", []):
        if not isinstance(inning, dict):
            continue
        for inning_key, inning_data in inning.items():
            if not isinstance(inning_data, dict):
                continue
            if inning_data.get("forfeited") == "yes":
                continue
            batting_team = inning_data.get("team", "")
            deliveries   = inning_data.get("deliveries") or []
            _extract_deliveries(rows, meta, batting_team, deliveries)
    return meta, rows


def _extract_deliveries(rows, meta, batting_team, deliveries):
    for ball_entry in deliveries:
        if not isinstance(ball_entry, dict):
            continue
        for over_ball, d in ball_entry.items():
            if not isinstance(d, dict):
                continue
            runs_info  = d.get("runs", {}) or {}
            wicket_raw = d.get("wicket", None)

            if isinstance(wicket_raw, list):
                wicket = wicket_raw[0] if wicket_raw else None
            else:
                wicket = wicket_raw

            rows.append({
                **meta,
                "batting_team" : batting_team,
                "over_ball"    : str(over_ball),
                "batsman"      : d.get("batsman", ""),
                "non_striker"  : d.get("non_striker", ""),
                "bowler"       : d.get("bowler", ""),
                "batsman_runs" : int(runs_info.get("batsman", 0)),
                "extra_runs"   : int(runs_info.get("extras", 0)),
                "total_runs"   : int(runs_info.get("total", 0)),
                "is_boundary"  : 1 if runs_info.get("batsman") in (4, 6)
                                       and not runs_info.get("non_boundary") else 0,
                "wicket_kind"  : wicket.get("kind", "") if isinstance(wicket, dict) else "",
                "player_out"   : wicket.get("player_out", "") if isinstance(wicket, dict) else "",
            })


def _safe_parse(path: Path) -> tuple[dict | None, list[dict]]:
    """Worker-safe wrapper — returns (None, []) on any error."""
    try:
        return parse_match(path)
    except Exception:
        return None, []


# ── Full Parse ────────────────────────────────────────────────────────────────

def parse_all_files(data_dir_path, workers=None):
    """
    Parses all YAML files in the given directory using parallel processing.
    Returns (deliveries_df, matches_df).
    """
    data_dir = Path(data_dir_path)
    yaml_files = sorted(data_dir.glob("*.yaml"))
    n = len(yaml_files)
    if workers is None:
        workers = min(os.cpu_count() or 4, 8)
    
    print(f"Parsing {n:,} files across {workers} workers …")

    all_rows, all_metas, errors = [], [], 0
    done = 0

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_safe_parse, fp): fp for fp in yaml_files}
        for future in as_completed(futures):
            meta, rows = future.result()
            done += 1
            if done % 1000 == 0:
                print(f"  {done:>6,} / {n:,}")
            if rows:
                all_metas.append(meta)
                all_rows.extend(rows)
            elif meta is None:
                errors += 1

    print(f"\nDone.")
    print(f"  Delivery rows : {len(all_rows):,}")
    print(f"  Matches parsed: {len(all_metas):,}")
    print(f"  Errors skipped: {errors}")

    return pd.DataFrame(all_rows), pd.DataFrame(all_metas)


# ── Cache: Save & Load ────────────────────────────────────────────────────────

def save_cache(deliveries_df, matches_df,
               deliveries_path=DEFAULT_DELIVERIES_CACHE,
               matches_path=DEFAULT_MATCHES_CACHE):
    """
    Saves parsed DataFrames to Parquet files for fast reloading.
    Parquet is ~10x smaller than CSV and loads much faster.
    """
    deliveries_df.to_parquet(deliveries_path, index=False)
    matches_df.to_parquet(matches_path, index=False)
    print(f"Cache saved:")
    print(f"  Deliveries → {deliveries_path}  ({Path(deliveries_path).stat().st_size / 1e6:.1f} MB)")
    print(f"  Matches    → {matches_path}  ({Path(matches_path).stat().st_size / 1e6:.1f} MB)")


def load_cache(deliveries_path=DEFAULT_DELIVERIES_CACHE,
               matches_path=DEFAULT_MATCHES_CACHE):
    """
    Loads DataFrames from previously saved Parquet cache files.
    Returns (deliveries_df, matches_df).
    """
    print(f"Loading from cache …")
    deliveries_df = pd.read_parquet(deliveries_path)
    matches_df    = pd.read_parquet(matches_path)
    print(f"  Deliveries : {len(deliveries_df):,} rows")
    print(f"  Matches    : {len(matches_df):,} rows")
    return deliveries_df, matches_df


def cache_exists(deliveries_path=DEFAULT_DELIVERIES_CACHE,
                 matches_path=DEFAULT_MATCHES_CACHE):
    """Returns True if both cache files exist."""
    return Path(deliveries_path).exists() and Path(matches_path).exists()


# ── Smart Entry Point ─────────────────────────────────────────────────────────

def load_or_parse(data_dir_path,
                  deliveries_path=DEFAULT_DELIVERIES_CACHE,
                  matches_path=DEFAULT_MATCHES_CACHE,
                  force_reparse=False,
                  workers=None):
    """
    Primary entry point.
    - If cache files exist (and force_reparse=False): loads from cache instantly.
    - Otherwise: runs the full parallel parse and saves the result to cache.

    Args:
        data_dir_path  : Path to folder with *.yaml match files.
        deliveries_path: Where to save/load the deliveries cache (default: ./cache_deliveries.parquet).
        matches_path   : Where to save/load the matches cache (default: ./cache_matches.parquet).
        force_reparse  : Set True to ignore existing cache and re-parse from scratch.
        workers        : Number of parallel workers (default: auto-detect).

    Returns:
        (deliveries_df, matches_df)
    """
    if not force_reparse and cache_exists(deliveries_path, matches_path):
        return load_cache(deliveries_path, matches_path)

    if force_reparse:
        print("force_reparse=True — ignoring existing cache.")

    deliveries_df, matches_df = parse_all_files(data_dir_path, workers=workers)
    save_cache(deliveries_df, matches_df, deliveries_path, matches_path)
    return deliveries_df, matches_df


# ── CLI / Direct Execution ────────────────────────────────────────────────────

if __name__ == "__main__":
    # deliveries, matches = parse_all_files(DATA_FOLDER)
    # print(deliveries.head())
    pass
