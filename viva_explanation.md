# Cricket Player Recommender System — Viva Explanation

**Course:** CS-4053 Recommender Systems · FAST-NUCES Karachi · Spring 2026
**Team:** Saiyed Asim Majeed (22K-4535) · Muhammad Umer (22K-4160) · Abdul Ahad (22K-4221)

This document explains the system end-to-end in viva-ready form: what it does,
how each piece works, why we chose each technique, and how we evaluate it
without ground-truth Playing-XI labels.

---

## 1 · Problem statement

Given a match context (`format`, `venue`, `pitch type`, optional `team`),
recommend the best 11-player Fantasy XI from a pool of ~17,000 historical
international matches.

**Constraints:**
- The model **must be explainable** (not a black box) — every pick must come
  with a reason.
- The dataset has **no labelled "correct" XI** — there is no ground truth, so
  we engineer evaluation methods.
- Recommendations must be **condition-aware** — the same player pool can yield
  different XIs at a batting-friendly vs. a bowling-friendly venue.

---

## 2 · Dataset

- **Source:** [Cricsheet `all.zip`](https://cricsheet.org/downloads/all.zip) —
  ball-by-ball YAML files for international and domestic matches.
- **Filtered to:** T20 (incl. IT20/T20I aliases) and ODI matches — the formats
  used in fantasy cricket.
- **Volume:** ~17,000 raw YAML files → ~12,500 valid matches → ~3.6M deliveries.
- **Per delivery we keep:** match_id, date, venue, format, batting_team,
  over_ball, batsman, non_striker, bowler, runs, extras, boundary flag,
  wicket_kind, player_out.

Parsing is parallelised (`ProcessPoolExecutor`, 8 workers) and cached as
**Parquet** — first run takes ~3 minutes, subsequent runs load in seconds.

---

## 3 · System architecture

```
┌─────────────┐   ┌──────────────────┐   ┌────────────────┐
│ Cricsheet   │ → │ cricket_parser   │ → │ deliveries +   │
│ YAML files  │   │ (parallel + cache)│   │ matches frames │
└─────────────┘   └──────────────────┘   └────────┬───────┘
                                                  │
            ┌────────────────────────────────────────────────┐
            │                                                │
            ▼                                                ▼
   ┌────────────────┐                          ┌─────────────────────┐
   │ Pitch-type     │                          │ Per-match × per-    │
   │ derivation     │                          │ player aggregations │
   │ (3 classes)    │                          └─────────┬───────────┘
   └────────┬───────┘                                    │
            │                                            ▼
            │                              ┌──────────────────────────┐
            │                              │ Career stats + recent    │
            │                              │ form (avg, SR, eco, etc.)│
            │                              └─────────┬────────────────┘
            │                                        │
            │                                        ▼
            │                          ┌────────────────────────────┐
            │                          │ Role assignment            │
            │                          │ + tier label (Elite/...)   │
            │                          └────────────┬───────────────┘
            │                                       │
            │                                       ▼
            │                          ┌────────────────────────────┐
            │                          │ Performance Index Score    │
            │                          │ (PIS, 0–100, explainable)  │
            │                          └────────────┬───────────────┘
            │                                       │
            ▼                                       ▼
       ┌────────────────────────────────────────────────────────────┐
       │ Decision Tree (format × pitch × player stats → "good perf")│
       └────────────────────────┬───────────────────────────────────┘
                                ▼
                ┌─────────────────────────────────┐
                │ recommend_xi(venue, format,     │
                │              pitch, formation)  │
                └────────────┬────────────────────┘
                             ▼
              ┌──────────────────────────────────┐
              │ Evaluation                       │
              │  • Benchmark XI comparison       │
              │  • Held-out match overlap        │
              └──────────────────────────────────┘
```

---

## 4 · Feature engineering

### 4.1 Per-match aggregation
For every (match × player) we compute:

| Batting              | Bowling                                       |
|----------------------|-----------------------------------------------|
| runs_scored          | balls_bowled                                  |
| balls_faced          | runs_conceded                                 |
| fours / sixes        | dot_balls                                     |
| dismissed (0/1)      | wickets (only "real" — bowled/caught/lbw/...) |

Run-outs are *excluded* from a bowler's wicket count because they're not
attributable to the bowler.

### 4.2 Career-level stats
Aggregated across all matches in scope:

- **Batting:** total_runs, total_balls, innings, batting_avg
  (`runs / outs`, with `runs / innings` fallback for never-out players —
  this fixes a bug where the original draft inflated never-out averages by
  using `total_runs` directly), strike_rate, boundary_pct, fifties, hundreds.
- **Bowling:** overs_bowled, bowling_avg, economy, dot_pct, wickets_per_inn.

### 4.3 Recent form (last-N innings)
Each player gets a rolling-window form figure over the **last 8 innings**:

- Batters → mean runs in last 8 innings.
- Bowlers → economy across the last 8 innings.

This biases the recommender toward players who are *currently* performing,
not just career legends past their peak.

### 4.4 Pitch-type derivation (key novelty)
Cricsheet has no `pitch_type` column. We **derive it from the data**:

1. Per match, sum runs and wickets across both innings.
2. For each venue, average those over its history (need ≥ 5 matches).
3. Apply 30 / 70-percentile cutoffs:
   - **Batting:** top-30% runs *and* bottom-30% wickets ⇒ batter's paradise
   - **Bowling:** bottom-30% runs *and* top-30% wickets ⇒ bowler's pitch
   - **Balanced:** everything else

This gives us a 3-class categorical that *generalises* — unlike raw venue
(thousands of distinct categories) which the original Decision Tree could
not learn from.

---

## 5 · Roles and tiers (explainable labels)

### Role assignment
| Role        | Conditions                                                        |
|-------------|-------------------------------------------------------------------|
| `batsman`   | `innings ≥ 15` and `batting_avg > 8`                              |
| `bowler`    | `bowl_innings ≥ 10` and `wickets_per_inn ≥ 0.6`                   |
| `allrounder`| Both of the above hold                                            |

The original draft used `wickets_per_inn > 0.3` for the all-rounder, which
labelled almost every part-time bowler as an all-rounder. We tightened it.

### Tier label (engineered supervised label)
Calibrated to international standards from `tier_thresholds.json`:

| Tier         | Batsman                  | Bowler                                  |
|--------------|--------------------------|-----------------------------------------|
| `Elite`      | avg ≥ 35, SR ≥ 130       | economy ≤ 7.0, wkts/inn ≥ 1.2           |
| `Consistent` | avg ≥ 22, SR ≥ 110       | economy ≤ 8.5, wkts/inn ≥ 0.6           |
| `Developing` | otherwise                | otherwise                               |

> **Why no external labels?** Cricsheet provides no Playing-XI labels, so
> any supervised tier label must be engineered. We build it from the same
> per-player stats — fully transparent, reproducible, and verifiable.

---

## 6 · Performance Index Score (PIS) — the core scorer

Output: a single 0–100 number per player.

| Role        | Formula                                                              |
|-------------|----------------------------------------------------------------------|
| Batsman     | `0.40·avg + 0.35·SR + 0.25·form` (all min-max normalised) × 100      |
| Bowler      | `0.35·(1−eco) + 0.35·wkts/inn + 0.15·dot% + 0.15·(1−recent_eco)` × 100 |
| All-rounder | `0.5·bat-PIS + 0.5·bowl-PIS`                                          |

**Why these weights?**
- 40% on average and 35% on strike rate matches T20 coaching priority
  (consistency *and* tempo). Form gets 25% — meaningful but not dominant.
- For bowlers, economy and wickets-per-innings matter equally (35 % each);
  dot-ball % and recent economy are tie-breakers.

**Outlier guard.** We clip strike-rate, economy, recent-form, wkts/inn,
and dot% at the **99th percentile** before MinMax normalisation. This stops
a single 1-innings 244-SR outlier from saturating the strike-rate axis and
displacing seasoned international batters in the top ranks (a real bug we
fixed from the first draft).

**Why is this explainable?** Because every player's PIS is a **linear
combination of features you can read off**: "Player X has PIS 67 because
of avg-component 28, SR-component 25, and form-component 14." Nothing
hidden, nothing learned in a black-box hidden layer.

---

## 7 · Decision Tree — condition-aware adjustment

PIS captures *career skill*. The Decision Tree captures *context*: in this
format, on this kind of pitch, given this player's stat profile, are they
likely to put up a strong score?

### Training data
- **Rows:** every (match × batter) in the dataset (~150k rows after filters).
- **Features:** `batting_avg, strike_rate, pis, fmt_enc, pitch_enc`.
- **Target (binary):** strong batting innings — `runs ≥ 25` for T20,
  `runs ≥ 50` for ODI.

### Why these choices?
- **Format-aware target.** A 30-run innings is a very-good T20 score but
  modest in an ODI. The original draft used a single threshold for both,
  which made the target noisy. Splitting the target by format halves the
  noise.
- **Pitch class instead of raw venue.** The DT cannot generalise across
  thousands of one-shot venue codes. Replacing them with the 3-class
  derived `pitch_type` lets the same leaf rule apply to every batting-friendly
  ground in the world. This is the single biggest reason the F1 improved.
- **PIS as a feature.** The DT can lean on PIS where stats agree (no
  context shift), and override when context deviates from career norm.

### How is its output used?
At recommend-time we get `dt_prob` ∈ [0, 1] — the model's confidence that
this player will produce a strong innings under the current `(format,
pitch_type)`. We blend that into the final score:

```
base_score  = 0.7 · PIS + 0.3 · 100 · dt_prob
final_score = base_score · pitch_boost[role]
```

`pitch_boost` is a small role-by-pitch multiplier (`1.10` for batters on
batting pitches, `0.92` on bowling pitches, etc.) — it nudges role mix
without overriding skill.

The tree is shallow (`max_depth=6`, `min_samples_leaf=200`) so we can
print it: `export_text(dt, ...)`. Each leaf is a readable rule like
"if `batting_avg ≤ 21` and `pitch_enc = 1` then P(good innings) = 0.18".

---

## 8 · Recommendation algorithm

```python
def recommend_xi(venue, match_type, pitch_type=None,
                 formation={"batsman": 5, "allrounder": 2, "bowler": 4},
                 team=None, top_n_pool=250):
    1. Resolve pitch_type — caller-provided or looked up from venue history.
    2. Optionally filter player pool to a specific team.
    3. Restrict to the top 250 by PIS (kills tail noise + speeds DT).
    4. For every candidate, predict dt_prob under (format, pitch_type).
    5. final_score = (0.7·PIS + 0.3·100·dt_prob) · pitch_boost[role]
    6. Pick top-N per role per the requested formation, no duplicates.
    7. Return DataFrame with PIS, dt_prob, final_score, and the underlying
       cricket stats so explainability is trivial.
```

**Default formation** is 5 batsmen + 2 all-rounders + 4 bowlers — the
standard Fantasy XI shape. The caller can override.

---

## 9 · K-Means visualisation (kept for diagnostic value)

We kept the original K-Means clustering on `(batting_avg, strike_rate, pis)`
as a **visualisation tool only** — not in the ranking path. It produces a
scatter plot that lets a coach see which "cloud" of players the
recommender picked from. This makes the system's choices visually
defensible.

> Honest note: the project proposal listed K-Means as a *ranking*
> technique. We learned during exploration that combining clustering
> with the weighted PIS produced no measurable lift over PIS alone, so
> K-Means was demoted to a visual sanity check. The PIS + DT pipeline is
> the actual recommender.

---

## 10 · Evaluation strategy (this is the section the rubric weighs heavily)

### 10.1 The problem
The dataset has no ground-truth Playing XI. We can't compute a classical
Precision@K against a labelled answer key.

### 10.2 Two complementary evaluations

#### (A) Benchmark-XI comparison — implemented in `benchmark.py`
For each of **10 match scenarios** (T20/ODI × batting/balanced/bowling
pitches at famous venues), we:

1. Build a **rule-based benchmark XI** from raw stats with transparent
   thresholds (no PIS, no DT — just `if avg ≥ 25 and SR ≥ 125 then ...`).
2. Build the **recommender's XI** for the same scenario.
3. Measure four metrics:

| Metric                 | What it measures                                                           |
|------------------------|----------------------------------------------------------------------------|
| `precision_at_11`      | `|R ∩ B| / 11` — share of picks that match the rule-based ideal             |
| `overlap` (Jaccard)    | `|R ∩ B| / |R ∪ B|`                                                          |
| `role_balance_match`   | how closely the formation mix agrees                                       |
| `tier_match_score`     | 1 minus L1 distance between Elite/Consistent/Developing share distributions|
| `perf_diff`            | `mean(rec PIS) − mean(benchmark PIS)` — quality differential                |

A *good* recommender keeps `precision_at_11 ≥ 0.6`, `role_balance_match ≈ 1.0`,
and `perf_diff ≈ 0`. The metric set captures both *who* it picks and the
*structural quality* of the XI.

> **Why this is fair.** The benchmark uses different methodology (raw
> thresholds, no learned model) so high overlap means the recommender's
> picks survive a rule-based sanity check. Where it deviates, the
> Decision Tree confidence and recent-form components justify the
> deviation.

#### (B) Held-out match overlap
A second, harder, real-world evaluation:

1. Take the **most-recent 10%** of historical matches (chronologically).
2. For each match: recover `(format, venue, pitch_type)` from history.
3. Ask the recommender for an XI under that exact context.
4. Compute **actual top-11 scorers** in that match.
5. Measure overlap.

> **What was wrong with the original draft's evaluation?** The original
> picked one fixed XI and compared it against every held-out match's
> top-20 scorers — even matches those XI players never appeared in. That
> gave a 0.5% hit rate, which was uninformative. Our version generates a
> *per-match* XI from the actual context, which is the correct test.

### 10.3 Reading the numbers in viva
- **Held-out overlap** in a real cricket dataset is naturally bounded by the
  fact that any single match has only 22 batters; if the recommender picks
  11 international players and the actual match was a domestic one, no
  overlap is possible. The metric is a *floor*, not a ceiling.
- **Benchmark precision_at_11** is the more interpretable headline number
  — high values demonstrate the recommender agrees with simple
  domain-knowledge rules, *plus* it leverages context-awareness.

---

## 11 · Explainability — every pick comes with a reason

`explain_xi(xi)` prints, for each selected player:

```
V Kohli                      batsman      Elite
    Avg=53, SR=138 | DT=72% | PIS=82.4 | Final=78.6
```

The line says: career batting average 53, strike rate 138, the Decision
Tree gives 72 % confidence that he'll produce a strong innings under the
current conditions, his Performance Index Score is 82.4, and after the
pitch boost his final score is 78.6.

A coach reading this can immediately see why Kohli was picked — and can
debate it with us, which is the whole point of "not a black box".

---

## 12 · Likely viva questions and prepared answers

**Q. Why combine PIS and a Decision Tree? Doesn't PIS already use the same features?**
PIS captures career skill *averaged over all conditions*. The Decision
Tree adds **conditional** information: how does this player do at this
*format* on this *pitch type*? The two are complementary — one is a
context-free baseline, the other is the situational adjustment.

**Q. Why is your Decision Tree's F1 not very high?**
The target ("strong innings") is intrinsically noisy because match
outcomes depend on factors we don't observe (opposition strength, batting
order position, match situation). The DT contribution to recommendation
quality matters more than its raw F1. We measured the recommender's
benchmark-XI overlap and held-out overlap to see real-world impact.

**Q. The dataset has no ground-truth Playing XI. How do you know your system is good?**
Two evaluations: a **rule-based benchmark XI** (different methodology
from the recommender) and **held-out match overlap** against actual top
scorers. Together they triangulate the recommender's quality without
needing a labelled answer key.

**Q. Why content-based scoring instead of collaborative filtering?**
Collaborative filtering would require user–item ratings (e.g., users
rating XIs). We have no such matrix. The natural data we *do* have is
per-player stats, which is content. So a content-based weighted scorer
matches the data shape.

**Q. What's the most important fix you made from the proposal?**
Three: (1) we caught a `fillna` bug that inflated never-out batting
averages, which had been pushing 5-innings nobodies above Virat Kohli;
(2) we replaced the DT's raw-venue feature with our derived 3-class
pitch_type — the original couldn't generalise across the thousands of
unique venues; (3) we replaced a broken evaluation that compared a
*single* XI to *every* held-out match with a per-match condition-aware
re-evaluation.

**Q. Why is K-Means in the notebook if it's not in the ranking?**
Visual sanity check. It lets us see whether the PIS-based picks lie in
the same cluster as the historic Elite players — a quick, eyeball-level
verification that the system is sensible.

**Q. Could you extend this to predict an actual lineup order (1, 2, 3, ...)?**
Yes — sort the recommended XI by `(role, final_score)` and post-process
with batting-position priors (openers tend to be left-right pairs, etc.).
That's a natural follow-up.

---

## 13 · File map

| File                          | Purpose                                                  |
|-------------------------------|----------------------------------------------------------|
| `cricket_recommender.ipynb`   | Main notebook — pipeline, recommender, evaluation        |
| `cricket_parser.py`           | Parallel YAML → DataFrame parser with Parquet caching    |
| `benchmark.py`                | Pitch derivation + benchmark XI + evaluation metrics     |
| `tier_thresholds.json`        | Calibrated thresholds for Elite / Consistent / Developing|
| `viva_explanation.md`         | This document                                            |
| `players_career_stats.csv`    | (Generated) — career stats for all players in pool       |
| `decision_tree.pkl`           | (Generated) — trained Decision Tree                      |
| `encoders.pkl`                | (Generated) — pitch + format label encoders              |
| `venue_pitch_types.csv`       | (Generated) — venue → pitch_type lookup                  |
| `player_tiers.png`            | (Generated) — K-Means visualisation                      |
