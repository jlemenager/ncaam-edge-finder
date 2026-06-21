"""
ncaa_model.py
=============
NCAA Men's Division I Basketball margin-prediction training pipeline.
Mirrors wnba_model.py's architecture (EMA features, Four Factors, Elo,
lineup strength, XGBoost+LightGBM+Ridge ensemble, dual-score model,
pace-adjusted net rating, Optuna tuning, 5-fold TimeSeriesSplit CV) but
adapted for NCAA's much larger scale and different data source.

WHY A DIFFERENT DATA SOURCE
---------------------------
nba_api only covers the NBA/WNBA. There is no equivalent official stats
API for NCAA. This script uses ESPN's public (unofficial, undocumented)
API, the same approach used by community tools like cbbpy. ESPN can
change this API without notice — if a season's pull suddenly returns
much less data than expected, that's the most likely cause.

SCALE WARNING — READ BEFORE RUNNING
------------------------------------
Division I has ~360 teams and ~5,700 games per season, vs WNBA's 13
teams and ~240 games. A full-season pull means:
  - ~150 scoreboard calls (one per day of the season)
  - ~5,700 summary calls (one per game, for box score stats)
That's roughly 6,000 HTTP requests. At a polite 0.5s delay between
calls, that's about 50 minutes of pure wait time PER SEASON, plus
processing. Run this in Google Colab, not a local laptop, and expect
1-2 hours for a 2-season pull. Caching to parquet means you only pay
this cost once — reruns reuse cached data.

To test quickly first, set SEASONS to a single recent season and/or
set DATE_LIMIT_DAYS to a small number (e.g. 14) before doing a full run.
"""

import os, re, time, math, warnings
from datetime import datetime, timedelta
from collections import defaultdict

import numpy as np
import pandas as pd
import requests
import joblib
import matplotlib.pyplot as plt

import xgboost as xgb
import lightgbm as lgb
import optuna
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, brier_score_loss
from sklearn.isotonic import IsotonicRegression
from sklearn.calibration import calibration_curve
import scipy.stats as stats

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ══════════════════════════════════════════════════════════════════════════════
# 1. CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

RANDOM_SEED   = 42
EMA_SHORT     = 5
EMA_LONG      = 10
ELO_K         = 20
ELO_BASE      = 1500
OPTUNA_TRIALS = 30          # fewer than WNBA's 40 — NCAA dataset is much larger per trial
N_MC          = 10000

# Seasons to pull. Each entry is (season_label, start_date, end_date) covering
# the Division I regular season (roughly early November to mid-March).
# Start with ONE season to test before expanding.
SEASONS = [
    ("2025", "2024-11-04", "2025-03-09"),
    ("2026", "2025-11-03", "2026-03-08"),
]

# Set a small number here (e.g. 14) to test the pipeline quickly on a
# fraction of the season before committing to a full multi-hour pull.
DATE_LIMIT_DAYS = None    # None = full season; e.g. 14 = first 14 days only

CACHE_DIR = "ncaa_cache"
os.makedirs(CACHE_DIR, exist_ok=True)

API_DELAY     = 0.45
ESPN_BASE     = "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball"
HEADERS       = {"User-Agent": "Mozilla/5.0"}

MIN_GAMES_FOR_TRAINING_ROW = 3   # team needs at least this many prior games for EMA to mean anything


# ══════════════════════════════════════════════════════════════════════════════
# 2. ESPN DATA FETCHING  (with on-disk caching — each call is paid for once)
# ══════════════════════════════════════════════════════════════════════════════

def _date_range(start_str, end_str):
    start = datetime.strptime(start_str, "%Y-%m-%d")
    end   = datetime.strptime(end_str, "%Y-%m-%d")
    days  = (end - start).days + 1
    if DATE_LIMIT_DAYS is not None:
        days = min(days, DATE_LIMIT_DAYS)
    return [(start + timedelta(days=i)).strftime("%Y%m%d") for i in range(days)]


def fetch_scoreboard_day(date_compact: str) -> list[dict]:
    """
    Pull every Division I game for one calendar day.
    Cached to disk — a given day is only ever fetched once.
    """
    cache_path = os.path.join(CACHE_DIR, f"scoreboard_{date_compact}.parquet")
    if os.path.exists(cache_path):
        df = pd.read_parquet(cache_path)
        return df.to_dict("records")

    url = f"{ESPN_BASE}/scoreboard"
    try:
        r = requests.get(url, params={"dates": date_compact, "groups": 50, "limit": 400},
                         headers=HEADERS, timeout=20)
        r.raise_for_status()
        events = r.json().get("events", [])
    except Exception:
        events = []

    games = []
    for ev in events:
        try:
            comp = ev.get("competitions", [{}])[0]
            teams = comp.get("competitors", [])
            if len(teams) < 2:
                continue
            status = ev.get("status", {}).get("type", {}).get("state", "")
            if status != "post":
                continue   # only completed games are useful for training
            home = next((t for t in teams if t.get("homeAway") == "home"), teams[0])
            away = next((t for t in teams if t.get("homeAway") == "away"), teams[1])
            games.append({
                "event_id"           : ev.get("id", ""),
                "date"                : ev.get("date", "")[:10],
                "neutral_site"        : bool(comp.get("neutralSite", False)),
                "conference_game"     : bool(comp.get("conferenceCompetition", False)),
                "home_team_id"        : home["team"]["id"],
                "home_team_name"      : home["team"].get("displayName", ""),
                "home_team_abbr"      : home["team"].get("abbreviation", ""),
                "home_score"          : int(home.get("score", 0) or 0),
                "away_team_id"        : away["team"]["id"],
                "away_team_name"      : away["team"].get("displayName", ""),
                "away_team_abbr"      : away["team"].get("abbreviation", ""),
                "away_score"          : int(away.get("score", 0) or 0),
            })
        except Exception:
            continue

    pd.DataFrame(games).to_parquet(cache_path)
    time.sleep(API_DELAY)
    return games


def _parse_team_box_stats(stat_list: list[dict]) -> dict:
    """
    ESPN returns team box-score stats as a list of
    {"name": "fieldGoalsMade-fieldGoalsAttempted", "displayValue": "33-82", ...}
    rather than flat numeric fields. This parses by matching substrings in
    the (lowercased) stat name, since exact key names can vary slightly.
    """
    out = {}
    for item in stat_list:
        name = str(item.get("name", "")).lower()
        dv   = str(item.get("displayValue", ""))
        try:
            if "-" in dv and any(k in name for k in ["fieldgoals", "threepoint", "freethrows"]):
                made, att = dv.split("-")
                made, att = float(made), float(att)
                if "three" in name:
                    out["FG3M"], out["FG3A"] = made, att
                elif "free" in name:
                    out["FTM"], out["FTA"] = made, att
                else:
                    out["FGM"], out["FGA"] = made, att
            elif "rebound" in name:
                if "offensive" in name:        out["OREB"] = float(dv)
                elif "defensive" in name:      out["DREB"] = float(dv)
                elif "total" in name or name == "rebounds": out["REB"] = float(dv)
            elif "assist" in name:             out["AST"] = float(dv)
            elif "steal" in name:              out["STL"] = float(dv)
            elif "block" in name:              out["BLK"] = float(dv)
            elif "turnover" in name and "point" not in name: out["TOV"] = float(dv)
            elif "foul" in name and "technical" not in name and "flagrant" not in name:
                out["PF"] = float(dv)
        except Exception:
            continue
    return out


def _parse_player_box(players_section: list[dict], team_id: str) -> list[dict]:
    """Parse boxscore.players[] for one team into per-player stat rows."""
    rows = []
    for team_block in players_section:
        if str(team_block.get("team", {}).get("id", "")) != str(team_id):
            continue
        for stat_group in team_block.get("statistics", []):
            names = [n.lower() for n in stat_group.get("names", stat_group.get("labels", []))]
            for ath in stat_group.get("athletes", []):
                vals = ath.get("stats", [])
                row  = {"PLAYER_ID": ath.get("athlete", {}).get("id", ""),
                        "PLAYER_NAME": ath.get("athlete", {}).get("displayName", "")}
                for nm, v in zip(names, vals):
                    try:
                        if nm == "min": row["MIN"] = float(v)
                        elif nm == "pts": row["PTS"] = float(v)
                        elif nm == "reb": row["REB"] = float(v)
                        elif nm == "ast": row["AST"] = float(v)
                        elif nm == "stl": row["STL"] = float(v)
                        elif nm == "blk": row["BLK"] = float(v)
                        elif nm in ("to", "tov"): row["TOV"] = float(v)
                    except Exception:
                        continue
                if "PTS" in row:   # only keep players who actually played
                    rows.append(row)
    return rows


def fetch_game_summary(event_id: str, game_meta: dict) -> tuple:
    """
    Pull box score detail for one completed game.
    Returns (team_rows: list[dict] of length 2, player_rows: list[dict]).
    Cached to disk per event_id.
    """
    cache_path = os.path.join(CACHE_DIR, f"game_{event_id}.parquet")
    cache_path_p = os.path.join(CACHE_DIR, f"game_{event_id}_players.parquet")
    if os.path.exists(cache_path):
        team_rows = pd.read_parquet(cache_path).to_dict("records")
        player_rows = (pd.read_parquet(cache_path_p).to_dict("records")
                       if os.path.exists(cache_path_p) else [])
        return team_rows, player_rows

    url = f"{ESPN_BASE}/summary"
    try:
        r = requests.get(url, params={"event": event_id}, headers=HEADERS, timeout=20)
        r.raise_for_status()
        data = r.json()
    except Exception:
        return [], []

    box = data.get("boxscore", {})
    teams_block = box.get("teams", [])
    if len(teams_block) < 2:
        return [], []

    team_rows = []
    for tb in teams_block:
        tid    = str(tb.get("team", {}).get("id", ""))
        stats  = _parse_team_box_stats(tb.get("statistics", []))
        is_home = (tid == str(game_meta["home_team_id"]))
        row = {
            "GAME_ID"  : event_id,
            "GAME_DATE": game_meta["date"],
            "TEAM_ID"  : tid,
            "TEAM_NAME": game_meta["home_team_name"] if is_home else game_meta["away_team_name"],
            "TEAM_ABBREVIATION": game_meta["home_team_abbr"] if is_home else game_meta["away_team_abbr"],
            "PTS"      : game_meta["home_score"] if is_home else game_meta["away_score"],
            "OPP_PTS"  : game_meta["away_score"] if is_home else game_meta["home_score"],
            "IS_HOME"  : int(is_home),
            "IS_NEUTRAL_SITE"   : int(game_meta["neutral_site"]),
            "IS_CONFERENCE_GAME": int(game_meta["conference_game"]),
            **stats,
        }
        team_rows.append(row)

    player_rows = []
    for tb in teams_block:
        tid = str(tb.get("team", {}).get("id", ""))
        for p in _parse_player_box(box.get("players", []), tid):
            player_rows.append({
                "GAME_ID": event_id, "GAME_DATE": game_meta["date"],
                "TEAM_ID": tid, **p,
            })

    pd.DataFrame(team_rows).to_parquet(cache_path)
    if player_rows:
        pd.DataFrame(player_rows).to_parquet(cache_path_p)
    time.sleep(API_DELAY)
    return team_rows, player_rows


def build_raw_data(seasons: list[tuple]) -> tuple:
    """
    Walk every day of every season, pull the day's completed games,
    then pull box-score detail for each game.
    Returns (team_df, player_df).
    """
    all_team_rows, all_player_rows = [], []

    for season_label, start, end in seasons:
        dates = _date_range(start, end)
        print(f"\n  Season {season_label}: {len(dates)} days to scan")
        for i, d in enumerate(dates):
            games = fetch_scoreboard_day(d)
            if (i + 1) % 20 == 0:
                print(f"    Day {i+1}/{len(dates)}  ({d})  "
                      f"— {len(all_team_rows)//2:,} games processed so far")
            for g in games:
                team_rows, player_rows = fetch_game_summary(g["event_id"], g)
                if len(team_rows) == 2:
                    for tr in team_rows:
                        tr["SEASON"] = season_label
                    all_team_rows.extend(team_rows)
                for pr in player_rows:
                    pr["SEASON"] = season_label
                all_player_rows.extend(player_rows)

    team_df   = pd.DataFrame(all_team_rows)
    player_df = pd.DataFrame(all_player_rows)
    if not team_df.empty:
        team_df["GAME_DATE"] = pd.to_datetime(team_df["GAME_DATE"])
    if not player_df.empty:
        player_df["GAME_DATE"] = pd.to_datetime(player_df["GAME_DATE"])
    return team_df, player_df


# ══════════════════════════════════════════════════════════════════════════════
# 3. FEATURE ENGINEERING  (same Four Factors / EMA approach as WNBA)
# ══════════════════════════════════════════════════════════════════════════════

def derive_stats(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in ["FGM","FGA","FG3M","FG3A","FTM","FTA","TOV","OREB","DREB","REB","PF"]:
        if c not in df.columns: df[c] = 0.0
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)

    df["FG_PCT"]  = df["FGM"]  / df["FGA"].replace(0, np.nan)
    df["FG3_PCT"] = df["FG3M"] / df["FG3A"].replace(0, np.nan)
    df["FT_PCT"]  = df["FTM"]  / df["FTA"].replace(0, np.nan)
    df["EFG_PCT"] = (df["FGM"] + 0.5*df["FG3M"]) / df["FGA"].replace(0, np.nan)
    df["FTR"]     = df["FTA"] / df["FGA"].replace(0, np.nan)
    df["TOV_PCT"] = df["TOV"] / (df["FGA"] + 0.44*df["FTA"] + df["TOV"]).replace(0, np.nan)
    df["PACE_PROXY"] = df["FGA"] - df["OREB"] + df["TOV"] + 0.44*df["FTA"]
    if "OPP_PTS" in df.columns:
        df["NET_RATING"] = ((df["PTS"] - df["OPP_PTS"]) / df["PACE_PROXY"].replace(0, np.nan)) * 100
        df["MARGIN"]     = df["PTS"] - df["OPP_PTS"]
    return df


def compute_elo(team_df: pd.DataFrame) -> dict:
    base = (team_df[["GAME_ID","TEAM_ID","PTS","GAME_DATE"]]
            .drop_duplicates(subset=["GAME_ID","TEAM_ID"])
            .sort_values("GAME_DATE").reset_index(drop=True))
    pair = (base.merge(base[["GAME_ID","TEAM_ID","PTS"]]
                       .rename(columns={"TEAM_ID":"OPP_TEAM_ID","PTS":"OPP_PTS"}), on="GAME_ID")
            .query("TEAM_ID != OPP_TEAM_ID")
            .sort_values("GAME_DATE").reset_index(drop=True))
    ratings = defaultdict(lambda: float(ELO_BASE))
    done = set()
    for _, row in pair.iterrows():
        tid, oid, gid = str(row["TEAM_ID"]), str(row["OPP_TEAM_ID"]), str(row["GAME_ID"])
        if gid in done: continue
        done.add(gid)
        ra, rb = ratings[tid], ratings[oid]
        ea = 1/(1 + 10**((rb-ra)/400))
        sa = 1.0 if float(row["PTS"]) > float(row["OPP_PTS"]) else 0.0
        ratings[tid] = ra + ELO_K*(sa-ea)
        ratings[oid] = rb + ELO_K*((1-sa)-(1-ea))
    return dict(ratings)


def build_lineup_strength_series(player_df: pd.DataFrame) -> pd.DataFrame:
    """Per team-game lineup strength, computed from prior games only (no leakage)."""
    if player_df.empty:
        return pd.DataFrame(columns=["GAME_ID","TEAM_ID","LINEUP_STRENGTH"])
    pdf = player_df.copy()
    for c in ["PTS","REB","AST","STL","BLK","TOV","MIN"]:
        if c not in pdf.columns: pdf[c] = 0.0
    pdf["COMP_PM"] = ((pdf["PTS"] + 0.7*pdf["REB"] + pdf["AST"]
                       + pdf["STL"] + pdf["BLK"] - pdf["TOV"])
                      / pdf["MIN"].replace(0, np.nan))
    pdf = pdf.sort_values(["PLAYER_ID","GAME_DATE"])
    pdf["EMA_COMP"] = (pdf.groupby("PLAYER_ID")["COMP_PM"]
                          .transform(lambda x: x.shift(1).ewm(span=EMA_SHORT, adjust=False).mean()))
    pdf["EMA_COMP"] = pdf["EMA_COMP"].fillna(pdf["COMP_PM"].median())

    def _team_game_strength(g):
        w = g["MIN"].clip(lower=0.01)
        return pd.Series({"LINEUP_STRENGTH": np.average(g["EMA_COMP"].fillna(0), weights=w)})

    out = (pdf.groupby(["GAME_ID","TEAM_ID"])
              .apply(_team_game_strength).reset_index())
    return out


def assemble_dataset(team_df: pd.DataFrame, player_df: pd.DataFrame) -> tuple:
    """
    Build the final model-ready DataFrame: one row per team-game, with
    EMA features computed from PRIOR games only (shift(1) before EMA).
    """
    df = derive_stats(team_df).sort_values(["TEAM_ID","GAME_DATE"]).reset_index(drop=True)

    ema_cols = ["EFG_PCT","TOV_PCT","OREB_PCT" if "OREB_PCT" in df.columns else "OREB",
                "FTR","PTS","FG_PCT","FG3_PCT","FG3M","OREB","DREB","BLK","FTM",
                "FT_PCT","PACE_PROXY","NET_RATING","OPP_PTS"]
    ema_cols = list(dict.fromkeys([c for c in ema_cols if c in df.columns]))

    for col in ema_cols:
        for span, lbl in [(EMA_SHORT,"EMA5"), (EMA_LONG,"EMA10")]:
            df[f"{lbl}_{col}"] = (df.groupby("TEAM_ID")[col]
                                     .transform(lambda x: x.shift(1).ewm(span=span, adjust=False).mean()))

    # Rest days / fatigue
    df["PREV_DATE"]   = df.groupby("TEAM_ID")["GAME_DATE"].shift(1)
    df["REST_DAYS"]   = (df["GAME_DATE"] - df["PREV_DATE"]).dt.days.clip(upper=14).fillna(5)
    df["IS_B2B"]      = (df["REST_DAYS"] <= 1).astype(int)
    df["GAMES_LAST_7D"] = (df.groupby("TEAM_ID")["GAME_DATE"]
                              .transform(lambda s: s.apply(
                                  lambda d: ((s < d) & (s >= d - pd.Timedelta(days=7))).sum())))

    # Elo (chronological, leak-free: computed via running update, see compute_elo)
    elo_map_running = {}
    elo_vals = []
    base_sorted = df[["GAME_ID","TEAM_ID","PTS","OPP_PTS","GAME_DATE"]].sort_values("GAME_DATE")
    ratings = defaultdict(lambda: float(ELO_BASE))
    processed_games = set()
    elo_pre_lookup = {}
    for _, row in base_sorted.iterrows():
        tid, gid = str(row["TEAM_ID"]), str(row["GAME_ID"])
        elo_pre_lookup[(gid, tid)] = ratings[tid]
        if gid not in processed_games:
            pass
    # second pass to update after both teams of a game seen
    for gid, grp in base_sorted.groupby("GAME_ID"):
        if len(grp) != 2: continue
        r1, r2 = grp.iloc[0], grp.iloc[1]
        t1, t2 = str(r1["TEAM_ID"]), str(r2["TEAM_ID"])
        ra, rb = ratings[t1], ratings[t2]
        ea = 1/(1+10**((rb-ra)/400))
        sa = 1.0 if float(r1["PTS"]) > float(r1["OPP_PTS"]) else 0.0
        ratings[t1] = ra + ELO_K*(sa-ea)
        ratings[t2] = rb + ELO_K*((1-sa)-(1-ea))
    df["ELO_PRE"] = df.apply(lambda r: elo_pre_lookup.get((str(r["GAME_ID"]), str(r["TEAM_ID"])), ELO_BASE), axis=1)

    # Opponent Elo and H2H margin
    opp_elo = df[["GAME_ID","TEAM_ID","ELO_PRE"]].rename(
        columns={"TEAM_ID":"OPP_TEAM_ID","ELO_PRE":"OPP_ELO_PRE"})
    df = df.merge(opp_elo, on="GAME_ID", suffixes=("","_dup")) if "OPP_TEAM_ID" in df.columns else df
    if "OPP_TEAM_ID" not in df.columns:
        # build opponent map directly from the two-row-per-game structure
        opp_map = (df[["GAME_ID","TEAM_ID"]].copy())
        opp_map = opp_map.merge(opp_map, on="GAME_ID")
        opp_map = opp_map[opp_map["TEAM_ID_x"] != opp_map["TEAM_ID_y"]]
        opp_map = opp_map.rename(columns={"TEAM_ID_x":"TEAM_ID","TEAM_ID_y":"OPP_TEAM_ID"})
        df = df.merge(opp_map.drop_duplicates(subset=["GAME_ID","TEAM_ID"]), on=["GAME_ID","TEAM_ID"], how="left")
        df = df.merge(opp_elo, on=["GAME_ID"], how="left", suffixes=("","_x"))
    df["OPP_ELO_PRE"] = df["OPP_ELO_PRE"].fillna(ELO_BASE)
    df["ELO_DIFF"]    = df["ELO_PRE"] - df["OPP_ELO_PRE"]

    df["H2H_MARGIN"] = 0.0   # NCAA teams rarely repeat opponents within a season; default 0

    # Lineup strength
    ls = build_lineup_strength_series(player_df)
    if not ls.empty:
        df = df.merge(ls, on=["GAME_ID","TEAM_ID"], how="left")
    df["LINEUP_STRENGTH"] = df.get("LINEUP_STRENGTH", 0.0)
    df["LINEUP_STRENGTH"] = df["LINEUP_STRENGTH"].fillna(0.0)

    df["REF_FOUL_TENDENCY"] = 40.0   # fixed default — NCAA officiating data unreliable pre-game

    if "IS_NEUTRAL_SITE" not in df.columns: df["IS_NEUTRAL_SITE"] = 0
    if "IS_CONFERENCE_GAME" not in df.columns: df["IS_CONFERENCE_GAME"] = 0

    feature_cols = (
        [f"EMA5_{c}" for c in ema_cols] + [f"EMA10_{c}" for c in ema_cols] +
        ["REST_DAYS","IS_B2B","GAMES_LAST_7D","IS_HOME","IS_NEUTRAL_SITE",
         "IS_CONFERENCE_GAME","H2H_MARGIN","ELO_DIFF","LINEUP_STRENGTH","REF_FOUL_TENDENCY"]
    )
    feature_cols = [c for c in feature_cols if c in df.columns]

    # Drop rows without enough history for EMA to be meaningful
    df["GAME_NUM"] = df.groupby("TEAM_ID").cumcount()
    model_df = df[df["GAME_NUM"] >= MIN_GAMES_FOR_TRAINING_ROW].copy()
    model_df = model_df.dropna(subset=["MARGIN"]).reset_index(drop=True)
    for c in feature_cols:
        model_df[c] = model_df[c].fillna(0.0)

    return model_df, feature_cols


# ══════════════════════════════════════════════════════════════════════════════
# 4. MODELS  (ensemble, dual-score, pace-adjusted — same as WNBA)
# ══════════════════════════════════════════════════════════════════════════════

def optuna_tune_xgb(X, y, n_trials):
    def objective(trial):
        params = {
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        }
        tscv = TimeSeriesSplit(n_splits=3)
        scores = []
        for tr, va in tscv.split(X):
            m = xgb.XGBRegressor(**params, objective="reg:squarederror",
                                 random_state=RANDOM_SEED, n_jobs=-1, verbosity=0)
            m.fit(pd.DataFrame(X[tr]), y[tr])
            scores.append(np.sqrt(mean_squared_error(y[va], m.predict(pd.DataFrame(X[va])))))
        return np.mean(scores)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_params


def optuna_tune_lgb(X, y, n_trials):
    def objective(trial):
        params = {
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
        }
        tscv = TimeSeriesSplit(n_splits=3)
        scores = []
        for tr, va in tscv.split(X):
            m = lgb.LGBMRegressor(**params, verbose=-1, random_state=RANDOM_SEED, n_jobs=-1)
            m.fit(X[tr], y[tr])
            scores.append(np.sqrt(mean_squared_error(y[va], m.predict(X[va]))))
        return np.mean(scores)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_params


def fit_residual_dist(residuals):
    df_t, loc, scale = stats.t.fit(residuals)
    return (df_t, loc, scale)


def monte_carlo(pred, res_params, book_spread=None, n=N_MC):
    df_t, loc, scale = res_params
    sims = pred + stats.t.rvs(df=df_t, loc=loc, scale=scale, size=n, random_state=None)
    win_prob = float((sims > 0).mean())
    p5, p95  = float(np.percentile(sims, 5)), float(np.percentile(sims, 95))
    result = dict(predicted_margin=pred, win_probability=win_prob, p5=p5, p95=p95)
    if book_spread is not None:
        result["ats_prob"] = float((sims > book_spread).mean())
        result["edge"] = result["ats_prob"] - 0.524
    return result


def fit_calibrator(probs, wins):
    cal = IsotonicRegression(out_of_bounds="clip")
    cal.fit(probs, wins)
    return cal


# ══════════════════════════════════════════════════════════════════════════════
# 5. 5-FOLD TIME-SERIES CROSS VALIDATION  (same pattern as wnba_model.py)
# ══════════════════════════════════════════════════════════════════════════════

def cross_validate_pipeline(model_df, feature_cols, xgb_params, lgb_params, weights,
                            alpha=0.7, n_splits=5):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    X = model_df[feature_cols].values
    y = model_df["MARGIN"].values
    yt = model_df["PTS"].values
    yo = model_df["OPP_PTS"].values

    oof_combined = np.full(len(y), np.nan)
    fold_records = []

    print(f"\n{'='*60}\n  5-FOLD TIME-SERIES CV  (NCAA Men's)\n{'='*60}")

    for fold, (tr_idx, va_idx) in enumerate(tscv.split(X), start=1):
        Xtr, Xva = X[tr_idx], X[va_idx]
        ytr, yva = y[tr_idx], y[va_idx]
        ytr_t, ytr_o = yt[tr_idx], yo[tr_idx]
        Xtrdf, Xvadf = pd.DataFrame(Xtr, columns=feature_cols), pd.DataFrame(Xva, columns=feature_cols)

        m_xgb = xgb.XGBRegressor(**xgb_params, objective="reg:squarederror",
                                 random_state=RANDOM_SEED, n_jobs=-1, verbosity=0)
        m_xgb.fit(Xtrdf, ytr)
        m_lgb = lgb.LGBMRegressor(**lgb_params, verbose=-1, random_state=RANDOM_SEED, n_jobs=-1)
        m_lgb.fit(Xtr, ytr)
        m_ridge = Pipeline([("s", StandardScaler()), ("r", Ridge(alpha=10.0))])
        m_ridge.fit(Xtr, ytr)

        p_ens = (weights["xgb"]*m_xgb.predict(Xvadf) + weights["lgb"]*m_lgb.predict(Xva)
                + weights["ridge"]*m_ridge.predict(Xva))

        m_team = xgb.XGBRegressor(**xgb_params, objective="reg:squarederror",
                                  random_state=RANDOM_SEED, n_jobs=-1, verbosity=0)
        m_opp  = xgb.XGBRegressor(**xgb_params, objective="reg:squarederror",
                                  random_state=RANDOM_SEED+1, n_jobs=-1, verbosity=0)
        m_team.fit(Xtrdf, ytr_t); m_opp.fit(Xtrdf, ytr_o)
        p_dual = m_team.predict(Xvadf) - m_opp.predict(Xvadf)

        p_comb = alpha*p_ens + (1-alpha)*p_dual
        oof_combined[va_idx] = p_comb

        rmse = float(np.sqrt(mean_squared_error(yva, p_comb)))
        mae  = float(mean_absolute_error(yva, p_comb))
        dir_acc = float(((p_comb>0)==(yva>0)).mean())
        fold_records.append({"fold":fold, "rmse":rmse, "mae":mae, "dir_acc":dir_acc})
        print(f"  Fold {fold}/{n_splits}  RMSE={rmse:.2f}  MAE={mae:.2f}  Dir={dir_acc*100:.1f}%")

    fdf = pd.DataFrame(fold_records)
    print(f"\n  Mean RMSE: {fdf['rmse'].mean():.2f} +/- {fdf['rmse'].std():.2f}")
    print(f"  Mean Dir Acc: {fdf['dir_acc'].mean()*100:.1f}%")

    valid = ~np.isnan(oof_combined)
    return {"fold_df": fdf, "oof_combined": oof_combined[valid], "actuals": y[valid]}


# ══════════════════════════════════════════════════════════════════════════════
# 6. PREDICTOR CLASS
# ══════════════════════════════════════════════════════════════════════════════

def _ens_pred(ensemble, X, feature_cols):
    Xdf = pd.DataFrame(X.values if isinstance(X, pd.DataFrame) else X, columns=feature_cols)
    w = ensemble["weights"]
    return (w["xgb"]*ensemble["xgb_model"].predict(Xdf)
          + w["lgb"]*ensemble["lgb_model"].predict(Xdf.values)
          + w["ridge"]*ensemble["ridge_pipe"].predict(Xdf.values))

def _dual_pred(dual, X, feature_cols):
    Xdf = pd.DataFrame(X.values if isinstance(X, pd.DataFrame) else X, columns=feature_cols)
    return dual["m_team"].predict(Xdf) - dual["m_opp"].predict(Xdf)


class NCAAPredictor:
    """
    Same structure as WNBAPredictor, plus a team_elo snapshot since the
    live app can't recompute Elo from a full-league pull (360 teams is
    impractical to fetch on every Streamlit run). The snapshot reflects
    ratings as of training time — retrain periodically to keep it fresh.
    """
    def __init__(self, ensemble, dual, calibrator, res_params, feature_cols,
                 team_elo: dict, alpha=0.7):
        self.ensemble     = ensemble
        self.dual         = dual
        self.calibrator   = calibrator
        self.res_params   = res_params
        self.feature_cols = feature_cols
        self.team_elo     = team_elo   # {team_name_lower: elo_rating}
        self.alpha        = alpha

    def predict(self, feature_dict, book_spread=None):
        X = pd.DataFrame([{c: feature_dict.get(c, 0.0) for c in self.feature_cols}])
        pred = float((self.alpha*_ens_pred(self.ensemble, X, self.feature_cols)
                    + (1-self.alpha)*_dual_pred(self.dual, X, self.feature_cols))[0])
        mc = monte_carlo(pred, self.res_params, book_spread)
        cal = float(self.calibrator.predict([mc["win_probability"]])[0])
        return {
            "predicted_margin": round(pred, 2),
            "win_prob_calibrated": round(cal, 4),
            "margin_90ci": (round(mc["p5"],1), round(mc["p95"],1)),
            "edge_vs_spread": round(mc.get("edge", 0.0), 4),
        }

    def elo_for(self, team_name: str) -> float:
        name = team_name.lower()
        if name in self.team_elo:
            return self.team_elo[name]
        for k, v in self.team_elo.items():
            if any(w in k for w in name.split() if len(w) >= 4):
                return v
        return float(ELO_BASE)


# ══════════════════════════════════════════════════════════════════════════════
# 7. MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("="*60)
    print("  NCAA MEN'S BASKETBALL — Margin Prediction Pipeline")
    print(f"  Seasons: {[s[0] for s in SEASONS]}")
    if DATE_LIMIT_DAYS:
        print(f"  ⚠ DATE_LIMIT_DAYS={DATE_LIMIT_DAYS} — TEST MODE, not a full season")
    print("="*60)

    print("\n[1/7] Pulling game data from ESPN (this is the slow part)...")
    team_df, player_df = build_raw_data(SEASONS)
    print(f"\n  Team rows: {len(team_df):,}   Player rows: {len(player_df):,}")
    if team_df.empty:
        print("  ERROR: no data pulled. Check ESPN API access / date ranges.")
        return None

    print("\n[2/7] Engineering features...")
    model_df, feature_cols = assemble_dataset(team_df, player_df)
    print(f"  Model rows: {len(model_df):,}   Features: {len(feature_cols)}")

    print(f"\n[3/7] Optuna hyperparameter search ({OPTUNA_TRIALS} trials each)...")
    X_all = model_df[feature_cols].values
    y_all = model_df["MARGIN"].values
    xgb_params = optuna_tune_xgb(X_all, y_all, OPTUNA_TRIALS)
    lgb_params = optuna_tune_lgb(X_all, y_all, OPTUNA_TRIALS)
    print(f"  XGB params: {xgb_params}")
    print(f"  LGB params: {lgb_params}")

    print("\n[4/7] Computing ensemble blend weights...")
    tscv3 = TimeSeriesSplit(n_splits=3)
    w_rmse = {"xgb":[], "lgb":[], "ridge":[]}
    for tr, va in tscv3.split(X_all):
        mx = xgb.XGBRegressor(**xgb_params, objective="reg:squarederror",
                              random_state=RANDOM_SEED, n_jobs=-1, verbosity=0)
        ml = lgb.LGBMRegressor(**lgb_params, verbose=-1, random_state=RANDOM_SEED, n_jobs=-1)
        mr = Pipeline([("s", StandardScaler()), ("r", Ridge(alpha=10.0))])
        mx.fit(pd.DataFrame(X_all[tr], columns=feature_cols), y_all[tr])
        ml.fit(X_all[tr], y_all[tr]); mr.fit(X_all[tr], y_all[tr])
        for nm, m in [("xgb",mx),("lgb",ml),("ridge",mr)]:
            Xp = pd.DataFrame(X_all[va], columns=feature_cols) if nm=="xgb" else X_all[va]
            w_rmse[nm].append(np.sqrt(mean_squared_error(y_all[va], m.predict(Xp))))
    inv = {k: 1/np.mean(v) for k,v in w_rmse.items()}
    total = sum(inv.values())
    weights = {k: inv[k]/total for k in inv}
    print(f"  Weights — XGB:{weights['xgb']:.2f} LGB:{weights['lgb']:.2f} Ridge:{weights['ridge']:.2f}")

    print("\n[5/7] Running 5-fold time-series CV...")
    cv_results = cross_validate_pipeline(model_df, feature_cols, xgb_params, lgb_params, weights)

    print("\n[6/7] Training final models on full dataset...")
    Xdf_all = pd.DataFrame(X_all, columns=feature_cols)
    m_xgb_final = xgb.XGBRegressor(**xgb_params, objective="reg:squarederror",
                                   random_state=RANDOM_SEED, n_jobs=-1, verbosity=0)
    m_xgb_final.fit(Xdf_all, y_all)
    m_lgb_final = lgb.LGBMRegressor(**lgb_params, verbose=-1, random_state=RANDOM_SEED, n_jobs=-1)
    m_lgb_final.fit(X_all, y_all)
    m_ridge_final = Pipeline([("s", StandardScaler()), ("r", Ridge(alpha=10.0))])
    m_ridge_final.fit(X_all, y_all)
    ensemble = {"xgb_model":m_xgb_final, "lgb_model":m_lgb_final, "ridge_pipe":m_ridge_final, "weights":weights}

    m_team_final = xgb.XGBRegressor(**xgb_params, objective="reg:squarederror",
                                    random_state=RANDOM_SEED, n_jobs=-1, verbosity=0)
    m_team_final.fit(Xdf_all, model_df["PTS"].values)
    m_opp_final = xgb.XGBRegressor(**xgb_params, objective="reg:squarederror",
                                   random_state=RANDOM_SEED+1, n_jobs=-1, verbosity=0)
    m_opp_final.fit(Xdf_all, model_df["OPP_PTS"].values)
    dual = {"m_team": m_team_final, "m_opp": m_opp_final}

    oof_resids = cv_results["actuals"] - cv_results["oof_combined"]
    res_params = fit_residual_dist(oof_resids)
    oof_mc = np.array([monte_carlo(float(p), res_params)["win_probability"]
                       for p in cv_results["oof_combined"]])
    actual_wins = (cv_results["actuals"] > 0).astype(int)
    calibrator = fit_calibrator(oof_mc, actual_wins)

    print("\n[7/7] Building Elo snapshot and saving predictor...")
    final_elo = compute_elo(team_df)
    name_lookup = (model_df[["TEAM_ID","TEAM_NAME"]].drop_duplicates()
                   .set_index("TEAM_ID")["TEAM_NAME"].to_dict())
    team_elo_snapshot = {name_lookup.get(tid, tid).lower(): elo
                         for tid, elo in final_elo.items() if tid in name_lookup}

    predictor = NCAAPredictor(ensemble, dual, calibrator, res_params,
                              feature_cols, team_elo_snapshot)
    joblib.dump(predictor, "ncaam_predictor_v1.joblib")
    print(f"  Saved ncaam_predictor_v1.joblib  ({len(team_elo_snapshot)} teams in Elo snapshot)")
    print("\nPipeline complete.")
    return predictor, model_df, cv_results


if __name__ == "__main__":
    result = main()
    if result:
        predictor, model_df, cv_results = result
