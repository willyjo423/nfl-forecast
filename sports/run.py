"""Build, test and publish the NBA or NHL forecasts.

    python -m sports.run --sport nba
    python -m sports.run --sport nhl

Fetches (cached) results, rates teams, adds the DFS layer (NBA: team
strength from the DFS player projections; NHL: the starting goalie from the
DFS confirmations), fits the model with it, forecasts today's and tomorrow's
games, and writes docs/<sport>.json, docs/<sport>.html
and data/<sport>_metrics.json.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from sports import dfs as DFS
from sports import features as FE
from sports import fetch as F
from sports import model as M
from sports import render as R

ROOT = Path(__file__).resolve().parent.parent
ET = ZoneInfo("America/New_York")
log = logging.getLogger("sports.run")
FIRST = {"nba": 2016, "nhl": 2016}


def load_games(sport: str, today: dt.date) -> pd.DataFrame:
    frames = []
    for s in range(FIRST[sport], F.season_of(today) + 1):
        df = F.season_games(sport, s, today)
        if len(df):
            df["season"] = s
            frames.append(df)
    g = pd.concat(frames, ignore_index=True)
    g["done"] = g["done"].astype(str).str.lower().isin(["true", "1"])
    g["neutral"] = g["neutral"].astype(str).str.lower().isin(["true", "1"])
    g["playoff"] = g["playoff"].astype(str).str.lower().isin(["true", "1"])
    g["game_id"] = g["game_id"].astype(str)
    g = g.drop_duplicates("game_id", keep="last")
    return drop_exhibitions(g)


EXPANSION: set[str] = set()


def drop_exhibitions(g: pd.DataFrame, min_games: int = 20) -> pd.DataFrame:
    """All-Star and Rising Stars games come through the NBA scoreboard as
    regular games (EAST v WEST, Team LeBron, 40-point mini-games): 18 of them
    2017-26. A real franchise plays 20+ games a season; those sides do not.
    A side that was real last season counts as real now, so opening night
    survives. An expansion team's first ~20 games would be dropped too: if one
    is coming, add its code to EXPANSION."""
    c = pd.concat([g[["season", "home"]].set_axis(["season", "team"], axis=1),
                   g[["season", "away"]].set_axis(["season", "team"], axis=1)]).value_counts()
    real = {k for k, v in c.items() if v >= min_games or k[1] in EXPANSION}
    prev = {(s + 1, t) for s, t in real}
    ok = [((s, h) in real or (s, h) in prev) and ((s, a) in real or (s, a) in prev)
          for s, h, a in zip(g["season"], g["home"], g["away"])]
    return g[ok]


# NHL win picks lean this much on the model; the rest on the moneyline's no-vig
# probability. Graded on the season's published boards (Nov 22 - Dec 10, 130
# games with a line): when the model and the market disagreed on the winner the
# model was right 4 of 19, and log loss improved steadily as weight moved to the
# market (1.0: 0.645, 0.5: 0.642, 0.25: 0.641, 0.0: 0.641).
NHL_MODEL_WEIGHT = 0.25
# NBA win picks lean this much on the model and the rest on the spread. On the
# 1,248 NBA games with saved lines (2025-26 and this season), walk-forward:
# model alone picked 67.2% / 65.2% of winners, spread alone 69.0% / 65.5%,
# an even blend 69.3% / 66.7% - best or tied in both seasons.
NBA_MODEL_WEIGHT = 0.5
# NBA totals: subtract the model's running over-projection this season.
# Published boards ran +4.1 pts above the final on average and leaned Over in
# 78% of games (45.5% hit). A walk-forward fix using only earlier nights went
# 46-43 on the same games the raw model went 41-49. Shrunk toward zero until
# the season has enough games: offset * n / (n + SHRINK).
# Since the NBA total got its own short-memory rating (2026-12-11) this does
# little - walk-forward by date it is worth -0.003 pts (t = -0.3) - because
# the rating now tracks the scoring environment itself. Kept as a guard.
TOTAL_SHRINK = 100


def _no_vig(mh, ma):
    ih = -mh / (-mh + 100) if mh < 0 else 100 / (mh + 100)
    ia = -ma / (-ma + 100) if ma < 0 else 100 / (ma + 100)
    return ih / (ih + ia)


def calibrate(sport: str, pred: pd.DataFrame, oos: pd.DataFrame, season: int, metrics: dict,
              fit: dict | None = None) -> pd.DataFrame:
    """Season-level corrections that held up over the season, not one night."""
    if not len(pred):
        return pred
    pred = pred.copy()
    pred["model_win_prob"] = pred["home_win_prob"]
    if sport == "nba" and len(oos):
        cur = oos[oos["season"] == season]
        n = len(cur)
        if n:
            off = float((cur["total"] - cur["pred_total"]).mean()) * n / (n + TOTAL_SHRINK)
            for c in ("pred_total", "total_p25", "total_p75"):
                pred[c] = pred[c] + off
            metrics["total_offset"] = {"points": round(off, 2), "games": n}
    if sport == "nba" and fit is not None and "line_margin" in pred:
        have = pred["line_margin"].notna()
        if have.any():
            blend = (NBA_MODEL_WEIGHT * pred.loc[have, "pred_margin"]
                     + (1 - NBA_MODEL_WEIGHT) * pred.loc[have, "line_margin"].astype(float))
            pred.loc[have, "home_win_prob"] = fit["lr"].predict_proba(blend.to_numpy().reshape(-1, 1))[:, 1]
        metrics["win_prob_blend"] = {"model_weight": NBA_MODEL_WEIGHT, "rest": "spread"}
    if sport == "nhl":
        mh, ma = pred["ml_home"], pred["ml_away"]
        have = mh.notna() & ma.notna()
        mk = pd.Series(np.nan, index=pred.index)
        mk[have] = [_no_vig(float(h), float(a)) for h, a in zip(mh[have], ma[have])]
        pred.loc[have, "home_win_prob"] = (NHL_MODEL_WEIGHT * pred.loc[have, "model_win_prob"]
                                           + (1 - NHL_MODEL_WEIGHT) * mk[have])
        metrics["win_prob_blend"] = {"model_weight": NHL_MODEL_WEIGHT, "rest": "moneyline, no-vig"}
    return pred


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sport", choices=("nba", "nhl"), required=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    sport = a.sport
    now = dt.datetime.now(ET)
    today = now.date()

    games = load_games(sport, today)
    print(f"{sport}: {len(games):,} games, {games['done'].sum():,} finished", flush=True)
    if sport == "nhl":
        xg = F.nhl_xg(today)
        if len(xg):
            games = games.merge(xg[["game_id", "xg_home", "xg_away"]], on="game_id", how="left")
            print(f"nhl: MoneyPuck xG for {games.loc[games['done'], 'xg_home'].notna().mean():.1%} of finished games")
    g = M.team_ratings(games, sport)
    g = M.add_rest(g)

    if sport == "nba":
        tonight = DFS.nba_tonight()
        g = FE.nba_dfs(g, DFS.nba_history(), tonight)
        extra_m, extra_t, flag = FE.NBA_DFS_M, FE.NBA_DFS_T, None
        label = "DFS team strength (who is playing, from the DFS player projections)"
    else:
        tonight = DFS.nhl_tonight()
        logs = pd.concat([F.season_goalies(s, today) for s in range(FIRST[sport], F.season_of(today) + 1)],
                         ignore_index=True)
        g = FE.nhl_goalies(g, logs, tonight)
        sk_tonight = DFS.nhl_skaters_tonight()
        g = FE.nhl_skaters(g, DFS.nhl_skater_history(), sk_tonight)
        tonight = {"goalies": tonight, "skaters": sk_tonight}
        extra_m, extra_t, flag = FE.NHL_G_M, FE.NHL_G_T, None
        label = "DFS skater strength + starting goalie (DFS confirmations + his record)"

    # ---- the DFS layer is always part of the model
    chosen = M.walk_forward(g, extra_m, extra_t, sport=sport)
    metrics = M.evaluate(chosen)
    metrics["dfs_layer"] = label
    try:
        from sports import vs_line as VL
        cur = F.season_of(today)
        metrics["vs_line"] = VL.report(sport, chosen, cur, today)
        metrics["vs_line_last_season"] = VL.report(sport, chosen, cur - 1, today)
        # No small-sample override for the NHL: a 4-game "flag" was a coin
        # flip with a badge on it. Short histories simply flag nothing yet.
        metrics["flags"] = VL.flag_table(metrics["vs_line"], metrics["vs_line_last_season"])
    except Exception as exc:                                   # noqa: BLE001
        log.warning("vs-line report failed: %s", exc)
    print(json.dumps({k: v for k, v in metrics.items() if isinstance(v, (int, float))}, indent=1))

    # ---- final model and the slate
    fit = M.fit_final(g, extra_m, extra_t, sport=sport)
    metrics["coefficients"] = {"margin": {k: float(v) for k, v in fit["coef_m"].items()},
                               "total": {k: float(v) for k, v in fit["coef_t"].items()}}
    up = g[~g["done"] & (g["date"] >= today.isoformat())
           & (g["date"] <= (today + dt.timedelta(days=1)).isoformat()) & g["rate_margin"].notna()]
    # only games that have not started yet
    start = pd.to_datetime(up["start_utc"], utc=True, errors="coerce")
    up = up[start.isna() | (start > pd.Timestamp(now).tz_convert("UTC") - pd.Timedelta(minutes=10))]
    # book lines from the DFS site's odds feed (fills what ESPN/NHL lack)
    dates = sorted(up["date"].unique()) if len(up) else []
    book = DFS.nba_book(dates) if sport == "nba" else DFS.nhl_book(dates)
    up = up.copy()
    for c in ("ml_home", "ml_away"):
        up[c] = np.nan
    for i, r in up.iterrows():
        b = book.get((r["home"], r["away"])) or {}
        for c, v in b.items():
            if v is not None and (c.startswith("ml") or pd.isna(r.get(c))):
                up.at[i, c] = v
    pred = M.predict(fit, up) if len(up) else up
    pred = calibrate(sport, pred, chosen, F.season_of(today), metrics, fit)
    payload = R.payload(sport, pred, metrics, tonight, now)
    (ROOT / "docs" / f"{sport}.json").write_text(json.dumps(payload, indent=1, default=str))
    (ROOT / "docs" / f"{sport}.html").write_text(R.page(sport, payload))
    (ROOT / "data" / f"{sport}_metrics.json").write_text(json.dumps(metrics, indent=1, default=str))
    print(f"wrote docs/{sport}.html with {len(payload['games'])} games")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
