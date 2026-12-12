"""Offline checks of the NBA/NHL layer (sports/). No network.

    python test_sports.py

The ones that matter most: the ratings cannot see the future, and the pick
flags cannot be produced by a model with no edge.
"""
from __future__ import annotations

import sys
import traceback
import warnings

import numpy as np
import pandas as pd

from sports import model as M
from sports import render as R
from sports import run as RUN
from sports import vs_line as VL

warnings.filterwarnings("ignore")
PASS = FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok    {name}")
    else:
        FAIL += 1
        print(f"  FAIL  {name}  {detail}")


def section(t):
    print(f"\n{t}\n" + "-" * 66)


# ------------------------------------------------------------------ fixture
def league(seasons=(2020, 2021, 2022, 2023), n_teams=10, seed=0, playoff_drop=0.0):
    """A synthetic league with planted team strength and a playoff scoring drop."""
    rng = np.random.default_rng(seed)
    teams = [f"T{i:02d}" for i in range(n_teams)]
    strength = dict(zip(teams, rng.normal(0, 5, n_teams)))
    rows, gid = [], 0
    for s in seasons:
        day = pd.Timestamp(f"{s}-10-20")
        for k in range(120):
            perm = rng.permutation(teams)
            po = k >= 110
            for h, a in zip(perm[::2], perm[1::2]):
                mu = 110 - (playoff_drop if po else 0)
                hp = mu + 1.5 + strength[h] / 2 - strength[a] / 2 + rng.normal(0, 9)
                ap = mu - 1.5 + strength[a] / 2 - strength[h] / 2 + rng.normal(0, 9)
                rows.append({"game_id": str(gid), "date": day.date().isoformat(), "start_utc": None,
                             "home": h, "away": a, "neutral": False, "home_pts": round(hp),
                             "away_pts": round(ap), "done": True, "playoff": po, "season": s,
                             "line_margin": None, "line_total": None})
                gid += 1
            day += pd.Timedelta(days=1 if po else 2)
    return pd.DataFrame(rows), strength


# -------------------------------------------------------------------- tests
def test_ratings_leak_free():
    section("RATINGS CANNOT SEE THE FUTURE")
    g, _ = league(seasons=(2021, 2022))
    full = M.team_ratings(g, "nba")
    cut_day = sorted(g["date"].unique())[150]
    trunc = M.team_ratings(g[g["date"] <= cut_day], "nba")
    a = full[full["date"] == cut_day].set_index("game_id")["rate_margin"]
    b = trunc[trunc["date"] == cut_day].set_index("game_id")["rate_margin"].reindex(a.index)
    check("ratings on a day are identical with every later game deleted",
          len(a) > 0 and np.allclose(a.to_numpy(), b.to_numpy(), equal_nan=True),
          f"max diff {np.nanmax(np.abs(a - b)) if len(a) else 'n/a'}")


def test_ratings_recover_strength():
    section("RATINGS FIND PLANTED STRENGTH")
    g, strength = league()
    r = M.team_ratings(g, "nba")
    late = r[(r["season"] == 2023) & r["rate_margin"].notna()]
    true = late["home"].map(strength) - late["away"].map(strength)
    c = np.corrcoef(true, late["rate_margin"])[0, 1]
    check("rating margin tracks planted strength (corr > 0.8)", c > 0.8, f"corr {c:.3f}")


def test_playoff_feature():
    section("PLAYOFF TOTALS")
    g, _ = league(playoff_drop=8.0)
    g = M.add_rest(M.team_ratings(g, "nba"))
    with_po = M.walk_forward(g, [], [], sport="nba")
    without = M.walk_forward(g, [], [], sport="nhl")       # the NHL gets no playoff term
    po = with_po[with_po["game_id"].isin(g.loc[g["playoff"], "game_id"])]
    po0 = without[without["game_id"].isin(g.loc[g["playoff"], "game_id"])]
    bias = float((po["total"] - po["pred_total"]).mean())
    bias0 = float((po0["total"] - po0["pred_total"]).mean())
    check("without the term, playoff totals are over-projected", bias0 < -1.5, f"bias {bias0:.2f}")
    check("with it, the playoff bias mostly goes", abs(bias) < abs(bias0) / 2, f"bias {bias:.2f} vs {bias0:.2f}")
    fit = M.fit_final(g, [], [], sport="nba")
    check("the final fit carries the term", "playoff_f" in fit["cols_t"])
    up = g.tail(4).copy()
    up["playoff"] = [True, True, False, False]
    p = M.predict(fit, up)
    check("predict reads the playoff flag from the slate", p["pred_total"].iloc[0] < p["pred_total"].iloc[2] + 20)
    check("string 'True' is read as a playoff game",
          M._playoff(pd.DataFrame({"playoff": ["True", "False"]}))["playoff_f"].tolist() == [1.0, 0.0])


def _report(key, ranges):
    rows = []
    for (lo, hi), (n, won) in ranges.items():
        rows.append({"gap": f"{lo}-{hi}", "lo": lo, "hi": hi, "n": n, "won": won, "lost": n - won})
    return {key: rows}


def test_flags_need_real_evidence():
    section("FLAGS: NOISE IS NOT A PICK")
    ranges = [(0, 2), (2, 4), (4, 6), (6, 99)]
    rng = np.random.default_rng(1)
    sizes = [573, 406, 217, 137]
    fired = 0
    for _ in range(2000):
        rep = _report("spread", {r: (n, int(rng.binomial(n, 0.5))) for r, n in zip(ranges, sizes)})
        t = VL.flag_table(rep)
        fired += any(r["flag"] for r in t["spread"])
    check("a no-edge model flags on under 5% of nights", fired / 2000 < 0.05, f"{fired / 2000:.3f}")
    old = VL.flag_table(_report("spread", {(2, 4): (406, 190)}))["spread"][0]
    check("the old 53.2%-of-406 'market' flag no longer fires", old["flag"] is None, str(old))
    strong = VL.flag_table(_report("spread", {(0, 2): (1000, 600), (2, 4): (300, 150)}))["spread"]
    check("a 60%-over-1,000 range is flagged for the model", strong[0]["flag"] == "model", str(strong[0]))
    check("its neighbour at 50% is not", strong[1]["flag"] is None)
    fade = VL.flag_table(_report("total", {(0, 3): (1000, 400)}))["total"][0]
    check("a range the model loses 60% of flags the market side", fade["flag"] == "market" and fade["hit"] == 0.6)
    tiny = VL.flag_table(_report("moneyline", {(4, 99): (8, 8)}))["moneyline"][0]
    check("8-for-8 is not a flag (too few games)", tiny["flag"] is None and tiny["early"])
    check("the lower bound is reported", 0 < strong[1]["lower"] < 0.5)
    check("Wilson bound sits below the raw rate", VL.wilson_lower(60, 100, 1.96) < 0.6)


def test_no_vig():
    section("MONEYLINE")
    check("even odds are 50%", abs(RUN._no_vig(-110, -110) - 0.5) < 1e-12)
    p = RUN._no_vig(-200, 170)
    check("a -200 favourite is about 65% with the vig removed", 0.64 < p < 0.66, f"{p:.4f}")


def test_flag_note():
    section("PAGE NOTE")
    table = VL.flag_table(_report("spread", {(2, 4): (406, 190)}))
    html = R.flag_note([], table, "away", "home")
    check("no flags renders an explicit 'No flagged plays' note", "No flagged plays" in html)
    check("and nothing at all with no table", R.flag_note([], {}, "away", "home") == "")
    html = R.flag_note([({"away": "A<b>", "home": "H"}, {"take": "H -3", "market": "Spread", "hit": 0.6,
                                                         "n": 1000, "why": "model"})], table, "away", "home")
    check("flagged plays are listed and escaped", "Flagged plays" in html and "A&lt;b&gt;" in html)


def test_split_ratings_and_damp():
    section("SPLIT RATINGS, BLOWOUTS, EXHIBITIONS")
    g = pd.DataFrame({"home_pts": [140.0, 100.0], "away_pts": [100.0, 95.0]})
    d = M._damp(g, 20)
    check("a 40-pt blowout counts as 30", float(d["home_pts"][0] - d["away_pts"][0]) == 30.0)
    check("damping keeps the total", float(d["home_pts"][0] + d["away_pts"][0]) == 240.0)
    check("a 5-pt game is untouched", float(d["home_pts"][1]) == 100.0)
    lg, _ = league(seasons=(2021, 2022))
    saved = M.SETTINGS["nba"]
    try:
        M.SETTINGS["nba"] = {k: v for k, v in saved.items() if k != "total"}
        one = M.team_ratings(lg, "nba")
        M.SETTINGS["nba"] = dict(saved)
        two = M.team_ratings(lg, "nba")
    finally:
        M.SETTINGS["nba"] = saved
    check("the margin rating does not depend on the total settings",
          np.allclose(one["rate_margin"], two["rate_margin"], equal_nan=True))
    check("the total rating follows its own settings",
          not np.allclose(one["rate_total"], two["rate_total"], equal_nan=True))
    star = lg.iloc[:1].assign(game_id="x", home="EAST", away="WEST", home_pts=190, away_pts=180)
    up = lg.iloc[:1].assign(game_id="y", season=2023, done=False, home_pts=np.nan, away_pts=np.nan)
    kept = RUN.drop_exhibitions(pd.concat([lg, star, up]))
    check("All-Star sides are dropped", "x" not in set(kept["game_id"]))
    check("real games are kept", len(kept) == len(lg) + 1)
    check("opening night of a new season is kept", "y" in set(kept["game_id"]))


def test_nhl_xg_mix():
    section("NHL EXPECTED GOALS")
    g = pd.DataFrame({"home_pts": [4.0, 2.0, np.nan], "away_pts": [1.0, 3.0, np.nan],
                      "xg_home": [2.0, np.nan, 3.0], "xg_away": [2.0, 1.0, 1.0]})
    m = M._xg(g, 0.5)
    check("half goals, half xG where both exist", m["home_pts"][0] == 3.0 and m["away_pts"][0] == 1.5)
    check("a game without xG keeps its goals", m["home_pts"][1] == 2.0 and m["away_pts"][1] == 3.0)
    check("an unplayed game is left alone", np.isnan(m["home_pts"][2]))
    check("no xG columns: nothing changes", M._xg(g.drop(columns=["xg_home", "xg_away"]), 0.5).equals(
        g.drop(columns=["xg_home", "xg_away"])))
    check("the NHL margin rating mixes xG, the total does not",
          M.SETTINGS["nhl"].get("xg_mix") == 0.5 and not M.SETTINGS["nhl"]["total"].get("xg_mix"))
    lg, _ = league(seasons=(2021, 2022))
    plain = M.team_ratings(lg, "nhl")
    xg = M.team_ratings(lg.assign(xg_home=lg["home_pts"] * 0 + 100.0, xg_away=lg["away_pts"] * 0 + 100.0), "nhl")
    check("xG moves the margin rating", not np.allclose(plain["rate_margin"], xg["rate_margin"], equal_nan=True))
    check("xG leaves the total rating alone", np.allclose(plain["rate_total"], xg["rate_total"], equal_nan=True))


if __name__ == "__main__":
    for fn in [v for k, v in list(globals().items()) if k.startswith("test_")]:
        try:
            fn()
        except Exception:                                      # noqa: BLE001
            FAIL += 1
            print(f"  FAIL  {fn.__name__} raised")
            traceback.print_exc()
    print("\n" + "=" * 66 + f"\n{PASS} passed, {FAIL} failed\n" + "=" * 66)
    sys.exit(1 if FAIL else 0)
