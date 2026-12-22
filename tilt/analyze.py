"""Study: do players lose more after losses? The analysis of the histories collect.py fetched.

    uv run python tilt/analyze.py [shuffles] [variant]   # 200 shuffles by default; writes tilt/results/results.json

A raw win rate after losses mixes three things:
- tilt: a loss makes the next game worse, and it fades with time;
- form: a bad day (tired, a bad connection) loses several games in a row, the losses are its symptom;
- matchmaking: a loss takes MMR away, so the next lobby is a little weaker and a win a little likelier.
And a finite series biases a win rate counted after a streak by itself (Miller & Sanjurjo, 2018).

So every number here is a ranked game's result minus the player's own ranked win rate (a residual), set against
the same number in histories with the player's results shuffled, the order of games and the pauses kept:
- shuffled over the whole history: no dependence between games at all (the bias of finite series stays in);
- shuffled within each session: the session's own level kept, only the order of results inside it lost. Not a test
  of form after all: in a session of two games it keeps both "two losses" and "two wins", so it erases most of the
  dependence of neighbours, and players stop by the result, which orders a session by itself (README.md).
Matchmaking does not depend on how long the player paused; tilt fades in a pause. So "after a loss" minus "after a
win" by the length of the pause tells them apart. The error of a cell: the spread of the shuffles and a bootstrap
over players, both kept.

The games counted: ranked (lobby 7) since SINCE, of MIN_DURATION and longer. The timeline around them: every match
of the player, ranked or normal, of MIN_DURATION and longer; the previous game is the one before in it.
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"  # collect.py writes it; not in git
RESULTS = Path(__file__).resolve().parent / "results"
SINCE = 1704067200  # 2024-01-01 UTC
MIN_DURATION = 900  # shorter: a remake or someone left at once, no MMR changes
MIN_RANKED = 20  # players with fewer ranked games since SINCE are left out
SESSION_GAP = 3600  # seconds from the end of a game to the start of the next that end a session
GAP_BINS = [600, 1200, 1800, 3600, 3 * 3600, 12 * 3600, 36 * 3600]
GAP_LABELS = ["<10m", "10-20m", "20-30m", "30-60m", "1-3h", "3-12h", "12-36h", ">36h"]
CLIP = 5  # streaks of 5 and more are one cell
BRACKETS = ["herald", "guardian", "crusader", "archon", "legend", "ancient", "divine", "immortal"]
NONE = 10**9  # the pause before a player's first game


def load() -> dict[str, np.ndarray]:
    accounts = {}
    for line in (DATA / "accounts.jsonl").open(encoding="utf-8"):
        a = json.loads(line)
        accounts[a["account_id"]] = a
    names = ("player", "bracket", "start", "end", "win", "ranked", "lobby", "mode", "leaver", "party", "avg_rank",
             "deaths", "duration", "radiant")
    cols: dict[str, list] = {k: [] for k in names}
    pid = 0
    for path in sorted((DATA / "histories").glob("*.json.gz")):
        acc = accounts[int(path.name.split(".")[0])]
        seen, kept = set(), []
        for g in json.loads(gzip.decompress(path.read_bytes())):
            if (g["match_id"] in seen or g.get("radiant_win") is None or (g.get("duration") or 0) < MIN_DURATION
                    or (g.get("start_time") or 0) < SINCE - 2 * 86400 or g.get("lobby_type") not in (0, 7)):
                continue
            seen.add(g["match_id"])
            kept.append(g)
        kept.sort(key=lambda g: g["start_time"])
        if sum(g["lobby_type"] == 7 and g["start_time"] >= SINCE for g in kept) < MIN_RANKED:
            continue
        for g in kept:
            radiant = g["player_slot"] < 128
            cols["player"].append(pid)
            cols["bracket"].append(BRACKETS.index(acc["bracket"]))
            cols["start"].append(g["start_time"])
            cols["end"].append(g["start_time"] + g["duration"])
            cols["win"].append(int(radiant == g["radiant_win"]))
            cols["ranked"].append(g["lobby_type"] == 7 and g["start_time"] >= SINCE)
            cols["lobby"].append(g["lobby_type"])
            cols["mode"].append(g.get("game_mode") or 0)
            cols["leaver"].append(g.get("leaver_status") or 0)
            cols["party"].append(g.get("party_size") or 0)
            cols["avg_rank"].append(g.get("average_rank") or 0)
            cols["deaths"].append(g.get("deaths") or 0)
            cols["duration"].append(g["duration"])
            cols["radiant"].append(radiant)
        pid += 1
    d = {k: np.array(v) for k, v in cols.items()}
    n = len(d["player"])
    first = np.ones(n, bool)
    first[1:] = d["player"][1:] != d["player"][:-1]
    gap = np.full(n, NONE)
    gap[1:] = d["start"][1:] - d["end"][:-1]
    gap[first] = NONE
    d["first"] = first
    d["gap"] = gap  # seconds from the end of the previous game to the start of this one
    d["new_session"] = first | (gap > SESSION_GAP)
    d["session"] = np.cumsum(d["new_session"]) - 1
    d["pos"] = np.arange(n) - np.flatnonzero(d["new_session"])[d["session"]] + 1  # 1: first game of a session
    d["prev_ranked"] = np.append(False, d["lobby"][:-1] == 7) & ~first
    d["prev_radiant"] = np.append(False, d["radiant"][:-1]) & ~first
    d["gap_bin"] = np.digitize(gap, GAP_BINS)
    # the half of the player's games a game is in: before or after the median start of his ranked games
    bounds = np.flatnonzero(first).tolist() + [n]
    half = np.zeros(n, int)
    for a, b in zip(bounds, bounds[1:]):
        half[a:b] = d["start"][a:b] >= np.median(d["start"][a:b][d["ranked"][a:b]])
    d["half"] = half
    return d


def streak_through(win: np.ndarray, group_start: np.ndarray) -> np.ndarray:
    """Signed run of equal results ending at each game, inside a group: -2 for the second loss in a row."""
    idx = np.arange(len(win))
    change = group_start.copy()
    change[1:] |= win[1:] != win[:-1]
    run_start = np.maximum.accumulate(np.where(change, idx, 0))
    return np.where(win == 1, 1, -1) * (idx - run_start + 1)


def prev_streak(win: np.ndarray, group_start: np.ndarray) -> np.ndarray:
    """Signed run ending at the previous game, inside a group: -2 after two losses, 0 for a group's first game."""
    out = np.append(0, streak_through(win, group_start)[:-1])
    out[group_start] = 0
    return out


def shuffle_within(win: np.ndarray, group: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The results shuffled inside each group (groups contiguous, numbered upward)."""
    return win[np.lexsort((rng.random(len(win)), group))]


def per_player(values: np.ndarray, d: dict) -> np.ndarray:
    """Each game's player's mean of `values` over his ranked games."""
    r = d["ranked"]
    s = np.bincount(d["player"][r], weights=values[r], minlength=d["player"].max() + 1)
    return (s / np.maximum(np.bincount(d["player"][r], minlength=len(s)), 1))[d["player"]]


def cells(key: np.ndarray, size: int, mask: np.ndarray, values: np.ndarray, d: dict) -> tuple[np.ndarray, np.ndarray]:
    """Per player and cell: the sum of `values` over the games of `mask`, and their count; arrays (players, size)."""
    P = d["player"].max() + 1
    k = d["player"][mask] * size + key[mask]
    s = np.bincount(k, weights=values[mask], minlength=P * size).reshape(P, size)
    c = np.bincount(k, minlength=P * size).reshape(P, size)
    return s, c


def stats(win: np.ndarray, d: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Every number of the study for one set of results, the real one or a shuffled one: per player and cell, the
    sum and the count of ranked games. Most sums are of the residual win."""
    r = d["ranked"]
    res = win - per_player(win, d)
    prev_win = np.append(0, win[:-1])
    S = 2 * CLIP + 1
    st = np.clip(prev_streak(win, d["new_session"]), -CLIP, CLIP) + CLIP  # index 0..10 for -5..+5
    sa = np.clip(prev_streak(win, d["first"]), -CLIP, CLIP) + CLIP
    pos = np.minimum(d["pos"], 8) - 1
    dpm = d["deaths"] / (d["duration"] / 60)
    # the streak a game ends inside its session, and whether the player played again within SESSION_GAP
    ends = np.clip(streak_through(win, d["new_session"]), -CLIP, CLIP) + CLIP
    again = np.append(~d["new_session"][1:], False).astype(float)
    G = 2 * len(GAP_LABELS)
    return {
        "streak_session": cells(st, S, r, res, d),
        "streak_any": cells(sa, S, r & ~d["first"], res, d),
        "streak_session_bracket": cells(d["bracket"] * S + st, 8 * S, r, res, d),
        "gap_prev": cells(2 * d["gap_bin"] + prev_win, G, r & ~d["first"], res, d),
        "gap_prev_ranked": cells(2 * d["gap_bin"] + prev_win, G, r & d["prev_ranked"], res, d),
        "pos": cells(pos, 8, r, res, d),
        "pos_prev": cells(2 * pos + prev_win, 16, r & ~d["new_session"], res, d),
        "deaths_streak": cells(st, S, r, dpm - per_player(dpm, d), d),
        "abandon_streak": cells(st, S, r, (d["leaver"] > 1).astype(float), d),
        "again_after": cells(ends, S, r, again - per_player(again, d), d),
        # radiant as a lottery for the previous result: first stage and reduced form, by pause
        "iv_first": cells(2 * d["gap_bin"] + d["prev_radiant"], G, r & d["prev_ranked"], prev_win.astype(float), d),
        "iv_reduced": cells(2 * d["gap_bin"] + d["prev_radiant"], G, r & d["prev_ranked"], res, d),
    }


def personal(win: np.ndarray, d: dict) -> np.ndarray:
    """Per player, per half of his games (index 0, 1) and for both (2): the win rate after a loss minus the win rate
    after a win inside the session; NaN without games of either kind."""
    m = d["ranked"] & ~d["new_session"]
    prev_win = np.append(0, win[:-1])
    P = d["player"].max() + 1
    key = (d["player"] * 2 + d["half"]) * 2 + prev_win
    wins = np.bincount(key[m], weights=win[m], minlength=4 * P).reshape(P, 2, 2)
    n = np.bincount(key[m], minlength=4 * P).reshape(P, 2, 2)
    wins = np.concatenate([wins, wins.sum(1, keepdims=True)], 1)
    n = np.concatenate([n, n.sum(1, keepdims=True)], 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return wins[..., 0] / n[..., 0] - wins[..., 1] / n[..., 1]


def personal_counts(d: dict) -> np.ndarray:
    """Per player and half (0, 1, both): the fewer of his games after a loss and after a win inside the session."""
    m = d["ranked"] & ~d["new_session"]
    prev_win = np.append(0, d["win"][:-1])
    P = d["player"].max() + 1
    n = np.bincount(((d["player"] * 2 + d["half"]) * 2 + prev_win)[m], minlength=4 * P).reshape(P, 2, 2)
    n = np.concatenate([n, n.sum(1, keepdims=True)], 1)
    return n.min(2)


def personal_summary(obs: np.ndarray, runs: dict[str, list[np.ndarray]], counts: np.ndarray) -> dict:
    """Is "after a loss minus after a win" a trait of the player? Against each kind of shuffle: the player's index
    minus its mean in the shuffles (his excess), the variance of the excess across players (observed and in the
    shuffles), and the correlation of the excess in the two halves of his games."""
    both = counts[:, 2] >= 30
    halves = (counts[:, 0] >= 15) & (counts[:, 1] >= 15)
    out = {"players": int(both.sum()), "players_halves": int(halves.sum()),
           "mean_index": float(np.nanmean(obs[both, 2]))}
    for kind, rs in runs.items():
        arr = np.array(rs)  # (runs, players, 3)
        expect = np.nanmean(arr, 0)
        excess = obs - expect
        var_null = [float(np.nanvar(a[both, 2] - expect[both, 2])) for a in arr]
        r_null = [corr(a[halves, 0] - expect[halves, 0], a[halves, 1] - expect[halves, 1]) for a in arr]
        out[kind] = {"mean_expected": float(np.nanmean(expect[both, 2])),
                     "var": float(np.nanvar(excess[both, 2])), "var_null": var_null,
                     "r": corr(excess[halves, 0], excess[halves, 1]), "r_null": r_null}
    return out


def corr(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    return float(np.corrcoef(x[ok], y[ok])[0, 1])


def matchmaking(d: dict) -> dict[str, float]:
    """How much weaker the next lobby is after a loss: average rank of consecutive ranked games, in medal stars
    (Herald 1 = 1 .. Divine 5 = 35, Immortal 36), after a loss and after a win."""
    stars = np.where(d["avg_rank"] > 0, (d["avg_rank"] // 10 - 1) * 5 + d["avg_rank"] % 10, 0)
    prev = np.append(0, stars[:-1])
    m = d["ranked"] & d["prev_ranked"] & (stars > 0) & (prev > 0)
    prev_win = np.append(0, d["win"][:-1])
    delta = stars - prev
    return {"games": int(m.sum()), "after_loss": float(delta[m & (prev_win == 0)].mean()),
            "after_win": float(delta[m & (prev_win == 1)].mean())}


def restrict(d: dict, variant: str) -> None:
    """Narrows the games counted (d["ranked"]) for a check of robustness; the timelines stay whole.
    solo: games the player queued alone (party size known and 1). steady: players whose ranked win rate is 45-55%
    in each half of their games (no smurf climbing, no account changing hands)."""
    if variant == "solo":
        d["ranked"] = d["ranked"] & (d["party"] == 1)
    elif variant == "steady":
        r = d["ranked"]
        P = d["player"].max() + 1
        k = d["player"][r] * 2 + d["half"][r]
        rate = np.bincount(k, weights=d["win"][r], minlength=2 * P) / np.maximum(np.bincount(k, minlength=2 * P), 1)
        ok = np.all(np.abs(rate.reshape(P, 2) - 0.5) <= 0.05, 1)
        d["ranked"] = r & ok[d["player"]]
    elif variant != "all":
        sys.exit(f"unknown variant {variant}")


def main() -> None:
    shuffles = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    variant = sys.argv[2] if len(sys.argv) > 2 else "all"
    boots = 500
    d = load()
    restrict(d, variant)
    r = d["ranked"]
    P = int(d["player"].max() + 1)
    print(f"variant {variant}: players with counted games {len(np.unique(d['player'][r]))}")
    print(f"players {P}, games in timelines {len(r)}, ranked games since 2024 {r.sum()}")
    print(f"ranked win rate {d['win'][r].mean():.4f}, radiant {d['win'][r & d['radiant']].mean():.4f}")
    gaps = d["gap"][~d["first"]]
    print("pause between games, quantiles (min):",
          {q: round(float(np.quantile(gaps, q)) / 60, 1) for q in (0.1, 0.25, 0.5, 0.6, 0.7, 0.8, 0.9)})
    print("ranked games per player, quantiles:",
          np.quantile(np.bincount(d["player"][r]), [0.1, 0.5, 0.9]).tolist())
    print("sessions: games in a session, mean", round(float(np.bincount(d["session"]).mean()), 2))

    rng = np.random.default_rng(7)
    obs = stats(d["win"], d)
    kinds = {"player": d["player"], "session": d["session"]}
    runs: dict[str, dict[str, list]] = {k: {key: [] for key in obs} for k in kinds}  # overall means per shuffle
    acc = {k: {key: [np.zeros_like(s, float), np.zeros_like(c, float)] for key, (s, c) in obs.items()} for k in kinds}
    pers_runs: dict[str, list] = {k: [] for k in kinds}
    for i in range(shuffles):
        for kind, group in kinds.items():
            w = shuffle_within(d["win"], group, rng)
            st = stats(w, d)
            for key, (s, c) in st.items():
                runs[kind][key].append(s.sum(0) / np.maximum(c.sum(0), 1))
                acc[kind][key][0] += s / shuffles
                acc[kind][key][1] += c / shuffles
            if i < 50:
                pers_runs[kind].append(personal(w, d))
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{shuffles} shuffles", flush=True)

    # players drawn with replacement: the spread of each cell's effect when the players vary, not only the order
    W = rng.multinomial(P, np.full(P, 1 / P), size=boots).astype(float)
    results: dict = {"variant": variant, "players": P, "ranked_games": int(r.sum()), "gap_labels": GAP_LABELS,
                     "clip": CLIP, "brackets": BRACKETS,
                     "players_by_bracket": np.bincount(d["bracket"][d["first"]], minlength=8).tolist(),
                     "ranked_by_bracket": np.bincount(d["bracket"][r], minlength=8).tolist(),
                     "win_rate": float(d["win"][r].mean()), "matchmaking": matchmaking(d),
                     "personal": personal_summary(personal(d["win"], d), pers_runs, personal_counts(d))}
    for key, (s, c) in obs.items():
        res = {"observed": (s.sum(0) / np.maximum(c.sum(0), 1)).tolist(), "n": c.sum(0).tolist()}
        for kind in kinds:
            res[f"null_{kind}"] = np.round(runs[kind][key], 6).tolist()  # a contrast needs the cells' joint spread
            ns, nc = acc[kind][key]
            with np.errstate(invalid="ignore", divide="ignore"):
                boot = (W @ s) / (W @ c) - (W @ ns) / (W @ nc)
            res[f"boot_{kind}"] = np.round(np.nan_to_num(boot), 6).tolist()
        results[key] = res
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / ("results.json" if variant == "all" else f"results_{variant}.json")
    path.write_text(json.dumps(results), encoding="utf-8")
    print("written", path)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
