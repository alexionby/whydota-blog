"""Tables of the tilt study from results/results[_variant].json (analyze.py writes them).

    uv run python tilt/report.py [variant]

Every effect is in percentage points of win rate: the observed residual of a cell minus its mean in the shuffled
histories. "vs player": results shuffled over the player's whole history; "vs session": shuffled inside each
session, the session's level kept. The error is the larger of two: the spread of the shuffles (the order of games
varies) and the spread over players drawn with replacement (the players vary).
"""
import json
import sys
from pathlib import Path

import numpy as np

VARIANT = sys.argv[1] if len(sys.argv) > 1 else "all"
R = json.loads((Path(__file__).resolve().parent / "results" /
                ("results.json" if VARIANT == "all" else f"results_{VARIANT}.json")).read_text(encoding="utf-8"))
C = R["clip"]
GAPS = R["gap_labels"]


def contrast(key: str, weights: dict[int, float], kind: str = "player") -> tuple[float, float]:
    """Observed minus null of a weighted sum of cells, and its error; in points (x100)."""
    w = np.zeros(len(R[key]["observed"]))
    for i, v in weights.items():
        w[i] = v
    obs = float(np.dot(R[key]["observed"], w))
    null = np.array(R[key][f"null_{kind}"]) @ w
    boot = np.array(R[key][f"boot_{kind}"]) @ w
    return 100 * (obs - null.mean()), 100 * max(null.std(), boot.std())


def pooled(key: str, idx: list[int]) -> dict[int, float]:
    """Weights averaging cells by their counts."""
    n = np.array(R[key]["n"], float)
    total = n[idx].sum()
    return {i: n[i] / total for i in idx} if total else {}


def fmt(e: tuple[float, float]) -> str:
    v, s = e
    z = v / s if s else 0
    mark = "**" if abs(z) >= 3 else "*" if abs(z) >= 2 else ""
    return f"{v:+6.2f} ±{s:4.2f}{mark}"


def streaks(key: str, title: str) -> None:
    print(f"\n## {title}\n")
    print("streak   games     raw    vs player        vs session")
    for k in range(-C, C + 1):
        i = k + C
        label = "first" if k == 0 else (f"{k:+d}" + ("+" if abs(k) == C else ""))
        raw = 100 * R[key]["observed"][i]
        print(f"{label:>6} {R[key]['n'][i]:>8} {raw:+7.2f}  {fmt(contrast(key, {i: 1}))}  "
              f"{fmt(contrast(key, {i: 1}, 'session'))}")


def main() -> None:
    print(f"variant {R['variant']}: players {R['players']}, ranked games {R['ranked_games']}, "
          f"win rate {R['win_rate']:.4f}")
    print("players by bracket:", dict(zip(R["brackets"], R["players_by_bracket"])))
    print("ranked games by bracket:", dict(zip(R["brackets"], R["ranked_by_bracket"])))
    print("(* |z|>=2, ** |z|>=3)")
    streaks("streak_session", "Streak inside the session (pause < 1 h), residual win, points")
    streaks("streak_any", "Streak over the whole history, pauses ignored")

    for key in ("gap_prev", "gap_prev_ranked"):
        print(f"\n## Previous result x pause ({key}): after a loss, after a win, and their difference\n")
        print("pause      n loss   n win   after loss       after win        loss - win")
        for b, label in enumerate(GAPS):
            lo, wi = 2 * b, 2 * b + 1
            print(f"{label:>7} {R[key]['n'][lo]:>9} {R[key]['n'][wi]:>7}  {fmt(contrast(key, {lo: 1}))}  "
                  f"{fmt(contrast(key, {wi: 1}))}  {fmt(contrast(key, {lo: 1, wi: -1}))}")
        short = [0, 1, 2]
        long_ = [4, 5]
        loss_short, win_short = pooled(key, [2 * b for b in short]), pooled(key, [2 * b + 1 for b in short])
        loss_long, win_long = pooled(key, [2 * b for b in long_]), pooled(key, [2 * b + 1 for b in long_])
        did = {**{i: v for i, v in loss_short.items()}, **{i: -v for i, v in win_short.items()}}
        did.update({i: -v for i, v in loss_long.items()})
        did.update({i: v for i, v in win_long.items()})
        print(f"  (loss - win) under 30 min minus the same 1-12 h: {fmt(contrast(key, did))}")
        print(f"  after a loss, under 30 min minus 1-12 h:          "
              f"{fmt(contrast(key, {**loss_short, **{i: -v for i, v in loss_long.items()}}))}")

    print("\n## Game number in the session, residual win\n")
    print("game     games    vs player        vs session   | after a loss in it   after a win in it")
    for p in range(8):
        lo, wi = 2 * p, 2 * p + 1
        tail = "" if p == 0 else (f"| {fmt(contrast('pos_prev', {lo: 1}))}    {fmt(contrast('pos_prev', {wi: 1}))}")
        print(f"{p + 1:>4}{'+' if p == 7 else ' '} {R['pos']['n'][p]:>8}  {fmt(contrast('pos', {p: 1}))}  "
              f"{fmt(contrast('pos', {p: 1}, 'session'))}  {tail}")

    print("\n## Other outcomes by the streak inside the session (observed minus shuffled)\n")
    print("streak   deaths/min x100   abandons, points   plays again within 1 h, points (streak the game ends)")
    for k in range(-C, C + 1):
        i = k + C
        label = "first" if k == 0 else f"{k:+d}"
        print(f"{label:>6}  {fmt(contrast('deaths_streak', {i: 1}))}  {fmt(contrast('abandon_streak', {i: 1}))}"
              f"  {fmt(contrast('again_after', {i: 1}))}")

    print("\n## Radiant as a lottery for the previous result (instrumental variable)\n")
    for name, bins in (("pause < 30 min", [0, 1, 2]), ("pause 1-12 h", [4, 5]), ("any pause", list(range(8)))):
        n = np.array(R["iv_first"]["n"], float)
        fs = rf = 0.0
        n1 = n0 = 0.0
        for b in bins:
            d, r = 2 * b, 2 * b + 1
            wb = n[d] + n[r]
            fs += wb * (R["iv_first"]["observed"][r] - R["iv_first"]["observed"][d])
            n1, n0 = n1 + n[r], n0 + n[d]
        total = n1 + n0
        fs /= total
        w = {}
        for b in bins:
            d, r = 2 * b, 2 * b + 1
            wb = (n[d] + n[r]) / total
            w[r], w[d] = wb, -wb
        rf_v, rf_s = contrast("iv_reduced", w)
        fs_se = 0.5 * np.sqrt(1 / n1 + 1 / n0)
        print(f"{name:>15}: radiant wins the previous game {100 * fs:+.2f} ±{100 * fs_se:.2f} points more; "
              f"the next game {rf_v:+.3f} ±{rf_s:.3f}; so a previous WIN changes the next game by "
              f"{rf_v / (100 * fs) * 100:+.1f} ±{rf_s / (100 * fs) * 100:.1f} points")

    print("\n## By bracket: after 2+ losses / 2+ wins inside the session, vs player\n")
    S = 2 * C + 1
    key = "streak_session_bracket"
    for bi, name in enumerate(R["brackets"]):
        losses = pooled(key, [bi * S + k + C for k in range(-C, -1)])
        wins = pooled(key, [bi * S + k + C for k in range(2, C + 1)])
        n_l = sum(R[key]["n"][i] for i in losses)
        print(f"{name:>9}: after 2+ losses {fmt(contrast(key, losses))} (n {n_l:>6})   "
              f"after 2+ wins {fmt(contrast(key, wins))}")

    mm = R["matchmaking"]
    print(f"\n## Matchmaking: change of the lobby's average rank to the next ranked game, medal stars "
          f"({mm['games']} pairs)\n  after a loss {mm['after_loss']:+.3f}, after a win {mm['after_win']:+.3f}")

    p = R["personal"]
    print("\n## Is the effect personal? (after a loss minus after a win inside the session, per player)\n")
    print(f"players with 30+ games after a loss and after a win: {p['players']}; mean index "
          f"{100 * p['mean_index']:+.2f} points")
    for kind in ("player", "session"):
        q = p[kind]
        vn, rn = np.array(q["var_null"]), np.array(q["r_null"])
        spread = np.sqrt(max(q["var"] - vn.mean(), 0))
        print(f"vs {kind}: expected index {100 * q['mean_expected']:+.2f}; variance of the excess "
              f"{1e4 * q['var']:.1f} against {1e4 * vn.mean():.1f} ±{1e4 * vn.std():.1f} shuffled (points^2), "
              f"so personal effects spread ~{100 * spread:.1f} points SD; the excess in the two halves "
              f"({p['players_halves']} players): r = {q['r']:+.3f}, shuffled {rn.mean():+.3f} ±{rn.std():.3f}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
