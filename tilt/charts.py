"""The two charts of the article on tilt (article.ru.md), as SVG in tilt/charts/.

    uv run python tilt/charts.py

Reads results/results.json (analyze.py writes it) through report.py's contrast(). On the site the page draws the
SVG in its own colours and fonts; the files here carry a STYLE of their own, light and dark, to read on GitHub.
Horizontal bars, so that the names of the rows read on a phone too; the number at the end of every bar, since no
table stands beside the chart.
"""
from __future__ import annotations

from math import ceil, floor
from pathlib import Path
from xml.sax.saxutils import escape

from report import C, GAPS, R, contrast

OUT = Path(__file__).resolve().parent / "charts"
STYLE = """<style>
text { font: 13px system-ui, sans-serif; fill: #24292f; }
.muted { fill: #57606a; }
.grid { stroke: #d0d7de; stroke-width: 1; }
.base { stroke: #8c959f; stroke-width: 1; }
.loss { fill: #c04430; } .win { fill: #70b23e; } .none { fill: #8c959f; }
@media (prefers-color-scheme: dark) {
  text { fill: #e6edf3; } .muted { fill: #9198a1; } .grid { stroke: #3d444d; } .base { stroke: #9198a1; }
}
</style>"""
W = 400            # the viewBox's width; the page shows it at most 500 px wide
LABEL_X = 100      # the right edge of the names of the rows
X0, X1 = 110, 396  # the plot
ROW, BAR = 26, 14  # the height of a row and the thickness of a bar
ROOM = 52          # the room for a value beyond the end of the longest bar
TICK_ROOM = 16     # half the width of a tick's label: a tick closer to the plot's edge is left out
RADIUS = 4


def num(v: float, digits: int = 1) -> str:
    return f"{v:.{digits}f}".replace(".", ",").replace("-", "−")


def games(n: int) -> str:
    word = "игра" if n % 10 == 1 and n % 100 != 11 else (
        "игры" if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14 else "игр")
    return f"{n:,}".replace(",", " ") + f" {word}"


def bar(base: float, end: float, top: float, cls: str) -> str:
    """A bar from the baseline to its end, square at the baseline, rounded at the end."""
    r = min(RADIUS, abs(end - base))
    s = 1 if end >= base else -1
    e, b = end, top + BAR
    return (f'<path class="{cls}" d="M{base:.1f},{top:.1f} H{e - s * r:.1f} Q{e:.1f},{top:.1f} {e:.1f},{top + r:.1f} '
            f'V{b - r:.1f} Q{e:.1f},{b:.1f} {e - s * r:.1f},{b:.1f} H{base:.1f} Z"/>')


def scale(lo: float, hi: float) -> tuple[float, float]:
    """Points per pixel and the x of zero, so that the longest bar each way leaves ROOM for its value."""
    s = (X1 - X0 - (ROOM if lo < 0 else 0) - (ROOM if hi > 0 else 0)) / (hi - lo)
    return s, X0 + (ROOM if lo < 0 else 0) - lo * s


def svg(rows: list[dict], *, label: str, top: int, ticks: list[tuple[float, str]], zero: float, s: float,
        head: str = "", axis_note: str = "") -> str:
    """rows: {name, value (points from zero), text (the value as shown), cls, title}."""
    height = top + len(rows) * ROW + 34
    bottom = top + len(rows) * ROW
    parts = [f'<svg viewBox="0 0 {W} {height}" role="img" aria-label="{escape(label, {chr(34): "&quot;"})}">', head]
    for value, text in ticks:
        x = zero + value * s
        if not X0 + TICK_ROOM <= x <= X1 - TICK_ROOM and value != 0:
            continue
        parts.append(f'<line class="{"base" if value == 0 else "grid"}" x1="{x:.1f}" x2="{x:.1f}" '
                     f'y1="{top - 4}" y2="{bottom + 2}"/>')
        parts.append(f'<text class="muted" x="{x:.1f}" y="{bottom + 20}" text-anchor="middle">{text}</text>')
    if axis_note:
        parts.append(f'<text class="muted" x="{X1}" y="{bottom + 20}" text-anchor="end">{axis_note}</text>')
    for i, row in enumerate(rows):
        y = top + i * ROW + (ROW - BAR) / 2
        mid = y + BAR / 2 + 5
        end = zero + row["value"] * s
        parts.append(f'<g><title>{escape(row["title"])}</title>')
        parts.append(f'<text x="{LABEL_X}" y="{mid:.1f}" text-anchor="end">{escape(row["name"])}</text>')
        if row["cls"] == "none":
            parts.append(f'<circle class="none" cx="{zero:.1f}" cy="{y + BAR / 2:.1f}" r="4"/>')
            end = zero + 4
        else:
            parts.append(bar(zero, end, y, row["cls"]))
        right = end >= zero
        parts.append(f'<text x="{end + (6 if right else -6):.1f}" y="{mid:.1f}" '
                     f'text-anchor="{"start" if right else "end"}">{row["text"]}</text></g>')
    parts.append("</svg>")
    return "\n".join(p for p in parts if p) + "\n"


def streaks() -> str:
    names = {-5: "5+ поражений", -4: "4 поражения", -3: "3 поражения", -2: "2 поражения", -1: "1 поражение",
             0: "первая игра", 1: "1 победа", 2: "2 победы", 3: "3 победы", 4: "4 победы", 5: "5+ побед"}
    rows = []
    for k in range(-C, C + 1):
        i = k + C
        v = contrast("streak_session", {i: 1})[0]
        shown = num(50 + v) + "%"
        rows.append({"name": names[k], "value": 0.0 if k == 0 else v, "text": shown,
                     "cls": "none" if k == 0 else "loss" if k < 0 else "win",
                     "title": f"{'первая игра сессии' if k == 0 else names[k] + ' перед игрой'}: {shown}, "
                              f"{games(R['streak_session']['n'][i])}"})
    values = [r["value"] for r in rows]
    s, zero = scale(min(values), max(values))
    lo, hi = (X0 - zero) / s, (X1 - zero) / s
    ticks = [(t, f"{50 + t}%") for t in range(2 * ceil(lo / 2), 2 * floor(hi / 2) + 1, 2)]
    legend = (f'<rect class="loss" x="{LABEL_X + 10}" y="4" width="12" height="12" rx="2"/>'
              f'<text x="{LABEL_X + 28}" y="15">после поражений</text>'
              f'<rect class="win" x="{LABEL_X + 160}" y="4" width="12" height="12" rx="2"/>'
              f'<text x="{LABEL_X + 178}" y="15">после побед</text>')
    label = "Винрейт игры в зависимости от серии перед ней в той же сессии: " + "; ".join(
        f"{r['name']} — {r['text']}" for r in rows)
    return svg(rows, label=label, top=34, ticks=ticks, zero=zero, s=s, head=legend)


def pause() -> str:
    names = ["до 10 мин", "10–20 мин", "20–30 мин", "30–60 мин", "1–3 ч", "3–12 ч", "12–36 ч", "больше 36 ч"]
    assert len(GAPS) == len(names), GAPS
    rows = []
    for b, name in enumerate(names):
        lo_i, wi_i = 2 * b, 2 * b + 1
        gap = -contrast("gap_prev", {lo_i: 1, wi_i: -1})[0]  # how much lower after a loss than after a win
        n = R["gap_prev"]["n"][lo_i] + R["gap_prev"]["n"][wi_i]
        rows.append({"name": name, "value": gap, "text": num(gap), "cls": "loss",
                     "title": f"Пауза {name}: после поражения винрейт ниже, чем после победы, на {num(gap)} пункта; "
                              f"{games(n)}"})
    values = [r["value"] for r in rows]
    s, zero = scale(min(0.0, *values), max(values))
    hi = (X1 - zero) / s
    ticks = [(float(t), str(t)) for t in range(0, floor(hi) + 1)]
    label = "На сколько пунктов винрейт после поражения ниже, чем после победы, по паузе перед игрой: " + "; ".join(
        f"{r['name']} — {r['text']}" for r in rows)
    return svg(rows, label=label, top=8, ticks=ticks, zero=zero, s=s, axis_note="пункта")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, text in (("tilt-streaks", streaks()), ("tilt-pause", pause())):
        text = text.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ', 1).replace(">\n", ">\n" + STYLE + "\n", 1)
        (OUT / f"{name}.svg").write_text(text, encoding="utf-8")
        print(f"wrote {OUT / name}.svg")


if __name__ == "__main__":
    main()
