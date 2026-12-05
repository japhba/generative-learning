"""Build the reading guide to Touati & Ollivier 2021 (forward-backward representations, arXiv 2103.07945) from experiments/fb_guide_page.html: fill in the numbers of
fb_ring_toy.py, fb_maze_toy.py and fb_learned_figure.py (reports/fb-ring-toy.json, reports/fb-maze-toy.json, reports/fb-learned.json), check the claims of the text against
them, typeset every \\(...\\) and \\[...\\] with KaTeX at build time, inline KaTeX's stylesheet and fonts, and copy the figures next to the page.
Usage: python fb_guide_page.py <out directory>   (tex/notes for the OverLyX article, served at http://127.0.0.1:8095/practice-docs/notes/fb_guide.html)
"""
from datetime import datetime
import json, re, shutil, sys
from pathlib import Path
from zoneinfo import ZoneInfo

from report_katex import stylesheet, typeset

ROOT = Path(__file__).resolve().parents[1]; FIGURES = ("fb-ring-toy", "fb-maze-reader", "fb-maze-goal", "fb-maze-dim", "fb-maze-rewards", "fb-learned"); SMALL, LARGE, TABLE_DIMS = 16, 64, (16, 32, 48, 64, 80, 103)


def pct(x): return f"{100 * x:.0f}%"


def row(label, cells): return f"<tr><td>{label}</td>" + "".join(f'<td class="num">{c}</td>' for c in cells) + "</tr>"


def from_on(curve, dims): return min(d for d in dims if all(curve[k] == 1 for k, e in enumerate(dims) if e >= d))


def main():
    out = Path(sys.argv[1]); ring, maze, learned = (json.loads((ROOT / "reports" / f"fb-{k}.json").read_text()) for k in ("ring-toy", "maze-toy", "learned")); dims = maze["dims"]; at = lambda key, d: maze[key][dims.index(d)]
    ex, rw, two_ring = maze["example"], maze["rewards"], ring["nearer of two goals"]; eig = maze["successor_eigenvalues"]; avoid, door, door_small = rw[f"goal and a cell to avoid, d = {LARGE}"], rw[f"goal and a closed door, d = {maze['cells'] - 1}"], rw[f"closed door, d = {LARGE}"]
    n = dict(built=datetime.now(ZoneInfo("Europe/London")).strftime("%-d %B %Y, %H:%M %Z"), ring_sites=ring["sites"], gamma=ring["gamma"], ring_learner_steps=f"{ring['learner_steps']:.1f}", ring_walker_steps=f"{ring['walker_steps']:.0f}",
             ring_sweeps_small=ring["first_sweep_all_optimal"]["2"], ring_sweeps_full=ring["first_sweep_all_optimal"][str(ring["sites"])], ring_two_small=pct(two_ring["2"]), ring_two_full_from=from_on(list(two_ring.values()), [int(d) for d in two_ring]),
             maze_cells=maze["cells"], maze_modes=maze["cells"] - 1, maze_longest=maze["longest_route"], eig_room=f"{min(eig[1:4]):.1f} to {max(eig[1:4]):.1f}", eig_next=f"{eig[4]:.1f}", d_small=SMALL, d_large=LARGE, on_small=pct(at("on_goal", SMALL)),
             next_small=pct(at("next_to_goal", SMALL)), on_full_from=from_on(maze["on_goal"], dims), two_large=pct(at("two_goals", LARGE)), ex_small_steps=ex[str(SMALL)]["steps"], ex_large_steps=ex[str(LARGE)]["steps"], avoid_steps=avoid["steps"],
             avoid_shortest=avoid["shortest"], door_steps=door["steps"], door_shortest=door["shortest"], dim_head="".join(f'<th class="num">{d}</th>' for d in TABLE_DIMS),
             dim_rows="\n".join(row(label, [pct(at(key, d)) for d in TABLE_DIMS]) for label, key in (("One goal: ends on the goal", "on_goal"), ("One goal: ends next to the goal", "next_to_goal"), ("Nearer of two goals: best policy", "two_goals"))))
    assert maze["gamma"] == ring["gamma"] and all(v == 1 for v in ring["one goal"].values()) and ex[str(SMALL)]["end_to_goal"] == 1 and ex[str(SMALL)]["seen_peak"] == ex[str(SMALL)]["end"] and ex[str(LARGE)]["end_to_goal"] == 0 and ex[str(LARGE)]["steps"] == ex["distance"]
    assert at("on_goal", LARGE) == 1 and at("next_to_goal", SMALL) > 0.4 and at("two_goals", dims[-1]) == 1 > at("two_goals", dims[-2]) and dims[-1] == maze["cells"] - 1 and eig[3] > 1.5 * eig[4] and rw[f"nearer of two goals, d = {LARGE}"]["best_policy"] == 1
    assert avoid["reaches_goal"] and avoid["avoids"] and avoid["best_policy"] == 1 and door["reaches_goal"] and door["avoids"] and door["steps"] > door["shortest"] and not door_small["reaches_goal"]

    # the paper's training rule, run with networks
    L = {r["d"]: r for r in learned["runs"]}; assert set(L) == {SMALL, 32, LARGE} and all(r["span_in_smooth"] > 0.95 > 0.7 > r["span_chance"] and r["on_goal"] < r["fixed_on_goal"] and r["steps"] == 100_000 for r in L.values()) and L[LARGE]["on_goal"] > 3 * L[32]["on_goal"]
    n |= dict(l_steps=f"{L[LARGE]['steps']:,}", l_span_min=pct(min(r["span_in_smooth"] for r in L.values())), l_span_max=pct(max(r["span_in_smooth"] for r in L.values())), l_on_large=pct(L[LARGE]["on_goal"]), on_large=pct(at("on_goal", LARGE)),
              learned_rows="\n".join(row(d, [pct(r["span_in_smooth"]), pct(r["span_chance"]), pct(r["on_goal"]), pct(r["fixed_on_goal"])]) for d, r in sorted(L.items())))

    html = (ROOT / "experiments/fb_guide_page.html").read_text(); keys = sorted(set(re.findall(r"\{\{(\w+)\}\}", html))); assert not set(keys) - set(n), set(keys) - set(n)
    for key in keys: html = html.replace("{{" + key + "}}", str(n[key]))
    head, rest = html.split("<main>", 1); body, tail = rest.split("</main>", 1); body = typeset(body); html = head.replace("/*__KATEX_CSS__*/", stylesheet()) + "<main>" + body + "</main>" + tail
    assert "\\(" not in re.sub(r"<annotation.*?</annotation>", "", body, flags=re.S) and not re.search(r"\{\{\w+\}\}", html) and "katex-error" not in html
    (out / "figures").mkdir(parents=True, exist_ok=True)
    for name in FIGURES: shutil.copyfile(ROOT / "reports" / f"{name}.svg", out / "figures" / f"{name}.svg")
    (out / "fb_guide.html").write_text(html); print(out / "fb_guide.html"); print(f"{len(html) / 1e6:.2f} MB"); print({k: v for k, v in n.items() if not k.endswith("_rows")})


if __name__ == "__main__": main()
