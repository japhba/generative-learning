"""Build the reading guide to Touati & Ollivier 2021 (forward-backward representations, arXiv 2103.07945) from experiments/fb_guide_page.html: fill in the numbers of
fb_ring_toy.py, fb_ring_learning_figure.py, fb_maze_toy.py and fb_learned_figure.py (reports/fb-ring-toy.json, reports/fb-ring-learning.json, reports/fb-maze-toy.json,
reports/fb-learned.json) and the data of the training widget, check the claims of the text against
them, typeset every \\(...\\) and \\[...\\] with KaTeX at build time, inline KaTeX's stylesheet and fonts, and copy the figures next to the page.
Usage: python fb_guide_page.py <out directory>   (tex/notes for the OverLyX article, served at http://127.0.0.1:8095/practice-docs/notes/fb_guide.html)
"""
from datetime import datetime
import json, re, shutil, sys
from pathlib import Path
from zoneinfo import ZoneInfo

from report_katex import stylesheet, typeset

ROOT = Path(__file__).resolve().parents[1]; FIGURES = ("fb-ring-toy", "fb-ring-learning", "fb-maze-reader", "fb-maze-goal", "fb-maze-dim", "fb-maze-rewards", "fb-learned"); SMALL, LARGE, TABLE_DIMS = 16, 64, (16, 32, 48, 64, 80, 103)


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

    # the paper's training rule on the ring: widget data and numbers
    rl = json.loads((ROOT / "reports/fb-ring-learning.json").read_text()); R = rl["runs"]; fresh, alias, t200, d2 = (R[k] for k in ("d3_tau50_random_warmup0_seed0", "d3_tau50_alias_warmup5000_seed0", "d3_tau200_random_warmup0_seed0", "d2_tau50_random_warmup0_seed0"))
    greedy, s1 = R["d3_tau0_random_warmup0_seed0"], R["d3_tau50_random_warmup0_seed1"]; at = lambda r, s: r["optimal_at"][str(s)]; c = lambda x: f"{x:,}"
    n |= dict(ring_learning_data=json.dumps(dict(K=rl["sites"], gamma=rl["gamma"], runs=rl["widget"]), separators=(",", ":")), rl_steps=c(fresh["steps"]), rl_d2=pct(d2["optimal"]), rl_wind_from=c(fresh["winding_1_from"]),
              rl_h50=c(fresh["harmonic_50_from"]), rl_h90=c(fresh["harmonic_90_from"]), rl_opt_100k=pct(at(fresh, 100_000)), rl_opt_150k=pct(at(fresh, 150_000)), rl_opt_200k=pct(at(fresh, 200_000)), rl_t200_200k=pct(at(t200, 200_000)),
              rl_warmup=c(alias["warmup"]), rl_alias_efold=c(int(round(alias["efold"], -3))), rl_alias_escape=c(alias["winding_1_from"]), rl_alias_final=pct(alias["optimal"]), rl_alias_steps=c(alias["steps"]), rl_h100k=pct(fresh["harmonic_at"]["100000"]), rl_opt90_from=c(fresh["optimal_90_from"]), rl_greedy_final=pct(greedy["optimal"]), rl_greedy_exact=pct(greedy["exact_F_at"][str(greedy["steps"])]), rl_s1_opt90=c(s1["optimal_90_from"]), rl_s1_h100k=pct(R["d3_tau50_random_warmup0_seed1"]["harmonic_at"]["100000"]),
              rl_wmax=f"{fresh['target_max_weight']:.2f}", rl_cos_walker=f"{fresh['cos_walker']:.3f}", rl_cos_greedy=f"{fresh['cos_greedy']:.2f}", rl_greedy_cos=f"{greedy['cos_greedy']:.2f}")
    soft = [R[f"d3_tau{t}_random_warmup0_seed0"] for t in (200, 50, 15, 5)]; t1 = R["d3_tau1_random_warmup0_seed0"]; dep = [r["code_dependence"] for r in soft + [t1, greedy]]
    n |= dict(rl_codedep=", ".join(pct(x) for x in dep[:-1]) + " and " + pct(dep[-1]), rl_soft_opt90_min=c(min(r["optimal_90_from"] for r in soft)), rl_soft_opt90_max=c(max(r["optimal_90_from"] for r in soft)),
              rl_t1_best=pct(t1["best_optimal"]), rl_t1_final=pct(t1["optimal"]), rl_t1_exact=pct(t1["exact_F_at"][str(t1["steps"])]))
    assert all(r["optimal"] == 1 and r["first_harmonic"] > 0.99 for r in soft) and all(a < b for a, b in zip(dep, dep[1:])) and t1["first_harmonic"] > 0.99 and t1["optimal"] < 0.8 < t1["best_optimal"] and t1["exact_F_at"][str(t1["steps"])] > 0.9
    assert max(r["optimal_90_from"] for r in soft) - min(r["optimal_90_from"] for r in soft) <= s1["optimal_90_from"] - fresh["optimal_90_from"]                         # temperature spread within seed spread
    assert fresh["target_max_weight"] < 0.4 and fresh["cos_walker"] > 0.99 and fresh["cos_greedy"] < 0.8 and greedy["cos_greedy"] > 0.95 > 0.8 > greedy["cos_walker"]   # soft target = walker; hard target = own greedy policy
    assert d2["steps"] >= 60_000 and d2["optimal"] < 0.1 and d2["pc1_share"] > 0.99 and abs(d2["mean_norm"] - 1) < 0.05                                       # d = 2: the constant and one harmonic, a line
    assert fresh["d"] == 3 and abs(fresh["mean_norm"] - 1) < 0.05 and fresh["first_harmonic"] > 0.99 and fresh["optimal"] == 1 and at(fresh, 100_000) < 0.2 and fresh["exact_F_at"]["100000"] < 0.2   # constant kept; policies late; exact F no better
    assert fresh["harmonic_50_from"] < fresh["harmonic_90_from"] < 100_000 <= fresh["optimal_90_from"] <= 200_000 and abs(at(t200, 200_000) - at(fresh, 200_000)) < 0.1
    assert greedy["steps"] == fresh["steps"] and greedy["first_harmonic"] > 0.99 and greedy["optimal"] < 0.3 and greedy["exact_F_at"][str(greedy["steps"])] == 1 and s1["optimal_90_from"] > fresh["optimal_90_from"] and s1["harmonic_at"]["100000"] < fresh["harmonic_at"]["100000"]
    assert alias["start_winding"] in (3, -3) and alias["first_harmonic"] > 0.99 and alias["winding_1_from"] > 50_000 and alias["optimal"] > 0.9

    html = (ROOT / "experiments/fb_guide_page.html").read_text(); keys = sorted(set(re.findall(r"\{\{(\w+)\}\}", html))); assert not set(keys) - set(n), set(keys) - set(n)
    for key in keys: html = html.replace("{{" + key + "}}", str(n[key]))
    head, rest = html.split("<main>", 1); body, tail = rest.split("</main>", 1); body = typeset(body); html = head.replace("/*__KATEX_CSS__*/", stylesheet()) + "<main>" + body + "</main>" + tail
    assert "\\(" not in re.sub(r"<annotation.*?</annotation>", "", body, flags=re.S) and not re.search(r"\{\{\w+\}\}", html) and "katex-error" not in html
    (out / "figures").mkdir(parents=True, exist_ok=True)
    for name in FIGURES: shutil.copyfile(ROOT / "reports" / f"{name}.svg", out / "figures" / f"{name}.svg")
    (out / "fb_guide.html").write_text(html); print(out / "fb_guide.html"); print(f"{len(html) / 1e6:.2f} MB"); print({k: v for k, v in n.items() if not k.endswith("_rows") and k != "ring_learning_data"})


if __name__ == "__main__": main()
