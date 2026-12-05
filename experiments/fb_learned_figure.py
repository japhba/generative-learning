"""Learning curves and summary of the fb_learned.py runs in the four-room maze (the paper's training rule with networks), next to the hand-set reader of fb_maze_toy.py
at the same code dimension. Writes reports/fb-learned.{png,svg} and reports/fb-learned.json. The ring runs are left out: the paper's temperature of 200 is about four
times softer there relative to the differences between actions, so the policies trained on were close to uniform (see fb_learned.py).
Usage: python fb_learned_figure.py <directory with learned_*.json>
"""
import json, sys
import numpy as np, matplotlib.pyplot as plt
from pathlib import Path
from fb_maze_toy import OUT, distances, four_rooms, goal_scores, modes, practice


def fixed_reader(nxt, d):
    """Share of starts that end on the goal, over all goals, when B is the d smoothest non-constant modes of the walker and F is exact."""
    n = len(nxt); B = modes(nxt)[0][:, :d]; D = distances(nxt); return float(np.mean([goal_scores(pi, g, nxt, D)[1] for g, pi in enumerate(practice(B, B / n, nxt))]))


def main():
    runs = sorted((json.loads(p.read_text()) for p in Path(sys.argv[1]).glob("learned_maze_*.json")), key=lambda r: r["d"]); nxt = four_rooms()[2]
    fig, axes = plt.subplots(1, 3, figsize=plt.figaspect(0.33), layout="constrained"); summary = []
    for k, r in enumerate(runs):
        h = r["history"]; steps = [e["step"] for e in h]; style = dict(color=f"C{k}", marker="o", label=f"d = {r['d']}")
        for ax, key in zip(axes, ("loss", "on_goal", "span_in_smooth")): ax.plot(steps, [e[key] for e in h], **style)
        last = np.mean([[e[key] for key in ("on_goal", "quality", "span_in_smooth")] for e in h[-3:]], 0)                                                 # average of the last three evaluations
        summary.append(dict(world=r["world"], d=r["d"], steps=r["steps"], on_goal=last[0], quality=last[1], span_in_smooth=last[2], span_chance=r["d"] / r["n"], fixed_on_goal=fixed_reader(nxt, r["d"]),
                            fixed_on_goal_one_less=fixed_reader(nxt, r["d"] - 1), best_on_goal=max(e["on_goal"] for e in h), seconds=h[-1]["seconds"]))
    for ax, title in zip(axes, ("training loss", "starts that end on the goal", "span of B inside the d smoothest modes")): ax.set(xlabel="gradient steps", title=title, xscale="log")
    axes[0].set_yscale("symlog"); axes[1].legend(); fig.savefig(OUT / "fb-learned.svg"); fig.savefig(OUT / "fb-learned.png", dpi=150); print(OUT / "fb-learned.png")
    (OUT / "fb-learned.json").write_text(json.dumps(dict(runs=summary), indent=1)); print(json.dumps(summary, indent=1))


if __name__ == "__main__": main()
