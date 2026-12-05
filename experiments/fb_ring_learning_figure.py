"""Learning curves of the fb_ring_learning.py runs (the paper's training rule on the ring) and the data of the guide's training widget.
Writes reports/fb-ring-learning.{png,svg}: the share of (goal, start) pairs on a shortest route, and the share of the centered B in the first harmonic pair,
against gradient steps, for every run, under the addresses of the two widget runs drawn in their plane at a few steps. Writes reports/fb-ring-learning.json: a summary per run, and for the widget runs the snapshots of B, F (int8, one scale
per snapshot, base64) and the policies, with a drawing plane per snapshot: the leading principal plane of the centered B, turned to follow the previous snapshot
(Procrustes) and, at the last snapshot, so that site 0 is on top and the site numbers run clockwise, as on the drawn ring.
Usage: python fb_ring_learning_figure.py <directory with ring_learning_*.json/npz> [more directories; a run in a later one replaces one of the same name]
"""
import base64, json, sys
import numpy as np, matplotlib.pyplot as plt
from pathlib import Path
from fb_ring_learning import BEST, K, NXT, plane
from fb_ring_toy import GAMMA, frac_optimal, practice, site_successor

OUT = Path(__file__).resolve().parents[1] / "reports"; WIDGET = {"fresh": "d3_tau50_random_warmup0_seed0", "alias": "d3_tau50_alias_warmup5000_seed0"}
WIDGET_STEPS = [0, 500, 1_000, 2_000, 5_000, 10_000, 20_000, 40_000, 60_000, 80_000, 100_000, 125_000, 150_000, 200_000, 300_000, 400_000]; FILM_STEPS = [0, 1_000, 10_000, 60_000, 100_000, 150_000, 300_000]


def label(r): return f"d = {r['d']}, " + ("greedy target" if r["tau"] == 0 else f"temperature {r['tau']:g}") + (", aliased start" if r["init"] == "alias" else ", fresh start") + (f", seed {r['seed']}" if r["seed"] else "")


def b64(x):
    """int8 with one scale per snapshot (first axis), base64-encoded."""
    scale = np.abs(x).reshape(len(x), -1).max(1) / 127; return base64.b64encode(np.round(x / scale.reshape(-1, *[1] * (x.ndim - 1))).astype("i1").tobytes()).decode(), scale.tolist()


def first(steps, values, test): return next((int(s) for s, v in zip(steps, values) if test(v)), None)


def stays(steps, values, test):
    """First step from which every later evaluation passes the test."""
    bad = [s for s, v in zip(steps, values) if not test(v)]; nxt = next((s for s in steps if s > bad[-1]), None) if bad else steps[0]; return None if nxt is None else int(nxt)


def efold(steps, values, warmup):
    """Steps per e-fold of the first-harmonic share while it grows from 1e-4 to 0.1 (escape from the aliased map)."""
    pts = [(s, np.log(v)) for s, v in zip(steps, values) if s > warmup and 1e-4 < v < 0.1]; return float(1 / np.polyfit(*zip(*pts), 1)[0]) if len(pts) >= 3 else None


def pc1(B):
    """Share of the centered variance of B along its leading principal axis (1 for addresses on a line)."""
    sv = np.linalg.svd(B - B.mean(0), compute_uv=False) ** 2; return float(sv[0] / sv.sum())


def exact_optimal(B):
    """Share of (goal, start) pairs on a shortest route when F is computed exactly (Bellman sweeps, fb_ring_toy.practice) for the trained B, code B(g) / K."""
    return float(np.mean([frac_optimal(practice(B, B[g] / K, NXT, 300)[0][-1], np.eye(K)[g], BEST[g], NXT) for g in range(K)]))


def itineraries(B, F, pi, tau):
    """Compare the learned itineraries F(s, pi_g(s), z_g) of the last snapshot with two exact ones on the same addresses, B(s) + gamma (M B)(s+) after the chosen
    move: M of the uniform random walker, and M of the greedy policy that is followed. Returns the mean cosine with each, and the largest weight the target's soft
    argmax gives a move (median over goal and start), computed on the walker's values (where F is the walker's, those are its values), and how much F depends on
    the code at a fixed start and move (root-mean-square deviation from the mean over the goals that take that move, relative to the root-mean-square F)."""
    walker = np.linalg.inv(np.eye(K) - GAMMA * np.eye(K)[NXT].mean(1))                                    # (1 - gamma P)^-1, P the walker's transitions
    nxt = NXT[np.arange(K)[None], pi]; Fw = B[None] + GAMMA * (walker @ B)[nxt]; Fg = np.stack([B + GAMMA * (site_successor(pi[g], NXT) @ B)[nxt[g]] for g in range(K)])
    cos = lambda X: float(np.mean((F * X).sum(-1) / np.linalg.norm(F, axis=-1) / np.linalg.norm(X, axis=-1)))
    spread = [(G - G.mean(0), G) for s in range(K) for a in range(3) if len(G := F[pi[:, s] == a, s]) > 1]   # F(s, a, z_g) over the goals g that take a at s
    z = B / np.sqrt(1 + (B ** 2).sum(1, keepdims=True) / B.shape[1]); q = np.einsum("sad,gd->gsa", B[:, None] + GAMMA * (walker @ B)[NXT], z)
    w = np.exp((q - q.max(-1, keepdims=True)) / tau) if tau > 0 else None
    return dict(cos_walker=cos(Fw), cos_greedy=cos(Fg), code_dependence=float(np.sqrt(sum((d ** 2).sum() for d, _ in spread) / sum((G ** 2).sum() for _, G in spread))), target_max_weight=float(np.median((w / w.sum(-1, keepdims=True)).max(-1))) if tau > 0 else 1.0)


def planes(Bs):
    """Drawing plane (d x 2) per snapshot, oriented as described above."""
    Us = [plane(B)[1] for B in Bs]; P = Bs[-1] @ Us[-1]; P = P - P.mean(0); a = np.angle(P[:, 1] + 1j * P[:, 0])          # angle from the top, clockwise
    flip = np.diag([1, 1]) if np.angle(np.exp(1j * (a[1] - a[0]))) > 0 else np.diag([-1, 1]); P = P @ flip; a0 = np.angle(P[0, 1] + 1j * P[0, 0])
    rot = np.array([[np.cos(a0), np.sin(a0)], [-np.sin(a0), np.cos(a0)]]); Us[-1] = Us[-1] @ flip @ rot; assert abs(np.angle((Bs[-1] - Bs[-1].mean(0)) @ Us[-1] @ [1j, 1])[0]) < 1e-6
    for i in range(len(Bs) - 2, -1, -1):
        W, _, Vt = np.linalg.svd((Bs[i] @ Us[i]).T @ (Bs[i + 1] @ Us[i + 1])); Us[i] = Us[i] @ W @ Vt
    return np.stack(Us)


def main():
    runs = {}
    for path in (p for root in sys.argv[1:] for p in sorted(Path(root).glob("ring_learning_*.json"))): r = json.loads(path.read_text()); runs[path.stem.removeprefix("ring_learning_")] = r | dict(npz=dict(np.load(path.with_suffix(".npz"))))
    shown = sorted((n for n, r in runs.items() if r["d"] == 3 or (r["init"] == "random" and r["tau"] == 50)), key=lambda n: (runs[n]["d"], runs[n]["init"] != "random", runs[n]["tau"] == 0, -runs[n]["tau"], runs[n]["seed"]))
    taus = sorted({r["tau"] for r in runs.values()}, key=lambda t: (t == 0, -t)); tau_color = dict(zip(taus, plt.cm.viridis(np.linspace(0.9, 0, len(taus)))))   # soft (yellow) to hard (purple)
    fig = plt.figure(figsize=2 * plt.figaspect(0.72), layout="constrained"); grid = fig.add_gridspec(3, 2 * len(FILM_STEPS), height_ratios=[1, 1, 2.2]); summary = {}
    axes = [fig.add_subplot(grid[2, :len(FILM_STEPS)]), fig.add_subplot(grid[2, len(FILM_STEPS):])]
    for row, (key, name) in enumerate(WIDGET.items()):                                                    # the addresses in their drawing plane, at a few steps
        z = runs[name]["npz"]; keep = [i for i, s in enumerate(z["steps"]) if s in FILM_STEPS]; U = planes(z["B"][keep]); colors = plt.cm.hsv(np.arange(K) / K)
        for j, (i, Ui) in enumerate(zip(keep, U)):
            ax = fig.add_subplot(grid[row, 2 * j:2 * j + 2]); P = z["B"][i] @ Ui; ax.plot(*np.vstack([P, P[:1]]).T, color="0.75", zorder=1); ax.scatter(*P.T, c=colors, zorder=2)
            ax.set(aspect="equal", xticks=[], yticks=[], title=f"{int(z['steps'][i]):,}" + (" steps" if j == 0 else "")); ax.set_ylabel(("fresh start" if key == "fresh" else "aliased start") if j == 0 else "")
    for name in shown:
        r = runs[name]; h = r["history"]; steps = np.array([e["step"] for e in h]); style = dict(color="0.6" if r["d"] == 2 else tau_color[r["tau"]], label=label(r), ls="--" if r["init"] == "alias" else ":" if r["d"] == 2 else "-." if r["seed"] else "-")
        for ax, key in zip(axes, ("optimal", "first_harmonic")): ax.plot(np.maximum(steps, 100), [e[key] for e in h], **style)
    for name, r in runs.items():
        h = r["history"]; steps = [e["step"] for e in h]; last = h[-4:]; snap = r["npz"]
        summary[name] = dict(d=r["d"], tau=r["tau"], init=r["init"], warmup=r["warmup"], seed=r["seed"], steps=r["steps"], optimal=float(np.mean([e["optimal"] for e in last])), first_harmonic=float(np.mean([e["first_harmonic"] for e in last])),
                             winding=last[-1]["winding"], start_winding=h[0]["winding"], optimal_50_from=first(steps, [e["optimal"] for e in h], lambda v: v >= 0.5), optimal_90_from=first(steps, [e["optimal"] for e in h], lambda v: v >= 0.9),
                             harmonic_50_from=first(steps, [e["first_harmonic"] for e in h], lambda v: v >= 0.5), harmonic_90_from=first(steps, [e["first_harmonic"] for e in h], lambda v: v >= 0.9),
                             winding_1_from=stays(steps, [e["winding"] for e in h], lambda v: abs(v) == 1), optimal_at={s: e["optimal"] for s, e in zip(steps, h) if s in (50_000, 100_000, 150_000, 200_000, 300_000, 400_000)},
                             harmonic_at={s: e["first_harmonic"] for s, e in zip(steps, h) if s in (50_000, 100_000, 150_000, 200_000, 300_000, 400_000)},
                             efold=efold(steps, [e["first_harmonic"] for e in h], r["warmup"]) if r["init"] == "alias" else None,
                             best_optimal=max(e["optimal"] for e in h), mean_norm=float(np.linalg.norm(snap["B"][-1].mean(0))), pc1_share=pc1(snap["B"][-1]),
                             exact_F_at={int(s): exact_optimal(snap["B"][i]) for i, s in enumerate(snap["steps"]) if s in (50_000, 100_000, 150_000, 300_000)},
                             **itineraries(snap["B"][-1], snap["F"][-1], snap["pi"][-1], r["tau"]))
        print(name, json.dumps(summary[name]))
    for ax, title in zip(axes, ("shortest routes, share of (goal, start) pairs", "share of the centered B in the first harmonic pair")): ax.set(xlabel="gradient steps (step 0 drawn at 100)", title=title, xscale="log", ylim=(-0.02, 1.02))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3); fig.savefig(OUT / "fb-ring-learning.svg"); fig.savefig(OUT / "fb-ring-learning.png", dpi=150); print(OUT / "fb-ring-learning.png")
    widget = {}
    for key, name in WIDGET.items():
        r, z = runs[name], runs[name]["npz"]; keep = [i for i, s in enumerate(z["steps"]) if s in WIDGET_STEPS]; B, F, pi = z["B"][keep], z["F"][keep], z["pi"][keep]; Bq, Bs = b64(B); Fq, Fs = b64(F); U = planes(B); h = r["history"]
        widget[key] = dict(steps=[int(s) for s in z["steps"][keep]], d=int(B.shape[-1]), B=Bq, Bs=Bs, F=Fq, Fs=Fs, U=np.round(U, 5).tolist(), pi="".join(map(str, pi.ravel())), optimal=z["optimal"][keep].tolist(), winding=[int(w) for w in z["winding"][keep]],
                           Bmax=float(np.abs(np.einsum("ksd,kde->kse", B, U)).max()), Fmax=float(np.abs(np.einsum("kgsd,kde->kgse", F, U)).max()),
                           curve=dict(step=[e["step"] for e in h], optimal=[round(e["optimal"], 3) for e in h], harmonic=[round(e["first_harmonic"], 3) for e in h]))
        assert widget[key]["steps"][-1] == r["steps"] and len(keep) >= 10
    sites = int(z["B"].shape[1]); (OUT / "fb-ring-learning.json").write_text(json.dumps(dict(sites=sites, gamma=r["gamma"], runs=summary, widget=widget)))
    print(OUT / "fb-ring-learning.json", f"{(OUT / 'fb-ring-learning.json').stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__": main()
