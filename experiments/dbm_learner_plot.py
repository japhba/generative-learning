"""Figures and tables for dbm_learner.py. Usage: MPLBACKEND=Agg python experiments/dbm_learner_plot.py flow|mix|summary <json> [<json with further arms> ...] [--cell b1,s] [--out reports/...png]. summary prints the tables of DBM_LEARNER_RESULTS.md for a flow or a mix file."""
import argparse, json, pathlib
import numpy as np, matplotlib.pyplot as plt
ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=("flow", "mix", "summary")); ap.add_argument("path", nargs="+"); ap.add_argument("--cell", default=None); ap.add_argument("--out", default=None); A = ap.parse_args()
d = json.load(open(A.path[0])); [d["arms"].update(json.load(open(q))["arms"]) for q in A.path[1:]]; meta = {k: np.array(v) for k, v in d["meta"].items()}; cells = [tuple(c) for c in d["cells"]]; cell = tuple(map(float, A.cell.split(","))) if A.cell else cells[0]
sel = (meta["b1"] == cell[0]) & (meta["s"] == cell[1]); REP = pathlib.Path(__file__).resolve().parents[1] / "reports"
def band(ax, x, Y, **kw): lo, med, hi = np.nanpercentile(Y, [25, 50, 75], axis=1); line, = ax.plot(x, med, **kw); ax.fill_between(x, lo, hi, color=line.get_color(), alpha=0.15, lw=0)

if A.mode == "summary":
    fin = lambda v: np.nan_to_num(np.array(v, dtype=float), nan=np.inf); med = lambda v: f"{np.median(v):.3g}"
    if "one_layer" in d:                                                                                 # flow: one row per cell. stuck = deep weights of the writer below 1e-3 at the end of Watching; solved = KL below 1 % of the best one-layer writer's at the end; worse = KL above the watched one at the end
        one = np.array(d["one_layer"]); W = d["arms"]["watching"][-1]; names = [n for n in d["arms"] if n not in ("watching",)]
        print("cell (b1, s) | kappa | one-layer KL, nats | tree floor, nats | stuck after Watching | watched KL / one-layer | " + " | ".join(f"{n}: solved, median KL / one-layer, worse than watched" for n in names))
        for c in cells:
            k = (meta["b1"] == c[0]) & (meta["s"] == c[1]); n = int(k.sum()); wk = fin(W["kl"])[k]; row = [f"{c[0]:g}, {c[1]:g}", f"{meta['kappa'][k][0]:.2f}", med(one[k]), med(meta["tree_floor"][k]), f"{int((np.array(W['V2'])[k] < 1e-3).sum())}/{n}", med(wk / one[k])]
            for nm in names: e = fin(d["arms"][nm][-1]["kl"])[k]; row.append(f"{int((e < 0.01 * one[k]).sum())}/{n}, {med(e / one[k])}, {int((e > wk).sum())}/{n}")
            print(" | ".join(row))
        Wc = np.array(d["meta"]["curv_means"]); st = np.array(W["V2"]) < 1e-3; print(f"stuck after Watching: {int((st & (Wc < 0)).sum())}/{int((Wc < 0).sum())} worlds with negative curvature at zero deep weights, {int((st & (Wc >= 0)).sum())}/{int((Wc >= 0).sum())} with positive")
        print("deep reading (share of the world's deep posterior means the reader's deep code explains), median over all worlds: " + ", ".join(f"{nm} {np.nanmedian(np.array(d['arms'][nm][-1]['read'], dtype=float)):.2f}" for nm in d["arms"]))
    else:                                                                                                # mix: median KL in nats (and worlds below the count's best teacher-only arm is left to the reader), one block per cell
        for c in cells:
            k = ((meta["b1"] == c[0]) & (meta["s"] == c[1])).nonzero()[0]; print(f"\ncell {c[0]:g}, {c[1]:g} (kappa {meta['kappa'][k][0]:.2f}; tree floor {np.median(meta['tree_floor'][k]):.3g} nats; {len(k)} worlds): median KL(world || writer) in nats at total strings")
            P = [t["samples"] for t in next(iter(d["arms"].values()))["trace"]]; print("arm, own share | " + " | ".join(f"2^{int(np.log2(q))}" for q in P))
            for arm, a in d["arms"].items():
                nf = len(a["fractions"]); K = fin([t["kl"] for t in a["trace"]]).reshape(len(a["trace"]), -1, nf)[:, k]; V = np.array([t["V2"] for t in a["trace"]], dtype=float).reshape(len(a["trace"]), -1, nf)[:, k]
                for j, f in enumerate(a["fractions"]): print(f"{arm}, {f:g} | " + " | ".join(med(K[i, :, j]) for i in range(len(K))) + f" | deep weight norm / world's at the end {np.nanmedian(V[-1, :, j] / meta['W2'][k]):.2f}")
    raise SystemExit

if A.mode == "flow":
    one = np.array(d["one_layer"]); fig, axes = plt.subplots(1, 4, figsize=(19, 5.2), constrained_layout=True)
    def curve(name, key="kl"): tr = d["arms"][name]; x = np.array([t["step"] for t in tr]); Y = np.nan_to_num(np.array([t[key] for t in tr], dtype=float)[:, sel], nan=np.inf); return x, (Y / one[sel][None] if key == "kl" else Y)   # a diverged learner (not finite, or frozen above 20 nats) counts as infinite
    main = (("watch", "C3", "teacher only, reader passes means (Watching goes on)"), ("own", "C0", "+ own strings read back (Practice)"), ("own_reader_frozen", "C2", "Practice, reader frozen"), ("sampled", "C1", "teacher only, reader passes a sample"), ("ws", "C4", "classic wake-sleep"), ("exact", "0.5", "teacher only, exact posterior"))
    for name, c, lab in main:
        x, Y = curve(name); band(axes[0], x[1:], Y[1:], color=c, label=lab); x, Y = curve(name, "V2"); band(axes[1], x[1:], Y[1:] / meta["W2"][sel][None], color=c)
    axes[0].set_ylabel("KL(world || writer) / best one-layer writer"); axes[0].set_title("population loss"); axes[1].set_ylabel("writer's deep weight norm / world's"); axes[1].set_title("deep layer of the writer")
    neg = (("own", "C0", "negatives: own strings"), ("stale", "C5", "negatives: own law frozen at the watched state"), ("twin_frozen", "C6", "negatives: twin frozen at its watched state"), ("twin", "C8", "negatives: twin that practices on its own strings"))
    for name, c, lab in neg: x, Y = curve(name); band(axes[2], x[1:], np.minimum(Y[1:], 1e4), color=c, label=lab if name != "own" else None)
    axes[2].set_ylabel("KL(world || writer) / best one-layer writer"); axes[2].set_title("where the negatives come from")
    for ax in axes[:3]: ax.axhline(1, color="k", lw=0.8, ls="--"); ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("updates after Watching")
    ax = axes[3]; kap = lambda b: meta["kappa"][meta["b1"] == b][0]; b1s = sorted(set(meta["b1"]), key=kap)
    for name, c, lab in (main[0], main[1], main[3], main[5]):
        for sq, ls in ((cell[1], "-"),):
            E = np.nan_to_num(np.array(d["arms"][name][-1]["kl"], dtype=float), nan=np.inf) / one; q = np.array([np.percentile(E[(meta["b1"] == b) & (meta["s"] == sq)], [25, 50, 75]) for b in b1s]); ax.errorbar([kap(b) for b in b1s], q[:, 1], yerr=[q[:, 1] - q[:, 0], q[:, 2] - q[:, 1]], color=c, ls=ls, marker="o", capsize=3)
    ax.axhline(1, color="k", lw=0.8, ls="--"); ax.set_yscale("log"); ax.set_xlabel("uncertainty of the level-1 code, $\\kappa$"); ax.set_ylabel("KL(world || writer) / best one-layer writer, at the end"); ax.set_title(f"end state against $\\kappa$ (deep strength {cell[1]:g})")
    fig.legend(*[sum(z, []) for z in zip(axes[0].get_legend_handles_labels(), axes[2].get_legend_handles_labels())], loc="outside lower center", ncols=5)
    out = A.out or str(REP / "dbm-learner-flow.png")
else:
    arms = d["arms"]; fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), constrained_layout=True); P = np.array([t["samples"] for t in arms["means"]["trace"]]); nw = int(sel.sum())
    def grid(arm): a = arms[arm]; nf = len(a["fractions"]); K = np.nan_to_num(np.array([t["kl"] for t in a["trace"]], dtype=float), nan=np.inf); K = K.reshape(len(K), -1, nf); return list(a["fractions"]), K[:, sel.nonzero()[0]]   # [count, world, own fraction]
    ax = axes[0]; fr, K = grid("means"); M = np.log10(np.median(K, 1)).T; im = ax.pcolormesh(np.arange(len(P) + 1), np.arange(len(fr) + 1), M, cmap="viridis_r"); ax.set_xticks(np.arange(len(P)) + 0.5, [f"$2^{{{int(np.log2(q))}}}$" for q in P]); ax.set_yticks(np.arange(len(fr)) + 0.5, [f"{f:g}" for f in fr])
    ax.plot(np.arange(len(P)) + 0.5, M.argmin(0) + 0.5, "w.", label="best own share at this count"); ax.set_xlabel("total strings (teacher + own)"); ax.set_ylabel("own share of the strings"); ax.set_title("reader passes means"); ax.legend(loc="upper left"); fig.colorbar(im, ax=ax, label="log10 median KL(world || writer), nats")
    look = (("means", 0.0, "C3", "means reader, teacher only"), ("means", 0.5, "C0", "means reader, half own strings"), ("twin", 0.5, "C8", "means reader, half a twin's strings"), ("sampled", 0.0, "C1", "sampled reader, teacher only"), ("sampled", 0.5, "C9", "sampled reader, half own strings"), ("ws", 0.5, "C4", "classic wake-sleep, half own strings"), ("exact", 0.0, "0.5", "exact posterior, teacher only"))
    for arm, f, c, lab in look:
        if arm in arms and f in arms[arm]["fractions"]: fr, K = grid(arm); band(axes[1], P[:len(K)], np.minimum(K[:, :, fr.index(f)], 1e2), color=c, label=lab)
    axes[1].set_xscale("log", base=2); axes[1].set_yscale("log"); axes[1].set_xlabel("total strings (teacher + own)"); axes[1].set_ylabel("KL(world || writer), nats"); axes[1].set_title("at equal total count")
    for arm, c, lab in (("means", "C0", "means reader"), ("sampled", "C9", "sampled reader"), ("ws", "C4", "classic wake-sleep")):
        if arm in arms: fr, K = grid(arm); q = np.percentile(K[-1], [25, 50, 75], axis=0); axes[2].errorbar(fr, q[1], yerr=[q[1] - q[0], q[2] - q[1]], color=c, marker="o", capsize=3, label=lab)
    axes[2].set_yscale("log"); axes[2].set_xlabel("own share of the strings"); axes[2].set_ylabel("KL(world || writer), nats"); axes[2].set_title(f"at the largest count, $2^{{{int(np.log2(P[-1]))}}}$ strings"); axes[2].legend(); fig.legend(*axes[1].get_legend_handles_labels(), loc="outside lower center", ncols=4)
    out = A.out or str(REP / "dbm-learner-mix.png")
fig.savefig(out, dpi=130, facecolor="white"); print(out)
