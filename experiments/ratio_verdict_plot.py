"""Figure for tex/ratio_verdict.tex from the final panels of experiments/ratio_verdict.py and ratio_verdict_deep.py."""
import argparse, glob
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

C = dict(teacher="#257de0", own_fwd="#f47230", mix="#00b894", plain="#f2a600", twin="#ee7fac", exact="#008a17", wired="#6a4ce2", exact_rA="#ec4647")
LAB = {"teacher": "teacher strings (wake-sleep)", "own_fwd": "own strings, ratio verdict", "mix:own_fwd:0.5": "half own (ratio verdict)",
       "mix:own_plain:0.5": "half own, no verdict", "mix:twin:0.5": "half twin strings", "exact": "teacher, exact-posterior credit",
       "wired": "teacher, credit from reader A", "exact_rA": "reader's law, exact credit (diagnostic)"}
COL = {"teacher": C["teacher"], "own_fwd": C["own_fwd"], "mix:own_fwd:0.5": C["mix"], "mix:own_plain:0.5": C["plain"], "mix:twin:0.5": C["twin"],
       "exact": C["exact"], "wired": C["wired"], "exact_rA": C["exact_rA"]}


def load(pat):
    D = [np.load(f) for f in sorted(glob.glob(pat))]
    assert D, pat
    get = lambda arm, key: np.concatenate([d[f"{arm}/{key}"] for d in D], 1)  # checkpoints x worlds
    return D[0], get


def curves(ax, pat, arms, key="kl_fwd", title=""):
    d0, get = load(pat)
    for arm in arms:
        t = d0[f"{arm}/t"][1:]; v = get(arm, key)[1:]
        ls = "--" if arm in ("exact", "wired", "exact_rA") else "-"
        ax.plot(t, np.median(v, 1), ls, color=COL[arm], label=LAB[arm])
        ax.fill_between(t, *np.quantile(v, [0.25, 0.75], 1), color=COL[arm], alpha=0.12, lw=0)
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_title(title)
    ax.set_xlabel("strings after Watching"); ax.set_ylabel(r"population loss $\mathrm{KL}(p_\star\Vert p_{\mathbf{W}})$ (nats)")
    ax.grid(alpha=0.25, lw=0.5)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--source", required=True); ap.add_argument("--figure", required=True); a = ap.parse_args()
    s = a.source
    fig, axs = plt.subplots(2, 3, figsize=(16, 9.5), constrained_layout=True)
    main_arms = ["teacher", "own_fwd", "mix:own_fwd:0.5", "mix:own_plain:0.5", "mix:twin:0.5", "exact", "wired"]
    curves(axs[0, 0], f"{s}/final1_b0.1_s*.npz", main_arms, title="(a) one level, fast sleep reader")
    curves(axs[0, 1], f"{s}/final1_b0.01_s*.npz", main_arms, title="(b) one level, slow sleep reader")
    # (c) heatmap: own fraction x continuation strings, slow sleep, log ratio to all-teacher
    d0, get = load(f"{s}/final1_b0.01_s*.npz")
    fr = [("teacher", 0), ("mix:own_fwd:0.125", 1 / 8), ("mix:own_fwd:0.25", 1 / 4), ("mix:own_fwd:0.5", 1 / 2), ("mix:own_fwd:0.75", 3 / 4), ("own_fwd", 1)]
    t = d0["teacher/t"][1:]
    M = np.stack([np.median(np.log(get(arm, "kl_fwd")[1:] / get("teacher", "kl_fwd")[1:]), 1) for arm, _ in fr])
    cmap = LinearSegmentedColormap.from_list("div", ["#257de0", "#e6e6e6", "#f47230"])
    lim = np.abs(M).max()
    im = axs[0, 2].imshow(M, aspect="auto", origin="lower", cmap=cmap, vmin=-lim, vmax=lim)
    axs[0, 2].set_xticks(range(len(t)), [f"{int(x)}" for x in t], rotation=45); axs[0, 2].set_yticks(range(len(fr)), ["0", "1/8", "1/4", "1/2", "3/4", "1"])
    axs[0, 2].set_xlabel("strings after Watching (teacher + own)"); axs[0, 2].set_ylabel("own fraction")
    axs[0, 2].set_title("(c) one level, slow sleep: loss relative to all-teacher")
    fig.colorbar(im, ax=axs[0, 2], label=r"median $\log(\mathrm{KL}_\mathrm{mix}/\mathrm{KL}_\mathrm{teacher})$ (blue: own helps)")
    deep_arms = ["teacher", "own_fwd", "mix:own_fwd:0.5", "mix:own_plain:0.5", "mix:twin:0.5", "exact", "wired"]
    curves(axs[1, 0], f"{s}/final2_b0.1_s*.npz", deep_arms, title="(d) two levels, fast sleep reader")
    curves(axs[1, 1], f"{s}/deepwatch_W8192_sn.npz", ["teacher", "own_fwd", "mix:own_fwd:0.5", "mix:own_plain:0.5", "mix:twin:0.5"],
           title="(e) two levels, slow sleep, 8,192 watched strings")
    # (f) identity: own practice vs exact-posterior wake on the reader's law, and narrowing of the batch-normalized verdict
    ax = axs[1, 2]
    for pat, arm, lab, col in ((f"{s}/final1_b0.1_s*.npz", "own_fwd", "own, ratio verdict (clipped weights)", C["own_fwd"]),
                               (f"{s}/final1_b0.1_s*.npz", "exact_rA", LAB["exact_rA"], C["exact_rA"]),
                               (f"{s}/panel1_b0.1_s*.npz", "own_fwd", "own, ratio normalized per batch", C["wired"])):
        d0, get = load(pat); t = d0[f"{arm}/t"][1:]
        for key, ls in (("kl_fwd", "-"), ("kl_rev", ":")):
            ax.plot(t, np.median(get(arm, key)[1:], 1), ls, color=col, label=f"{lab}, {'forward' if key == 'kl_fwd' else 'reverse'} KL")
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.grid(alpha=0.25, lw=0.5)
    ax.set_xlabel("strings after Watching"); ax.set_ylabel("KL (nats)"); ax.set_title("(f) one level, fast sleep: own practice alone")
    ax.legend(loc="lower left")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=4)
    Path(a.figure).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.figure + ".svg"); fig.savefig(a.figure + ".png", dpi=150, facecolor="white")
    print(a.figure + ".png")


if __name__ == "__main__":
    main()
