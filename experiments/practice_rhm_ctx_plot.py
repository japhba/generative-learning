"""Figure for practice_rhm_ctx.py: what the reader with sibling context verifies, how far the generator trails it under
three generator rules, what practice adds in turn with watching and after watching stops (softmax generator, pilot's rate).
Usage: MPLBACKEND=Agg python practice_rhm_ctx_plot.py -> reports/rhm-ctx.png (+ the numbers on stdout)"""

import glob
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = "/nfs/gatsbystor/jbauer/generative-learning/results/practice_rhm_ctx"
INK, GREY = "#191919", "#999999"
COL = dict(own="#257de0", own_strict="#f47230", twin="#00b894", foreign="#f2a600", x2="#ee7fac", teacher="#ee7fac", watch=INK, none=GREY)
NAME = dict(own="own strings", own_strict="own strings, credited by reading", twin="a twin's strings", foreign="broken world strings", x2="a second batch of world strings")
RAMP = ["#84b9f3", "#519ced", "#257de0", "#1757ac", "#0e3d7e"]


def load(tag):
    d = json.load(open(sorted(glob.glob(f"{ROOT}/{tag}_2*/results.json"))[-1])); out = {}
    for arm in dict.fromkeys(r["arm"] for r in d["results"]):
        cv = [r["curve"] for r in d["results"] if r["arm"] == arm]
        out[arm] = {k: np.array([[c[k] for c in v] for v in cv]) for k in ("kl", "valid", "verify")}; out[arm]["t"] = np.array([c["t"] for c in cv[0]])
    return out


def band(ax, t, y, color, label, ls="-"):
    q = np.quantile(y, [0.25, 0.5, 0.75], 0); ax.plot(t, q[1], ls, color=color, label=label); ax.fill_between(t, q[0], q[2], color=color, alpha=0.15, lw=0)


def leg(ax, ncols=2): ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncols=ncols)
def onset(t, y, thr=0.9): i = np.flatnonzero(y >= thr); return t[i[0]] if len(i) else np.nan
def at(t, xs): return [int(np.argmin(abs(t - x))) for x in xs]
def wins(a, b, i): return [f"{int((a[:, j] < b[:, j]).sum())}/{len(a)}" for j in i]


def main():
    fig, AX = plt.subplots(2, 3, figsize=(17, 12), constrained_layout=True)
    # a: what the reader verifies, depth 5
    ax = AX[0, 0]; old, new = load("e2_pilotreader_outstar_L5")["watch"], load("e2_outstar_L5")["watch"]; t = new["t"]; sel = t > 0
    for h in range(5):
        ax.plot(t[sel], np.median(new["verify"][:, :, h], 0)[sel], color=RAMP[h], label=f"height {h + 1}" + (" (root)" if h == 4 else "")); ax.plot(t[sel], np.median(old["verify"][:, :, h], 0)[sel], ":", color=RAMP[h])
    ax.plot([], [], color=INK, label="reader with sibling context"); ax.plot([], [], ":", color=INK, label="the pilot's reader")
    ax.set_xscale("log"); ax.set_xlabel("updates"); ax.set_ylabel("verified: intact minus broken nodes"); ax.set_title("a  What the reader verifies (depth 5)", loc="left"); leg(ax, 3)
    print("a: updates until verification >= 0.9, context reader", [float(np.nanmedian([onset(t, v[:, h]) for v in new["verify"]])) for h in range(5)], "| end: context", np.round(np.median(new["verify"][:, -1], 0), 2),
          "min", np.round(new["verify"][:, -1].min(0), 2), "pilot reader", np.round(np.median(old["verify"][:, -1], 0), 2))
    for L in (3, 4, 5): r = load(f"e2_outstar_L{L}")["watch"]; print(f"   depth {L}: watching alone, running-average generator, KL at the end {np.median(r['kl'][:, -1]):.3f} (max {r['kl'][:, -1].max():.2f}), valid to root {np.median(r['valid'][:, -1, -1]):.3f} (min {r['valid'][:, -1, -1].min():.2f})")
    # b: verified before written, depth 4, watching alone, three generator rules
    ax = AX[0, 1]; rules = [("e2_outstar_L4", "running average, reader's rate"), ("e2_unit_L4", "softmax, delta rule per unit"), ("e2_delta_L4", "softmax, delta rule at the pilot's rate")]
    r = load("e2_unit_L4")["watch"]; sel = r["t"] > 0; ax.plot(r["t"][sel], np.median(r["verify"][:, :, -1], 0)[sel], color=INK, label="reader verifies the root")
    for (tag, lab), col in zip(rules, RAMP[::2]):
        r = load(tag)["watch"]; sel = r["t"] > 0; ax.plot(r["t"][sel], np.median(r["valid"][:, :, -1], 0)[sel], "--", color=col, label="generator writes valid strings: " + lab)
        print(f"b: {lab}: updates until >= 0.9: reader per height", [float(np.nanmedian([onset(r['t'], v[:, h]) for v in r["verify"]])) for h in range(4)], "generator per height", [float(np.nanmedian([onset(r['t'], v[:, h]) for v in r["valid"]])) for h in range(4)])
    ax.set_xscale("log"); ax.set_xlabel("updates"); ax.set_ylabel("share"); ax.set_title("b  Verified before written (depth 4, watching alone)", loc="left"); leg(ax, 1)
    # c: practice in turn with watching, softmax generator at the pilot's rate, depth 4
    ax = AX[0, 2]; R = load("e2_delta_L4"); R.update(load("e2_delta_parts_L4")); t = R["watch"]["t"]; sel = t >= 100; W = R["watch"]["kl"]
    for arm, ls in (("own", "-"), ("own_strict", "--"), ("twin", "-."), ("foreign", ":"), ("x2", "-")): band(ax, t[sel], (R[arm]["kl"] / W)[:, sel], COL[arm], NAME[arm], ls)
    ax.axhline(1, color=INK, lw=0.8); ax.set_xscale("log"); ax.set_xlabel("updates"); ax.set_ylabel("KL relative to watching alone"); ax.set_title("c  Added to watching (depth 4)", loc="left"); leg(ax)
    # d: which own samples
    ax = AX[1, 0]
    for arm, ls, lab in (("own", "-", "own strings, every node"), ("own_neg", "--", "refused nodes only"), ("own_pos", ":", "verified nodes only")): band(ax, t[sel], (R[arm]["kl"] / W)[:, sel], COL["own"], lab, ls)
    band(ax, t[sel], (R["twin"]["kl"] / W)[:, sel], COL["twin"], NAME["twin"], "-.")
    ax.axhline(1, color=INK, lw=0.8); ax.set_xscale("log"); ax.set_xlabel("updates"); ax.set_ylabel("KL relative to watching alone"); ax.set_title("d  Which own nodes count (depth 4)", loc="left"); leg(ax)
    for tag, xs in (("e2_delta_L1", (100, 500, 1000, 2000, 4000)), ("e2_delta_L2", (100, 500, 1000, 2000, 4000)), ("e2_delta_L3", (500, 1000, 2000, 4000)), ("e2_delta_L4", (500, 1000, 2000, 4000, 6000)), ("e2_delta_L5", (1000, 2000, 4000, 8000)), ("e2_unit_L4", (100, 300, 500, 1000, 1500)), ("e2_outstar_L4", (40, 60, 80, 150, 600))):
        Q = load(tag); Q.update(load("e2_delta_parts_L4") if tag == "e2_delta_L4" else {}); i = at(Q["watch"]["t"], xs); print(f"c/d: {tag} at {xs}: watching KL", np.round(np.median(Q["watch"]["kl"][:, i], 0), 3))
        for arm in [a for a in ("own", "own_neg", "own_pos", "own_strict", "twin", "foreign", "x2") if a in Q]:
            print(f"   {arm:10s} KL/watching", np.round(np.median((Q[arm]["kl"] / Q["watch"]["kl"])[:, i], 0), 2), "below watching", wins(Q[arm]["kl"], Q["watch"]["kl"], i), "" if arm == "own" else "own below it " + str(wins(Q["own"]["kl"], Q[arm]["kl"], i)))
    # e, f: after watching stops at update 500, depth 4
    P, N, LONG = load("e3_delta_off500_L4"), load("e3_delta_off500_nov4_L4"), load("e3_delta_off500_nov4_long_L4")
    lines = [(P["none"], GREY, "-", "nothing"), (P["own"], COL["own"], ":", "own strings, verdict"), (LONG["own"], COL["own"], "-", "own strings, verdict x novelty"),
             (N["own_strict"], COL["own_strict"], "--", "own strings, credited by reading, verdict x novelty"), (N["twin"], COL["twin"], "-.", "a twin's strings, verdict x novelty"), (P["teacher"], COL["teacher"], "-", "watching goes on")]
    for ax, key, title in ((AX[1, 1], "kl", "e  After watching stops at update 500 (depth 4)"), (AX[1, 2], "valid", "f  The same runs: validity")):
        for r, col, ls, lab in lines: sel = r["t"] >= 250; band(ax, r["t"][sel], (r[key] if key == "kl" else r[key][:, :, -1])[:, sel], col, lab, ls)
        ax.axvline(500, color=INK, lw=0.8); ax.set_xscale("log"); ax.set_xlabel("updates"); ax.set_title(title, loc="left")
    AX[1, 1].set_yscale("log"); AX[1, 1].set_ylabel("KL(world || generator) [nats]"); AX[1, 2].set_ylabel("own strings valid up to the root"); leg(AX[1, 1], 1)
    lines[2] = (N["own"],) + lines[2][1:]; t = P["none"]["t"]
    i0 = at(t, [500])[0]; print("e: depth 4, watching stops at 500: KL at 500 -> end, seeds improved, valid to root at the end")
    for r, _, _, lab in lines + [(N["twin_strict"], 0, 0, "a twin crediting by reading, verdict x novelty"), (P["own_strict"], 0, 0, "own by reading, verdict"), (P["twin"], 0, 0, "twin, verdict")]:
        print(f"   {lab:45s} {np.median(r['kl'][:, i0]):.2f} -> {np.median(r['kl'][:, -1]):.2f} ({r['kl'][:, -1].min():.2f}-{r['kl'][:, -1].max():.2f})  {int((r['kl'][:, -1] < r['kl'][:, i0]).sum())}/16  {np.median(r['valid'][:, -1, -1]):.2f}")
    for tag in ("e3_delta_off300_nov4_L3", "e3_delta_off800_nov4_L5", "e3_delta_off500_nov4_long_L4", "e3_delta_off500_nov16_long_L4"):
        Q = load(tag); T = int(tag.split("off")[1].split("_")[0]); i0 = at(Q["own"]["t"], [T])[0]
        for arm in Q: print(f"e: {tag} {arm:10s} KL {np.median(Q[arm]['kl'][:, i0]):.2f} -> {np.median(Q[arm]['kl'][:, -1]):.2f} (min over time {np.median(Q[arm]['kl'].min(1)):.2f})  improved {int((Q[arm]['kl'][:, -1] < Q[arm]['kl'][:, i0]).sum())}/16  valid to root {np.median(Q[arm]['valid'][:, -1, -1]):.2f}")
    for tag in ("e3_off70_L4", "e3_off70_nov4_L4", "e3_off70_nov4_nobase_L4"):
        Q = load(tag); i = at(Q[next(iter(Q))]["t"], (70, 100, 200, 500)); print(f"e: running-average generator, {tag}, KL at 70 / 100 / 200 / 500")
        for arm in Q: print(f"   {arm:10s}", np.round(np.median(Q[arm]["kl"][:, i], 0), 2), "valid to root at the end", round(float(np.median(Q[arm]["valid"][:, -1, -1])), 2))
    for tag in ("e1_delta_L3", "e1_delta_L4", "e1_unit_L3", "e1_unit_L4"):
        Q = load(tag); i = at(Q["watch"]["t"], (2500, 5000, 20000)); print(f"pilot reader, {tag}, at 2500 / 5000 / 20000: watching KL", np.round(np.median(Q["watch"]["kl"][:, i], 0), 2))
        for arm in ("own", "own_strict", "twin", "foreign", "x2"): print(f"   {arm:10s} KL/watching", np.round(np.median((Q[arm]["kl"] / Q["watch"]["kl"])[:, i], 0), 3), "below watching", wins(Q[arm]["kl"], Q["watch"]["kl"], i))
    out = Path.home() / "generative-learning/reports/rhm-ctx.png"; fig.savefig(out, dpi=130); print(out)


if __name__ == "__main__": main()
