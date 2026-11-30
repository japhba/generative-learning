"""Figure for tex/frontier_solution.tex from the frontier_practice.py runs (64 worlds per sleep rate)."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = "/var/tmp/jbauer/frontier_practice"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, VIOLET, GRAY = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2", "#8c8c8c"
run = {b: np.load(f"{D}/main_b{b}.npz") for b in ["0.03", "0.1", "0.3", "1.0"]}


def med(d, arm, k="kl_fwd"): t = d[f"{arm}/t"]; return t[1:], np.median(d[f"{arm}/{k}"], 1)[1:]


fig, ax = plt.subplots(1, 4, figsize=(18, 4.3), constrained_layout=True)
d = run["0.1"]
a = ax[0]
for arm, c, ls, lab in [("teacher_exact", GRAY, "--", "teacher, exact credit (reference)"), ("teacher", BLUE, "-", "teacher, sleep-reader credit"),
                        ("ratio_exact", ORANGE, "-", "own only, ratio verdict"), ("mix:ratio_local:0.5", ORANGE, "--", "half own, local verdict"),
                        ("mix:sleep_only:0.5", YELLOW, "-", "half own, sleep only (wake-sleep)"), ("mix:twin_verdict:0.5", AQUA, "-", "half twin, local verdict"),
                        ("twin", AQUA, "--", "twin only"), ("frozenB|mix:ratio_local:0.5", MAGENTA, "-", "half own, sleep reader frozen")]:
    t, y = med(d, arm); a.plot(t, y, color=c, ls=ls, lw=2, label=lab)
a.set_xscale("log", base=2); a.set_xlabel("strings after Watching"); a.set_ylabel("KL from teacher to writer (nats, median)")
a.set_title("(a) matched rates, $\\eta_B=\\eta_W$", loc="left"); a.legend(frameon=False)

a = ax[1]
tt, T = med(d, "teacher")
for f, c in zip([0.125, 0.25, 0.5, 0.75], [YELLOW, AQUA, ORANGE, VIOLET]):
    t, y = med(d, f"mix:ratio_local:{f}"); a.plot(t, y - T, color=c, lw=2, label=f"own share {f}")
    t, y = med(d, f"mix:twin_verdict:{f}"); a.plot(t, y - T, color=c, lw=1, ls=":")
a.axhline(0, color=GRAY, lw=1); a.set_xscale("log", base=2)
a.set_xlabel("strings after Watching"); a.set_ylabel("KL minus all-teacher KL (nats)")
a.set_title("(b) mixing fractions (dotted: twin)", loc="left"); a.legend(frameon=False)

a = ax[2]
for b, c in zip(["0.03", "0.1", "0.3", "1.0"], [VIOLET, ORANGE, AQUA, BLUE]):
    dd = run[b]; t, T = med(dd, "teacher"); _, y = med(dd, "mix:ratio_local:0.5")
    a.plot(t, y - T, color=c, lw=2, label=f"$\\eta_B/\\eta_W={float(b) / 0.1:g}$")
a.axhline(0, color=GRAY, lw=1); a.set_xscale("log", base=2)
a.set_xlabel("strings after Watching"); a.set_ylabel("half own minus all-teacher KL (nats)")
a.set_title("(c) the window shrinks as sleep speeds up", loc="left"); a.legend(frameon=False)

a = ax[3]
for arm, c, ls, lab in [("teacher", BLUE, "-", "teacher"), ("mix:ratio_local:0.5", ORANGE, "--", "half own"),
                        ("ratio_exact", ORANGE, "-", "own only"), ("sleep_only", YELLOW, "-", "sleep on the frozen writer's strings"),
                        ("frozenB|mix:ratio_local:0.5", MAGENTA, "-", "sleep reader frozen")]:
    t, y = med(d, arm, "readB"); a.plot(t, y, color=c, ls=ls, lw=2, label=lab)
a.set_xscale("log", base=2); a.set_xlabel("strings after Watching"); a.set_ylabel("sleep reader's reading of the root (NMI)")
a.set_title("(d) recognition of teacher strings", loc="left"); a.legend(frameon=False)
for x in ax: x.spines[["top", "right"]].set_visible(False)
out = "/nfs/nhome/live/jbauer/generative-learning/tex/figures/frontier_solution"
fig.savefig(out + ".png", dpi=170, facecolor="white"); fig.savefig(out + ".svg"); print(out + ".png")
