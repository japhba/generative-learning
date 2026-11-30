"""Analytic figure for tex/spec_feasibility.tex: escape rates at the learning frontier.

Linear frontier dynamics (rates per sample, in units of eta_W * C; r = eta_B / (eta_W * C)):
  teacher strings credited by the sleep reader, sleep free:  d/dt (delta, beta) = [[0, 1], [r, -r]]
  practice, own strings credited by their writing state:     d delta/dt = e * delta
  twin strings with the verdict, sleep reader credit:        [[0, e], [r, -r]]
  interleaved, own fraction f, sleep counted:                practice [[f e, 1-f], [f r, -f r]], wake-sleep [[0, 1-f], [f r, -f r]]
No simulation: closed forms, checked against the eigenvalues of these matrices.
"""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8c8c8c"
OUT = "tex/figures/spec_feasibility"


def phi(r, e=1.0): return (np.sqrt(r**2 + 4 * e * r) - r) / 2
def top(M): return np.linalg.eigvals(M).real.max()
def lam_practice(f, r, e): return top(np.array([[f * e, 1 - f], [f * r, -f * r]]))
def lam_ws(f, r): return top(np.array([[0.0, 1 - f], [f * r, -f * r]]))


for r in [1e-3, 0.1, 1.0, 30.0]:
    assert np.isclose(top(np.array([[0.0, 1.0], [r, -r]])), phi(r))
    for e in [0.25, 0.5, 1.0]:
        assert np.isclose(top(np.array([[0.0, e], [r, -r]])), phi(r, e))
        assert np.isclose(lam_practice(1.0, r, e), e)
        assert all(lam_practice(f, r, e) >= lam_ws(f, r) - 1e-12 for f in np.linspace(0.01, 0.99, 50))
for e in [0.1, 0.25, 0.5, 0.9]:
    rs = e**2 / (1 - e)
    assert np.isclose(phi(rs), e)

fig, ax = plt.subplots(1, 3, figsize=(13, 3.9), constrained_layout=True)

r = np.logspace(-3, 2, 400)
a = ax[0]
a.plot(r, phi(r), color=BLUE, lw=2)
a.axhline(1.0, color=ORANGE, lw=2)
a.axhline(0.25, color=ORANGE, lw=2, ls="--")
a.axhline(0.0, color=AQUA, lw=2)
a.axvline(0.25**2 / 0.75, color=GRAY, lw=1, ls=":")
a.text(1.5e-3, 1.03, "practice, ratio verdict", color="k", va="bottom")
a.text(1.5e-3, 0.28, "practice, plain indicator ($p_S=1/4$)", color="k", va="bottom")
a.text(1.5e-3, 0.03, "twin's strings, no verdict", color="k", va="bottom")
a.text(3, 0.62, "teacher strings,\nsleep-reader credit\n(= twin + verdict)", color="k", ha="center")
a.set_xscale("log"); a.set_ylim(-0.05, 1.2)
a.set_xlabel(r"sleep rate / escape rate, $r=\eta_B/(\eta_W C)$")
a.set_ylabel(r"frontier growth rate / $\eta_W C$")
a.set_title("(a) who escapes the frontier faster", loc="left")

e = np.linspace(0.01, 0.99, 300)
b = ax[1]
rs = e**2 / (1 - e)
b.plot(e, rs, color="k", lw=2)
b.fill_between(e, 1e-5, rs, color=ORANGE, alpha=0.15, lw=0)
b.axhline(1.0, color=GRAY, lw=1, ls=":")
b.set_yscale("log"); b.set_ylim(1e-4, 1e2); b.set_xlim(0, 1)
b.text(0.62, 2e-3, "own strings\nescape faster", ha="center")
b.text(0.3, 5, "teacher strings\nescape faster", ha="center")
b.text(0.02, 1.25, r"equal rates, $C=1$", color=GRAY, va="bottom")
b.set_xlabel(r"verdict efficiency $e$ (plain indicator: $e=p_S$)")
b.set_ylabel(r"$r=\eta_B/(\eta_W C)$")
b.set_title("(b) the window: $e>\\varphi(r)$", loc="left")

f = np.linspace(0.005, 0.995, 200)
c = ax[2]
for rr, ls in [(0.1, "-"), (1.0, "--")]:
    c.plot(f, [lam_practice(x, rr, 0.25) for x in f], color=ORANGE, lw=2, ls=ls)
    c.plot(f, [lam_ws(x, rr) for x in f], color=BLUE, lw=2, ls=ls)
c.text(0.55, 0.36, "practice (plain indicator)", color="k")
c.text(0.03, 0.02, "wake-sleep, same own share", color="k")
c.plot([], [], color="k", ls="-", label=r"$r=0.1$"); c.plot([], [], color="k", ls="--", label=r"$r=1$")
c.legend(frameon=False, loc="upper left")
c.set_xlabel("own share of a fixed sample count, $f$")
c.set_ylabel(r"frontier growth rate / $\eta_W C$")
c.set_title("(c) interleaved, sleep counted", loc="left")

for x in ax: x.spines[["top", "right"]].set_visible(False)
fig.savefig(OUT + ".png", dpi=200, facecolor="white"); fig.savefig(OUT + ".svg")
print(OUT + ".png")
