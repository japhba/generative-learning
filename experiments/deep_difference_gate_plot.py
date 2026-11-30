"""Analytic figure for tex/deep_difference.tex: one committed deep unit, exact binomial drifts (no simulation).

The unit's code w is a +-1 pattern over n level-(l-1) symbols, at Hamming distance d from the world's code c.
Teacher codes are c with each bit flipped at rate nu; own codes are w flipped at rate eps; a twin's codes are its own
code w' (distance n/2 from w and c) flipped at rate nu. The unit accepts (fires for) a code within D_theta of w; the
world's scalar verdict accepts a code within r_v of c. Learning from a code: w takes over the bits in which it differs
(the same step for every arm). Graded verdict: per-bit checks of reliability kappa decide which flipped bits are kept.
Homeostatic teacher: the threshold is lowered until the unit fires for a fraction rho of teacher codes.
"""
from math import comb
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

n, nu, eps, Dth, rv, rho = 64, 0.05, 0.05, 10, 10, 0.25
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8c8c8c"
OUT = "tex/figures/deep_difference_gate"


def pmf(N, p): return np.array([comb(N, k) * p**k * (1 - p)**(N - k) for k in range(N + 1)])


def joint(d, p_wrong, p_right):
    """A ~ Bin(d, p_wrong) bits of the d wrong ones where the code agrees with c; B ~ Bin(n-d, p_right) right bits flipped."""
    A, B = np.arange(d + 1), np.arange(n - d + 1)
    return A[:, None], B[None, :], pmf(d, p_wrong)[:, None] * pmf(n - d, p_right)[None, :]


def teacher(d, D):  # D(w, x) = A + B, learning changes d by B - A
    A, B, P = joint(d, 1 - nu, nu); m = (A + B) <= D
    return np.sum(P * m * (B - A)), np.sum(P * m)


def own_scalar(d):  # D(x~, c) = d - A + B, learning changes d by B - A
    A, B, P = joint(d, eps, eps); m = (d - A + B) <= rv
    return np.sum(P * m * (B - A)), np.sum(P * m)


def homeo(d):
    D = next(D for D in range(n + 1) if teacher(d, D)[1] >= rho)
    return teacher(d, D)[0]


def graded(d, kappa): return -kappa * eps * d + (1 - kappa) * eps * (n - d)


ds = np.arange(0, 41)
p_teacher = np.array([teacher(d, Dth)[1] for d in ds]); p_own = np.array([own_scalar(d)[1] for d in ds])
assert np.allclose(p_teacher, p_own)  # the symmetry: teacher codes landing in the unit = own codes landing in the world's region
p_twin = teacher(n // 2, Dth)[1]

d0s = np.arange(rv + 1, 41)
def passage(drift):
    v = np.array([drift(d) for d in range(rv + 1, 41)]); assert (v < 0).all(); return np.cumsum(1 / -v)
T = {"teacher, gated unit": passage(lambda d: teacher(d, Dth)[0]),
     "practice, all-or-nothing verdict": passage(lambda d: own_scalar(d)[0]),
     "practice, per-check verdict": passage(lambda d: graded(d, 0.9)),
     "teacher, homeostatic threshold": passage(homeo)}

fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2), constrained_layout=True)
a = ax[0]
a.semilogy(ds, p_teacher, color=BLUE, lw=2, label="teacher code lands in the unit's region")
a.semilogy(ds, p_own, color=ORANGE, lw=2, ls=(0, (4, 3)), label="own code lands in the world's region")
a.axhline(p_twin, color=AQUA, lw=2, label="twin code lands in the unit's region")
a.axvline(Dth, color=GRAY, lw=1, ls=":")
a.set_ylim(1e-25, 3); a.set_xlabel("distance of the unit's code from the world's, $d$")
a.set_ylabel("acceptance probability per code"); a.legend(frameon=False, loc="upper right")
a.set_title("(a) the gate and the verdict are one coincidence", loc="left")

b = ax[1]
for (k, v), c, ls in zip(T.items(), [BLUE, ORANGE, ORANGE, BLUE], ["-", "-", "--", "--"]):
    b.semilogy(d0s, v, color=c, lw=2, ls=ls, label=k)
b.set_xlabel("starting distance $d_0$"); b.set_ylabel("codes until the unit's code is valid")
b.legend(frameon=False, loc="upper left"); b.set_title("(b) time to repair one committed unit", loc="left")
for x in ax: x.spines[["top", "right"]].set_visible(False)
fig.savefig(OUT + ".png", dpi=200, facecolor="white"); fig.savefig(OUT + ".svg")
for k, v in T.items(): print(f"{k:34s} d0=16: {v[16 - rv - 1]:.3g}  d0=24: {v[24 - rv - 1]:.3g}  d0=32: {v[32 - rv - 1]:.3g}")
print(f"twin acceptance {p_twin:.2e}"); print(OUT + ".png")
