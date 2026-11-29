"""Figure for tex/notes/learner_class_prior.tex: same evidence, different weights, different prediction.

Cards: latents z = (z1, z2) ~ N(0, I) per card, generation weights w_G = (cos a, sin a) shared; x_L = sign(z1), x_R = sign(w_G . z).
Weight angle a: teacher (star) pi/8, learner NN pi/4, learner Psi pi/2. p(x_R=+ | x_L=+) = 1 - a/pi.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / "tex" / "figures" / "learner_class_prior"
LAWS = [(r"$p_{{\star}}$: $\alpha_{{\star}}=\pi/8$", np.pi / 8, "#222222"), (r"$p_\mathrm{NN}$: $\alpha_\mathrm{NN}=\pi/4$", np.pi / 4, "#257de0"), (r"$p_\Psi$: $\alpha_\Psi=\pi/2$", np.pi / 2, "#f47230")]
pred = lambda a: 1 - a / np.pi
loss = lambda q, p: -(p * np.log(q) + (1 - p) * np.log(1 - q))  # expected log loss of predicting q when x_R=+ has probability p

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4.4))

# (a) posterior over the latents (z1, z2) after x_L=+, and where each weight vector puts x_R=+
g = np.linspace(-3, 3, 401); U, V = np.meshgrid(g, g)
dens = np.where(U > 0, np.exp(-(U**2 + V**2) / 2), np.nan)
ax.imshow(dens, extent=(-3, 3, -3, 3), origin="lower", cmap="Greys", vmin=0, vmax=1.6, alpha=0.9)
for name, a, c in LAWS:
    d = np.array([np.sin(a), -np.cos(a)])  # boundary ray x_R=0 inside z1>0; x_R=+ lies counterclockwise of it
    ax.plot([0, 3.2 * d[0]], [0, 3.2 * d[1]], color=c, lw=2, label=name)
    th = np.linspace(a - np.pi / 2, np.pi / 2, 100); r = 0.55 + 0.3 * LAWS.index((name, a, c))
    ax.plot(r * np.cos(th), r * np.sin(th), color=c, lw=1.5)
ax.axvline(0, color="0.4", lw=1, ls="--")
ax.text(1.53, 2.5, r"posterior after $x_L=+$", ha="center")
ax.text(-1.6, -2.5, "ruled out", ha="center", color="0.4")
ax.set(xlim=(-3, 3), ylim=(-3, 3), xlabel="$z_1$", ylabel="$z_2$", aspect="equal", title="(a) same latent posterior, different weights")
ax.legend(loc="center left", title="lines: $x_R=0$\narcs: $x_R=+$")

# (b) expected log loss of a prediction q under the teacher and under the learner's own law
q = np.linspace(0.35, 0.95, 400); pT, pS = pred(np.pi / 4), pred(np.pi / 8)
bx.plot(q, loss(q, pS), color="#222222", lw=2, label=r"$\mathbb{E}_{p_{{\star}}}[-\log q(x_R\mid x_L=+)]$")
bx.plot(q, loss(q, pT), color="#257de0", lw=2, label=r"$\mathbb{E}_{p_\mathrm{NN}}[-\log q(x_R\mid x_L=+)]$")
sig = lambda b: 1 / (1 + np.exp(-b)); logit = lambda q: np.log(q / (1 - q))
q0 = sig(0.5)  # bounded learner: recognition weight w_R = 1/2, q(x_R=+|x_L) = sigma(w_R x_L)
bx.plot(q0, loss(q0, pT), "o", color="#257de0", mfc="white", ms=8, mew=2, zorder=3)
bx.annotate("", xy=(pT, loss(pT, pT) + 0.01), xytext=(q0 + 0.01, loss(q0 + 0.01, pT) + 0.01), arrowprops=dict(arrowstyle="->", color="0.2", lw=1.5, connectionstyle="arc3,rad=-0.15"))
bx.text(0.5 * (q0 + pT), loss(q0, pT) + 0.04, r"practice: $\Delta w_R$", ha="center", va="bottom", color="0.2")
yb = loss(pS, pS) - 0.04
bx.annotate("", xy=(pS, yb), xytext=(pT, yb), arrowprops=dict(arrowstyle="<->", color="0.2", lw=1.5))
bx.text(0.5 * (pT + pS), yb - 0.015, "prior:\nno free lunch", ha="center", va="top", color="0.2")
for name, a, c in LAWS:
    bx.plot(pred(a), loss(pred(a), pS), "o", color=c, ms=8, mec="white", mew=1.5, zorder=3)
bx.set(xlabel=r"prediction $q(x_R=+\mid x_L=+)$", ylabel="expected log loss (nats)", title="(b) what practice can and cannot buy")
bx.legend(loc="upper right"); bx.set_ylim(0.2, None)
top = bx.secondary_xaxis("top", functions=(logit, sig))  # the weight that carries the prediction, q = sigma(w_R) at x_L=+
top.set_xticks([-0.5, 0, 0.5, np.log(3), np.log(7)], ["$-0.5$", "$0$", "$0.5$", r"$\ln 3$", r"$\ln 7$"])
top.set_xlabel(r"recognition weight $w_R$, with $q(x_R=+\mid x_L)=\sigma(w_R x_L)$")
for s in ("top", "right"): bx.spines[s].set_visible(False)

fig.tight_layout()
for ext in ("svg", "png"): fig.savefig(OUT.with_suffix(f".{ext}"), dpi=200, facecolor="white")
print(OUT.with_suffix(".png"))
