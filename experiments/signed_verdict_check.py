"""Exact check, softmax table writer: expected update from a string with weight (verdict - b), verdict in {0, 1}, from own and twin laws.
Splits the own-minus-twin difference of the first-order population-loss decrease into the rewarding half (weight 1 - b on passes) and the punishing half (weight -b on failures)."""
import numpy as np
rng = np.random.default_rng(0); N, reps = 4096, 300
def law(beta): p = np.exp(beta * rng.standard_normal(N)); return p / p.sum()
print("f     beta   b    | loss decrease own/teacher | twin/teacher | own-twin: rewarding half  punishing half (both / teacher rate) | twin's failures alone raise the loss in")
for f in [0.25, 0.75]:
    for beta in [0.0, 1.0, 1.5]:
        for b in [0.0, None, 1.0]:
            rows = []; harm = 0
            for _ in range(reps):
                S = (rng.random(N) < f).astype(float); u = S / S.sum(); p, q = law(beta), law(beta)
                Z = p @ S; a, e = p * S / Z, p * (1 - S) / (1 - Z); aT, eT = q * S / (q @ S), q * (1 - S) / (1 - q @ S)   # twin rescaled to the own pass rate
                bb = Z if b is None else b; gT = u - p
                d = lambda av, ev: (1 - bb) * Z * (av - p) + bb * (1 - Z) * (p - ev)
                d_own, d_twin = d(a, e), d(aT, eT)
                assert np.allclose(d_own, Z * (a - p))                                                     # own: the baseline drops out
                rew, pun = -(1 - bb) * Z**2 * (a @ a - a @ aT), bb * (1 - Z)**2 * (e @ e - e @ eT)
                assert np.isclose(gT @ d_own - gT @ d_twin, rew + pun)
                harm += gT @ ((1 - Z) * (p - eT)) < 0
                rows.append([gT @ d_own, gT @ d_twin, gT @ gT, rew, pun])
            o, t, T, rew, pun = np.mean(rows, 0)
            print(f"{f:4.2f}  {beta:3.1f}  {'Z' if b is None else b:>3} | {o/T:10.3f} | {t/T:10.3f} | {rew/T:10.3f} {pun/T:10.3f} | {harm}/{reps}")
