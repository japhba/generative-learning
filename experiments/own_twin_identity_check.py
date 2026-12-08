"""Exact check (no learner, no sampling of strings) of what a verified own string does that a twin's does not.

Writer: softmax table over N deep configurations, valid set S (fraction f), teacher uniform on S.
Own and twin laws: independent random preferences p ~ exp(beta * g), g ~ N(0, 1); beta = 0 is the flat frontier.
Expected update from a source law q with an accept/reject verdict: d = Z_q (q|S - p) in logit space.
Reports the first-order rate of the pass rate Z and of the population loss KL(p_star || p_W) under own, twin and teacher strings.
Identities asserted for every draw (a, b = own and twin law restricted to S):
  pass rate:        own - twin * Z/Z' =  Z^2 (1 - Z) (a.a - a.b)
  population loss:  own - twin * Z/Z' = -Z^2 (a.a - a.b)
"""
import numpy as np
rng = np.random.default_rng(0); N, f, reps = 4096, 0.25, 400
print(f"N = {N}, f = {f}, {reps} draws per row; n = N / N_eff (inverse participation ratio of the own law)")
print(" beta      n | pass rate: own/twin (n)   own/teacher (f n) | population loss: own/twin (pred)   twin/teacher (f)   own/teacher (pred)")
for beta in [0.0, 0.5, 1.0, 1.5]:
    rows = []
    for _ in range(reps):
        S = (rng.random(N) < f).astype(float); u = S / S.sum()
        p = np.exp(beta * rng.standard_normal(N)); p /= p.sum(); q = np.exp(beta * rng.standard_normal(N)); q /= q.sum()
        Z, Zq = p @ S, q @ S; a, b = p * S / Z, q * S / Zq; gZ, gT = Z * (a - p), u - p
        d_own, d_twin, d_teacher = Z * (a - p), Zq * (b - p), u - p
        assert np.isclose(gZ @ d_own - gZ @ d_twin * Z / Zq, Z**2 * (1 - Z) * (a @ a - a @ b))
        assert np.isclose(gT @ d_own - gT @ d_twin * Z / Zq, -Z**2 * (a @ a - a @ b))
        rows.append([N * (p @ p), gZ @ d_own, gZ @ d_twin, gZ @ d_teacher, gT @ d_own, gT @ d_twin, gT @ d_teacher])
    n, vo, vt, vT, ko, kt, kT = np.mean(rows, 0)
    print(f" {beta:4.1f} {n:6.2f} | {vo/vt:9.2f} ({n:5.2f})   {vo/vT:9.2f} ({f*n:5.2f})     | {ko/kt:15.3f} ({(1-f)/((1-2*f)+f*n):5.3f})   {kt/kT:10.3f} ({f})   {ko/kT:8.3f} ({f*(1-f)/((1-2*f)+f*n):5.3f})")
