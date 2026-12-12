"""How well can a group's class and state be read from a teacher string at all? Noisy Z_3 tree at three and four levels, the world's own tables.

Per level: fidelity (3 P(right class) - 1) / 2 of the most probable class, and the information of the most probable state / class about the true one
(/ ln 9, / ln 3: the units of readback_net.py's info and cinfo), under the exact posterior given the whole string (upward and downward pass) and given
the tokens below the group only (upward pass). For comparison, from judged_wake_sleep.reading_of_teacher: a reader that draws one state per group
and hands it up, with the world's rules (what Practice ends at) and with the fidelities its children really have (classic wake-sleep).

    python readback_reading_ceiling.py
"""
import numpy as np
import judged_wake_sleep as J
K, Q = J.K, J.Q; cls = np.eye(Q)[J.S_OF].T
def mi(a, b, R):
    p = np.bincount(a.ravel() * R + b.ravel(), minlength=K * R).reshape(K, R) / a.size; pp = p.sum(1, keepdims=True) * p.sum(0, keepdims=True); nz = p > 0; return float((p[nz] * np.log(p[nz] / pp[nz])).sum())
for a in ((0.925, 0.95, 0.95), (0.925, 0.95, 0.95, 0.95)):
    D = len(a); w = J.World(D, a); rng = np.random.default_rng(1); B = 40000; k, x = w.sample(rng, B); G, n = w.G, w.n; lam, m = [], []
    for l in range(D):
        g = np.broadcast_to(G[l], (n[l],) + G[l].shape)
        ml = g.transpose(0, 2, 3, 1)[np.arange(n[0])[None, :, None], np.arange(3)[None, None, :], x.reshape(B, n[0], 3)] if l == 0 else np.einsum('gkch,bgch->bgck', g, lam[-1].reshape(B, n[l], 3, K))
        ml = ml / ml.sum(3, keepdims=True); m.append(ml); lam.append(ml.prod(2))
    beta = np.full((B, 1, K), 1 / K); gam = [None] * D
    for l in range(D - 1, -1, -1):
        p = beta * lam[l]; gam[l] = p / p.sum(2, keepdims=True)
        if l:
            rest = np.stack([m[l][:, :, [1, 2]].prod(2), m[l][:, :, [0, 2]].prod(2), m[l][:, :, [0, 1]].prod(2)], 2); g = np.broadcast_to(G[l], (n[l],) + G[l].shape)
            beta = np.einsum('bgk,bgck,gkch->bgch', beta, rest, g).reshape(B, n[l - 1], K); beta = beta / beta.sum(2, keepdims=True)
    fid = lambda post, l: float((3 * ((post @ cls.T).argmax(2) == J.S_OF[k[l]]).mean() - 1) / 2)
    print(f'depth {D}'); row = lambda name, f: print(f'  {name:46s}', ' '.join(f'{f(l):7.3f}' for l in range(D)))
    row('class fidelity, exact posterior, whole string', lambda l: fid(gam[l], l)); row('class fidelity, exact posterior, tokens below', lambda l: fid(lam[l], l))
    row('class fidelity, one-pass, hard states (theory)', lambda l: J.reading_of_teacher(a, True)[0][l]); row('class fidelity, classic reader (theory)', lambda l: J.reading_of_teacher(a, False)[0][l])
    row('state info / ln 9, MAP state, whole string', lambda l: mi(gam[l].argmax(2), k[l], K) / np.log(K)); row('state info / ln 9, MAP state, tokens below', lambda l: mi(lam[l].argmax(2), k[l], K) / np.log(K))
    row('class info / ln 3, MAP class, whole string', lambda l: mi((gam[l] @ cls.T).argmax(2), J.S_OF[k[l]], Q) / np.log(Q)); row('class info / ln 3, MAP class, tokens below', lambda l: mi((lam[l] @ cls.T).argmax(2), J.S_OF[k[l]], Q) / np.log(Q))
