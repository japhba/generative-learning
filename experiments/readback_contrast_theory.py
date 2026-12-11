"""Expected read-back contrast on the Z_3 tree: (1) the closed form D(b) against enumeration; (2) the level-wise flow from the stall."""
import sys, itertools, numpy as np
sys.path.insert(0, '/nfs/nhome/live/jbauer/generative-learning/experiments')
import judged_wake_sleep as J
Q, K, MEANT, S_OF = J.Q, J.K, J.MEANT, J.S_OF
pats = np.array(list(itertools.product(range(Q), repeat=3)))
valid = pats.sum(1) % Q == 0
like = lambda f: J.channel(f)[MEANT[:, None, :], pats[None, :, :]].prod(2)      # [k, pattern]

def D_enum(b):
    post = like(b); post = post / post.sum(0, keepdims=True)                    # q(k | pattern)
    w = 3 * valid - 1.0
    out = np.zeros((K, 3, Q))
    for c in range(3):
        for h in range(Q): out[:, c, h] = (post * w[None] * (pats[:, c] == h)[None]).sum(1)
    hit = np.zeros((K, 3, Q), bool)
    for k in range(K):
        for c in range(3): hit[k, c, MEANT[k, c]] = True
    return out[hit].mean() - out[~hit].mean(), out[hit].std(), out[~hit].std()

def D_closed(b): return 2 * b * (1 + b + b * b) / (1 + 2 * b ** 3) - b * (2 + b) / (1 + b + b * b)

for b in (0.05, 0.126, 0.246, 0.361, 0.5, 0.591, 0.8075, 0.95, 1 - 1e-9):
    d = D_enum(b); print(f'b {b:.4f}  D enum {d[0]:.5f} (spread {d[1]:.1e}, {d[2]:.1e})  closed {D_closed(b):.5f}  3b^2 {3*b*b:.5f}')

theta = lambda v: np.log((1 + 2 * v) / (1 - v)); fid = lambda th: (np.exp(th) - 1) / (np.exp(th) + 2)

def flow(a, v0, reader, lr=3.0, B=512, n_batches=8192, teacher_live=False, every=64):
    """Tables t = 0..D-1 with world fidelity a[t], writer fidelity v[t]; reader assumes r[t] (frozen at v0, or tied to v).
    Offline (teacher_live False): the positive phase is the as-read strength at the start. Returns rows (samples, strengths, reads)."""
    D = len(a); th = np.array([theta(x) for x in v0]); r0 = np.array(v0, float); rows = []
    def reads(vv, r):
        lam, out = 1.0, []
        for t in range(D): lam = J.class_fidelity(vv[t] * lam, r[t])[0]; out.append(lam)
        return out
    lamT0 = reads(a, r0)
    for i in range(n_batches + 1):
        v = fid(th); r = v if reader == 'tied' else r0
        if i % every == 0: rows.append((i * B, [(v[t] / a[t]) ** 3 for t in range(D)], reads(a, r)))
        lamT = reads(a, r) if teacher_live else lamT0; lamO = reads(v, r)
        for t in range(1, D): th[t] += lr * ((a[t] * lamT[t - 1]) ** 3 - (v[t] * lamO[t - 1]) ** 3) * D_closed(r[t]) / 81
    return rows

def show(name, rows, marks=(0.5, 0.8, 0.9)):
    print(name)
    D = len(rows[0][1])
    for t in range(1, D):
        s = np.array([r[1][t] for r in rows]); n = np.array([r[0] for r in rows])
        when = [int(n[np.argmax(s >= m)]) if (s >= m).any() else None for m in marks]
        print(f'  table of level {t+1}: start {s[0]:.3f} end {s[-1]:.3f}; reaches {marks}: {when}')
    print('  read of teacher strings at start', np.round(rows[0][2], 3), 'end', np.round(rows[-1][2], 3))

for Dp, a in ((3, [0.925, 0.95, 0.95]), (4, [0.925, 0.95, 0.95, 0.95])):
    th = J.theory(Dp, a); print('\ndepth', Dp, 'stall b', np.round(th['b'], 4), 'lam', np.round(th['lam'], 4), 'strength', np.round([(b / x) ** 3 for b, x in zip(th['b'], a)], 4))
    print('sharp reading of teacher strings', np.round(J.reading_of_teacher(a, True)[0], 4))
    show('offline contrast, frozen reader', flow(a, th['b'], 'frozen', n_batches=8192))
    show('both phases live, frozen reader', flow(a, th['b'], 'frozen', n_batches=8192, teacher_live=True))
    show('both phases live, tied reader', flow(a, th['b'], 'tied', n_batches=8192, teacher_live=True))
    if Dp == 4:
        v0 = list(th['b']); v0[3] = (0.002) ** (1 / 3) * a[3]
        show('depth 4, level 4 faded to 0.2 %: offline contrast, frozen', flow(a, v0, 'frozen', n_batches=16384))
        show('depth 4, level 4 faded to 0.2 %: both phases live, frozen reader', flow(a, v0, 'frozen', n_batches=16384, teacher_live=True))
        show('depth 4, level 4 faded to 0.2 %: both phases live, tied reader', flow(a, v0, 'tied', n_batches=16384, teacher_live=True))
