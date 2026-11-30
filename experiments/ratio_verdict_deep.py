"""Ratio-verdict practice with two latent levels (experiments/RATIO_VERDICT_PROTOCOL.md, depth amendment).

Teacher: root z on K values; s2 slots carry level-1 symbols a_j on v1 = K m2 values (per-slot code, m2 synonyms, noise);
each a_j is rendered as a block of s1 tokens on v0 = v1 m1 values (code shared across slots, m1 synonyms, noise).
Writer: W2 (root -> slot symbols), W1 (symbol -> block tokens), separate units. Reader A: two sampled-WTA prototype layers
learned bottom-up from teacher strings only (density r_A = the same tree family). Reader B: the writer's own sleep reader
(B1: block -> writer symbol unit, B2: symbol units -> root unit), classic wake-sleep credit. All likelihoods are exact by
sum-product; KLs are Monte Carlo on fixed held-out sets. Vectorized over independent worlds (axis 0).
"""
import argparse, copy, time
from pathlib import Path
import numpy as np
from tqdm.auto import tqdm

TWIN_RULE = "own_fwd"


def softmax(x, axis=-1):
    x = x - x.max(axis, keepdims=True); e = np.exp(x); return e / e.sum(axis, keepdims=True)


def lse(x, axis=-1):
    mx = x.max(axis, keepdims=True); return (mx + np.log(np.exp(x - mx).sum(axis, keepdims=True))).squeeze(axis)


def draw(rng, probs):
    c = probs.cumsum(-1); u = rng.random(probs.shape[:-1] + (1,)) * c[..., -1:]
    return (c < u).sum(-1).clip(max=probs.shape[-1] - 1)


def onehot_err(p, idx):
    """e_idx - p along the last axis."""
    g = -p.copy(); np.put_along_axis(g, idx[..., None], np.take_along_axis(g, idx[..., None], -1) + 1, -1); return g


def code_table(rng, S, n_parent, positions, m, eps):
    """p(child at position | parent): S, n_parent, positions, n_parent*m."""
    v = n_parent * m
    P = np.full((S, n_parent, positions, v), eps / v)
    for n in range(S):
        for j in range(positions):
            c = rng.permutation(v).reshape(n_parent, m)
            for a in range(m): P[n, np.arange(n_parent), j, c[:, a]] += (1 - eps) / m
    return P


def block_ll(logP1, x):
    """logP1: S,U1,s1,v0 ; x: S,B,s2,s1 -> S,B,s2,U1."""
    S, U1, s1, v0 = logP1.shape
    n = np.arange(S)[:, None, None, None, None]; u = np.arange(U1)[None, None, None, :, None]; i = np.arange(s1)[None, None, None, None, :]
    return logP1[n, u, i, x[:, :, :, None, :]].sum(-1)


def tree_ll(logP2, lb, logpz):
    """logP2: S,U2,s2,U1 ; lb: S,B,s2,U1 ; logpz: S,U2 -> log p(x) (S,B), log p(z, x) (S,B,U2)."""
    lz = lse(logP2[:, None] + lb[:, :, None], -1).sum(-1) + logpz[:, None]
    return lse(lz, -1), lz


class World:
    def __init__(self, rng, S, K, s2, m2, s1, m1, eps):
        self.S, self.K, self.s2, self.s1, self.v1, self.v0 = S, K, s2, s1, K * m2, K * m2 * m1
        self.P2 = code_table(rng, S, K, s2, m2, eps)  # S,K,s2,v1
        P1 = code_table(rng, S, self.v1, s1, m1, eps)  # S,v1,s1,v0
        self.P1 = P1
        self.lP2, self.lP1, self.lpz = np.log(self.P2), np.log(P1), np.full((S, K), -np.log(K))

    def sample(self, rng, B):
        S = self.S; n = np.arange(S)[:, None]
        z = rng.integers(self.K, size=(S, B))
        a = draw(rng, self.P2[n, z])  # S,B,s2
        x = draw(rng, self.P1[n[:, :, None], a])  # S,B,s2,s1
        return z, a, x

    def logp(self, x): return tree_ll(self.lP2, block_ll(self.lP1, x), self.lpz)[0]


class Learner:
    def __init__(self, rng, w: World, sigma0, floor):
        S, K, s2, s1, v1, v0 = w.S, w.K, w.s2, w.s1, w.v1, w.v0
        self.w, self.floor, self.rng = w, floor, rng
        self.W2 = sigma0 * rng.standard_normal((S, K, s2, v1)); self.W1 = sigma0 * rng.standard_normal((S, v1, s1, v0))
        A1 = 1 + 0.1 * rng.random((S, v1, s1, v0)); self.A1 = A1 / A1.sum(-1, keepdims=True)
        A2 = 1 + 0.1 * rng.random((S, K, s2, v1)); self.A2 = A2 / A2.sum(-1, keepdims=True)
        self.B1 = np.zeros((S, s1, v0, v1)); self.b1 = np.zeros((S, v1)); self.B2 = np.zeros((S, s2, v1, K)); self.b2 = np.zeros((S, K))
        self.ess = []

    # writer
    def logs(self): return np.log(softmax(self.W2)), np.log(softmax(self.W1))

    def logpW(self, x):
        l2, l1 = self.logs(); return tree_ll(l2, block_ll(l1, x), self.w.lpz)

    def write(self, rng, B, T=1.0):
        S = self.w.S; n = np.arange(S)[:, None]
        z = rng.integers(self.w.K, size=(S, B))
        a = draw(rng, softmax(self.W2 / T)[n, z]); x = draw(rng, softmax(self.W1 / T)[n[:, :, None], a])
        return z, a, x

    def update_writer(self, z, a, x, wgt, eta):
        """Delta rule at both levels toward (z -> a, a -> x), each string weighted by wgt (S,B)."""
        S, B = z.shape; n = np.arange(S)[:, None]
        g2 = onehot_err(softmax(self.W2)[n, z], a) * wgt[..., None, None]  # S,B,s2,v1
        np.add.at(self.W2, (np.broadcast_to(n, z.shape), z), eta * g2)
        g1 = onehot_err(softmax(self.W1)[n[:, :, None], a], x) * wgt[..., None, None, None]  # S,B,s2,s1,v0
        np.add.at(self.W1, (np.broadcast_to(n[:, :, None], a.shape), a), eta * g1)

    # reader A
    def logrA(self, x): return tree_ll(np.log(self.A2), block_ll(np.log(self.A1), x), self.w.lpz)

    def readA(self, rng, x, eta):
        S, B, s2, s1 = x.shape; n = np.arange(S)[:, None]
        lb = block_ll(np.log(self.A1), x)  # S,B,s2,U1
        a = draw(rng, softmax(lb))  # sampled WTA per block
        xb = x.reshape(S, B * s2, s1); ab = a.reshape(S, B * s2)
        tgt = np.zeros(xb.shape + (self.w.v0,)); np.put_along_axis(tgt, xb[..., None], 1.0, -1)
        np.add.at(self.A1, (np.broadcast_to(n, ab.shape), ab), eta * (tgt - self.A1[n, ab]))
        self.A1 = (1 - self.floor) * self.A1 + self.floor / self.w.v0
        n3 = np.arange(S)[:, None, None, None]; u = np.arange(self.w.K)[None, None, :, None]; j = np.arange(s2)[None, None, None, :]
        lz = np.log(self.A2)[n3, u, j, a[:, :, None, :]].sum(-1)  # S,B,K
        z = draw(rng, softmax(lz))
        tgt2 = np.zeros((S, B, s2, self.w.v1)); np.put_along_axis(tgt2, a[..., None], 1.0, -1)
        np.add.at(self.A2, (np.broadcast_to(n, z.shape), z), eta * (tgt2 - self.A2[n, z]))
        self.A2 = (1 - self.floor) * self.A2 + self.floor / self.w.v1
        return z, a

    # reader B (sleep)
    def qB1(self, x):
        S, B, s2, s1 = x.shape; n = np.arange(S)[:, None, None, None]; i = np.arange(s1)[None, None, None, :]
        return softmax(self.B1[n, i, x].sum(3) + self.b1[:, None, None, :])  # S,B,s2,v1

    def qB2(self, a):
        S, B, s2 = a.shape; n = np.arange(S)[:, None, None]; j = np.arange(s2)[None, None, :]
        return softmax(self.B2[n, j, a].sum(2) + self.b2[:, None, :])  # S,B,K

    def sleep(self, z, a, x, eta):
        S, B, s2, s1 = x.shape; n = np.arange(S)[:, None, None]
        e1 = onehot_err(self.qB1(x), a)  # S,B,s2,v1
        for i in range(s1): np.add.at(self.B1, (np.broadcast_to(n, a.shape), i, x[..., i]), eta * e1)
        self.b1 += eta * e1.mean((1, 2))
        e2 = onehot_err(self.qB2(a), z)  # S,B,K
        for j in range(s2): np.add.at(self.B2, (np.broadcast_to(n[:, :, 0], z.shape), j, a[:, :, j]), eta * e2)
        self.b2 += eta * e2.mean(1)


def step(L: Learner, arm, B, eta, twin=None, rngw=None):
    rng, w = L.rng, L.w
    if arm.startswith("mix"):
        _, sub, fr = arm.split(":"); arm = sub if rng.random() < float(fr) else "teacher"
    if arm in ("own", "own_fwd", "own_plain"):
        T = eta.get("T", 1.0) if arm == "own_fwd" else 1.0
        z, a, x = L.write(rng, B, T)
        if arm == "own_plain": wgt = np.ones(z.shape); e = eta["f"]
        else:
            lq = tree_ll(np.log(softmax(L.W2 / T)), block_ll(np.log(softmax(L.W1 / T)), x), w.lpz)[0]
            lr = L.logrA(x)[0] - lq
            if arm == "own":
                wgt = lr - lr.mean(1, keepdims=True); e = eta["p"]
            else:
                if eta.get("clip"): wgt = np.minimum(np.exp(lr), eta["clip"])
                else: wgt = np.exp(lr - lr.max(1, keepdims=True)); wgt = wgt / wgt.mean(1, keepdims=True)
                e = eta["f"]
                L.ess.append(wgt.mean(1) ** 2 / (wgt ** 2).mean(1))
        L.update_writer(z, a, x, wgt, e); L.sleep(z, a, x, eta["b"]); return
    if arm == "twin":
        step(twin, TWIN_RULE, B, eta); _, _, x = twin.write(twin.rng, B)
    else:
        _, _, x = w.sample(rngw, B)
    zA, aA = L.readA(rng, x, eta["a"])
    if arm == "exact":
        l2, l1 = L.logs(); lb = block_ll(l1, x); _, lz = tree_ll(l2, lb, w.lpz)
        zh = draw(rng, softmax(lz)); n = np.arange(w.S)[:, None]
        ah = draw(rng, softmax(l2[n, zh] + lb))
    elif arm == "wired":
        zh, ah = zA, aA
    else:
        ah = draw(rng, L.qB1(x)); zh = draw(rng, L.qB2(ah))
    L.update_writer(zh, ah, x, np.ones(zh.shape), eta["w"])
    zs, as_, xs = L.write(rng, B); L.sleep(zs, as_, xs, eta["b"])


def nmi(zt, zr, K, U):
    S = zt.shape[0]; J = np.zeros((S, K, U))
    for n in range(S): np.add.at(J[n], (zt[n], zr[n]), 1)
    J /= J.sum((1, 2), keepdims=True); pz = J.sum(2, keepdims=True); pu = J.sum(1, keepdims=True)
    return (J * (np.log(J + 1e-30) - np.log(pz * pu + 1e-30))).sum((1, 2)) / np.log(K)


def evaluate(L: Learner, ev):
    w = L.w; z, a, x, lps = ev
    lW = L.logpW(x)[0]; lA = L.logrA(x)[0]
    zw, aw, xw = L.write(np.random.default_rng(7), x.shape[1])
    rev = (L.logpW(xw)[0] - w.logp(xw)).mean(1)
    zA = L.logrA(x)[1].argmax(-1); zB = L.qB2(L.qB1(x).argmax(-1)).argmax(-1)
    # shallow loss: KL between the teacher's and the writer's single-block marginals, averaged over slots (exact)
    blocks = np.stack(np.meshgrid(*[np.arange(w.v0)] * w.s1, indexing="ij"), -1).reshape(1, -1, 1, w.s1)
    blocks = np.broadcast_to(blocks, (w.S, blocks.shape[1], 1, w.s1))
    l2, l1 = L.logs()
    lbs, lbw = block_ll(w.lP1, blocks)[:, :, 0], block_ll(l1, blocks)[:, :, 0]  # S,N,v1
    kb = 0
    for j in range(w.s2):
        ps = lse(lbs + np.log(w.P2[:, :, j].mean(1))[:, None], -1); pw = lse(lbw + np.log(np.exp(l2[:, :, j]).mean(1))[:, None], -1)
        kb = kb + (np.exp(ps) * (ps - pw)).sum(1) / w.s2
    return dict(kl_block=kb, kl_fwd=(lps - lW).mean(1), kl_rev=rev, kl_A=(lps - lA).mean(1), readA=nmi(z, zA, w.K, w.K), readB=nmi(z, zB, w.K, w.K))


def run(args):
    rngw = np.random.default_rng(args.seed)
    w = World(rngw, args.worlds, args.K, args.s2, args.m2, args.s1, args.m1, args.eps)
    z, a, x = w.sample(np.random.default_rng([args.seed, 99]), args.n_eval); ev = (z, a, x, w.logp(x))
    eta = dict(a=args.eta_a, w=args.eta_w, b=args.eta_b, p=args.eta_p, f=args.eta_f or args.eta_w, T=args.temp, clip=args.clip)
    mk = lambda k: Learner(np.random.default_rng([args.seed, k]), w, args.sigma0, args.floor)
    L, twin = mk(1), mk(2)
    ck = sorted(set(int(c) for c in args.checks)); curves = {}
    hist = [(0, evaluate(L, ev))]; t = 0
    for c in [c for c in ck if 0 < c <= args.watch]:
        while t < c:
            st = rngw.bit_generator.state; step(L, "teacher", args.B, eta, rngw=rngw)
            rngw.bit_generator.state = st; step(twin, "teacher", args.B, eta, rngw=rngw); t += args.B
        hist.append((t, evaluate(L, ev)))
    curves["watch"] = hist
    for arm in tqdm(args.arms, desc="arms", leave=False):
        L2, tw2 = copy.deepcopy(L), copy.deepcopy(twin)
        L2.rng = np.random.default_rng([args.seed, 10, sum(map(ord, arm))]); tw2.rng = np.random.default_rng([args.seed, 20])
        rw = np.random.default_rng([args.seed, 30]); t = 0; hist = [(0, evaluate(L2, ev))]
        for c in [c for c in ck if 0 < c <= args.cont]:
            while t < c: step(L2, arm, args.B, eta, twin=tw2, rngw=rw); t += args.B
            hist.append((t, evaluate(L2, ev)))
        curves[arm] = hist
    return curves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--worlds", type=int, default=8)
    ap.add_argument("--K", type=int, default=4); ap.add_argument("--s2", type=int, default=4); ap.add_argument("--m2", type=int, default=2)
    ap.add_argument("--s1", type=int, default=3); ap.add_argument("--m1", type=int, default=2); ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--floor", type=float, default=1e-4); ap.add_argument("--sigma0", type=float, default=0.01)
    ap.add_argument("--eta_a", type=float, default=0.05); ap.add_argument("--eta_w", type=float, default=0.1)
    ap.add_argument("--eta_b", type=float, default=0.1); ap.add_argument("--eta_p", type=float, default=0.03); ap.add_argument("--eta_f", type=float, default=None); ap.add_argument("--temp", type=float, default=1.0); ap.add_argument("--clip", type=float, default=None)
    ap.add_argument("--B", type=int, default=8); ap.add_argument("--n_eval", type=int, default=2048)
    ap.add_argument("--watch", type=int, default=1024); ap.add_argument("--cont", type=int, default=8192)
    ap.add_argument("--checks", type=float, nargs="+", default=[0, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768])
    ap.add_argument("--arms", nargs="+", default=["own", "own_fwd", "teacher", "exact", "wired", "mix:own_fwd:0.5"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args(); t0 = time.time()
    curves = run(args)
    flat = {}
    for arm, hist in curves.items():
        flat[f"{arm}/t"] = np.array([h[0] for h in hist])
        for k in hist[0][1]: flat[f"{arm}/{k}"] = np.stack([h[1][k] for h in hist])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True); np.savez(args.out, **flat, args=str(vars(args)))
    for arm, hist in curves.items():
        print(arm, " ".join(f"{h[0]}:{np.median(h[1]['kl_fwd']):.2f}/{np.median(h[1]['kl_rev']):.2f}/A{np.median(h[1]['kl_A']):.2f}/rA{np.median(h[1]['readA']):.2f}/rB{np.median(h[1]['readB']):.2f}" for h in hist))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
