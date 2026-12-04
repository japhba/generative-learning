"""The 8 Nov pilot (practice_rhm_wta.py) taken further: a reader that learns bottom-up from world strings by its own local
rule, never through the generator, verifies strings; the generator learns from the reader's codes (watching) and from
verified practice.

World: RHM (practice_rhm.RHM). Level k = 0 (root) .. L (leaves).

Reader. S units, one population per level k < L: a unit has a factorised prototype P[k][a, j, :] over the code of child
slot j; a node's S unit is the best match of its children's codes (hard winner), and the node is verified if that match
has probability >= tau (geometric mean over slots) and its children are verified.
  --s_rule instar   the pilot's rule: the winner's prototype moves towards the children's codes; flat units win new patterns.
  --s_rule recruit  a pattern of verified children that no unit matches is stored at once in the least used unit; matched
                    patterns refine their unit.
C units (--merge, levels 1 .. L-1): the code a node passes upward. Every S unit starts with a C unit of its own. S unit a
keeps its sibling context Bs[k][a, slot, sibling's S unit], C unit z that of all its S units, B[k][z, slot, .]. The synapse
from a to z has two Hebbian parts: W[k][z, a] follows the log of z's context expectation while a is active, V[k][z, a] the
log of a's context expectation while z is active. a passes its node to the C unit with the largest W + V +
gamma * log(usage): S units whose sibling contexts predict each other (the productions of one symbol) end up in one C unit,
and a symbol whose contexts are only a subset of another's stays apart. Without --merge a node passes its S unit upward
(the pilot's reader).

Generator: root -> S unit; S unit -> one code per child slot; with --merge, code (C unit) -> S unit. --rule delta is the
pilot's rule (softmax logits, gradient averaged over all nodes of the batch); unit divides by the number of nodes of the
unit instead; outstar is a running average of the unit's children (the reader's instar, transposed).

Arms. Every update: one batch of world strings (the reader learns, the generator fits the reader's codes), then
  watch        nothing else
  own          own strings with their generating codes, each node signed by (verified - running mean): the pilot's practice
  own_pos/neg  the same with only the verified / only the refused nodes counted
  own_strict   own strings credited by the reader's codes instead of the generating codes
  twin         strings of a second learner (same world, other start, practising on its own strings), read by the reader
  twin_strict  the same with a twin that credits its own strings by reading
  foreign      world strings with one node broken so often that their validity per height equals that of own strings
  x2           a second batch of world strings
With --offline T: watching only until update T; afterwards no world strings and a frozen reader, except in arm teacher
(watching goes on) and foreign (broken world strings); arm none does nothing.
--novelty C: which S unit a verified node chose counts as much as the reader's unit for it is rarer in practice than it was
on world strings (ratio of two running shares, capped at C), minus the running mean of that weight (--nobase: not
subtracted); what the unit wrote below it keeps the plain verdict.
Usage: python practice_rhm_ctx.py --L 3 --updates 20000 --tag NAME"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
from tqdm.auto import tqdm

from practice_rhm import RHM, nmi, onehot, sample_cat, softmax
from practice_rhm_wta import corrupt


def row_update(G, u, tgt, w, lr, rule, floor=1e-4):
    """Rows G[u] (logits) towards targets tgt with node weights w."""
    Ku, Kt = G.shape; w = np.ones(len(u)) if w is None else w
    P = softmax(G); E = np.zeros((Ku, Kt)); np.add.at(E, (u, tgt), w); grad = E - np.bincount(u, w, Ku)[:, None] * P
    if rule == "delta": return G + lr * grad / len(u)
    cnt = np.bincount(u, minlength=Ku); act = cnt > 0; G = G.copy()
    if rule == "unit": G[act] += lr * grad[act] / cnt[act, None]; return G
    Pn = np.clip(P[act] + lr * grad[act] / cnt[act, None], floor / Kt, None); G[act] = np.log(Pn / Pn.sum(-1, keepdims=True)); return G


class Gen:
    def __init__(self, Kp, Kc, s, rng, a):
        self.L, self.s, self.Kp, self.Kc, self.merge, self.rule, self.lr = len(Kp), s, Kp, Kc, a.merge, a.rule, a.lr
        self.g0 = np.zeros(Kp[0]); self.G = [a.init * rng.standard_normal((s, Kp[k], Kc[k + 1])) for k in range(self.L)]
        self.H = [None] + [a.init * rng.standard_normal((Kc[k], Kp[k])) for k in range(1, self.L)]

    def dream(self, n, rng):
        """S units p[k] and codes c[k] of every node; c[L] are the tokens."""
        p = [sample_cat(softmax(np.broadcast_to(self.g0, (n, 1, self.Kp[0]))), rng)]; c = [p[0]]
        for k in range(self.L):
            c.append(np.stack([sample_cat(softmax(self.G[k][j][p[k]]), rng) for j in range(self.s)], -1).reshape(n, -1))
            if k + 1 < self.L: p.append(sample_cat(softmax(self.H[k + 1][c[k + 1]]), rng) if self.merge else c[k + 1])
        return p, c

    def fit(self, p, c, w=None, wc=None):
        """Node weights w[k] for what a unit writes below it; wc[k] (default w) for which S unit is chosen (root prior, code -> S unit)."""
        ww = lambda w, k: None if w is None else w[k].reshape(-1).astype(float); wc = w if wc is None else wc
        self.g0 = row_update(self.g0[None], np.zeros(p[0].size, int), p[0].reshape(-1), ww(wc, 0), self.lr, self.rule)[0]
        for k in range(self.L):
            u = p[k].reshape(-1); ch = c[k + 1].reshape(-1, self.s)
            for j in range(self.s): self.G[k][j] = row_update(self.G[k][j], u, ch[:, j], ww(w, k), self.lr, self.rule)
            if self.merge and k >= 1: self.H[k] = row_update(self.H[k], c[k].reshape(-1), u, ww(wc, k), self.lr, self.rule)

    def loglik(self, x):
        beta, logz = onehot(x, self.Kc[-1]), np.zeros(len(x))
        for k in reversed(range(self.L)):
            b = beta.reshape(len(x), -1, self.s, self.Kc[k + 1]); msg = 1.0
            for j in range(self.s): msg = msg * (b[:, :, j] @ softmax(self.G[k][j]).T)
            if self.merge and k >= 1: msg = msg @ softmax(self.H[k]).T
            z = msg.sum(-1); logz += np.log(z).sum(1); beta = msg / z[..., None]
        return logz + np.log(beta[:, 0] @ softmax(self.g0))


class Reader:
    def __init__(self, Kp, Kc, s, rng, a, eps=1e-3):
        self.L, self.s, self.Kp, self.Kc, self.a, self.eps = len(Kp), s, Kp, Kc, a, eps
        self.P = []
        for k in range(self.L): P = 1 + 0.05 * rng.random((Kp[k], s, Kc[k + 1])); self.P.append(P / P.sum(-1, keepdims=True))
        self.use = [np.zeros(Kp[k]) for k in range(self.L)]
        self.pool = [None] + [np.arange(Kp[k]) for k in range(1, self.L)]
        if a.merge:
            self.B = [None] + [np.full((Kp[k], s, Kp[k]), 1 / Kp[k]) for k in range(1, self.L)]; self.Bs = [None] + [b.copy() for b in self.B[1:]]
            self.W = [None] + [np.where(np.eye(Kp[k], dtype=bool), -np.log(Kp[k]), a.w0) for k in range(1, self.L)]; self.V = [None] + [w.copy() for w in self.W[1:]]
            self.usec = [None] + [np.full(Kp[k], 1 / Kp[k]) for k in range(1, self.L)]

    def read(self, x):
        """S units p[k], codes c[k] (c[L] = x) and verification ok[k] of every node, bottom-up."""
        n, L, s = len(x), self.L, self.s; p, c, ok, loc = [None] * L, [None] * L + [x], [None] * L + [np.ones(x.shape, bool)], [None] * L
        for k in reversed(range(L)):
            ch = c[k + 1].reshape(n, -1, s); lP = np.log(self.P[k]); S = sum(lP[:, j, :][:, ch[..., j]] for j in range(s)).transpose(1, 2, 0)
            p[k] = S.argmax(-1); loc[k] = np.take_along_axis(S, p[k][..., None], -1)[..., 0] >= s * np.log(self.a.tau)
            ok[k] = loc[k] & ok[k + 1].reshape(n, -1, s).all(-1); c[k] = self.pool[k][p[k]] if self.a.merge and k >= 1 else p[k]
        self.loc = loc
        return p, c, ok

    def learn(self, x):
        p, c, ok = self.read(x); s = self.s
        for k in range(self.L):
            a = p[k].ravel(); ch = c[k + 1].reshape(-1, s); Kp, Kc = self.Kp[k], self.Kc[k + 1]
            good = np.ones(len(a), bool) if self.a.s_rule == "instar" else self.loc[k].ravel() & ok[k + 1].reshape(-1, s).all(-1)
            cnt = np.bincount(a[good], minlength=Kp); won = cnt > 0
            for j in range(s):
                M = np.zeros((Kp, Kc)); np.add.at(M, (a[good], ch[good, j]), 1); self.P[k][won, j] += self.a.eta * (M[won] / cnt[won, None] - self.P[k][won, j])
            self.use[k] += self.a.eta_u * (cnt / len(a) - self.use[k])
            if self.a.s_rule == "instar": self.P[k] = (1 - self.eps) * self.P[k] + self.eps / Kc
            else:
                self.P[k][won] = (1 - self.eps) * self.P[k][won] + self.eps / Kc
                new = ok[k + 1].reshape(-1, s).all(-1) & ~self.loc[k].ravel()
                if new.any():
                    pat, num = np.unique(ch[new], axis=0, return_counts=True); order = np.argsort(-num); free = np.argsort(self.use[k] + won, kind="stable")[:(~won).sum()]
                    for i, u in zip(order, free):
                        self.P[k][u] = self.eps / Kc; self.P[k][u, np.arange(s), pat[i]] += 1 - self.eps; self.use[k][u] = self.a.eta_u * num[i] / len(a)
                        if self.a.merge and k >= 1: self.release(k, u)
            if self.a.merge and k >= 1: self.context(k, p[k], ok[k])
        return p, c, ok

    def release(self, k, u):
        """S unit u holds a new pattern: it starts in a C unit of its own again."""
        z = self.pool[k][u]
        if (self.pool[k] == z).sum() > 1: empty = np.setdiff1d(np.arange(self.Kp[k]), self.pool[k]); z = empty[np.argmin(self.usec[k][empty])]
        self.pool[k][u] = z
        for T in (self.W[k], self.V[k]): T[:, u] = self.a.w0; T[z, :] = self.a.w0; T[z, u] = -np.log(self.Kp[k])
        self.B[k][z] = 1 / self.Kp[k]; self.Bs[k][u] = 1 / self.Kp[k]; self.usec[k][z] = 1 / self.Kp[k]

    def context(self, k, pk, okk):
        """C units of level k: sibling context of verified nodes."""
        s, Kp, e = self.s, self.Kp[k], self.a.eta_c; q = pk.reshape(len(pk), -1, s); v = okk.reshape(len(pk), -1, s).all(-1)
        if not v.any(): return
        C = np.zeros((Kp, s, Kp))
        for j in range(s): np.add.at(C, (q[v][:, j], j, q[v][:, (j + 1) % s]), 1)
        npr = C.sum((1, 2)); act = npr > 0; Cz = np.zeros((Kp, s, Kp)); np.add.at(Cz, self.pool[k], C); nz = Cz.sum(-1); zact = nz.sum(1) > 0
        self.W[k][:, act] += e * (np.einsum("zjq,ajq->za", np.log(self.B[k]), C[act]) / npr[act] - self.W[k][:, act])
        self.V[k][zact] += e * (np.einsum("zjq,ajq->za", Cz[zact], np.log(self.Bs[k])) / nz.sum(1)[zact, None] - self.V[k][zact])
        for T, cn in ((self.B[k], Cz), (self.Bs[k], C)):
            n = cn.sum(-1); on = n > 0; T[on] += e * (cn[on] / n[on][:, None] - T[on]); T[:] = (1 - self.eps) * T + self.eps / Kp
        self.usec[k] = np.maximum(self.usec[k] + e * (nz.sum(1) / nz.sum() - self.usec[k]), 1e-9)
        self.pool[k] = (self.W[k] + self.V[k] + self.a.gamma * np.log(self.usec[k])[:, None]).argmax(0)


class Learner:
    def __init__(self, a, seed, world):
        Kp = [a.nc * a.m * a.kappa] + [a.v * a.m * a.kappa] * (a.L - 1); Kc = [Kp[0]] + Kp[1:] + [a.v]
        self.a, self.world, self.L = a, world, a.L
        self.gen = Gen(Kp, Kc, a.s, np.random.default_rng(1000 + seed), a); self.reader = Reader(Kp, Kc, a.s, np.random.default_rng(3000 + seed), a)
        self.base = np.zeros(a.L); self.basec = np.zeros(a.L); self.seen = None

    def watch(self, rng):
        p, c, _ = self.reader.learn(self.world.sample(self.a.batch, rng)[-1]); self.gen.fit(p, c)

    def signed(self, p, c, ok, pr, part="all"):
        """Fit codes (p, c) with every node signed by its verdict minus the running mean. With --novelty the choice of a
        verified node's S unit counts as much as its reader unit pr is rarer in practice than it was on world strings (ratio
        of two running shares, capped); what the unit wrote below it keeps the plain verdict."""
        w = [(ok[k] - self.base[k]) * dict(all=1, pos=ok[k], neg=~ok[k])[part] for k in range(self.L)]
        self.base += 0.01 * (np.array([ok[k].mean() for k in range(self.L)]) - self.base); wc = None
        if self.a.novelty:
            if self.seen is None: self.seen = [u.copy() for u in self.reader.use]
            wc = []
            for k in range(self.L):
                self.seen[k] += self.a.eta_u * (np.bincount(pr[k].ravel(), minlength=len(self.seen[k])) / pr[k].size - self.seen[k])
                r = ok[k] * np.minimum(self.reader.use[k][pr[k]] / np.maximum(self.seen[k][pr[k]], 1e-9), self.a.novelty)
                wc.append(r - (0 if self.a.nobase else self.basec[k])); self.basec[k] += 0.01 * (r.mean() - self.basec[k])
        self.gen.fit(p, c, w, wc)

    def practise(self, rng, strict=False, part="all"):
        p, c = self.gen.dream(self.a.batch, rng); pr, cr, ok = self.reader.read(c[-1])
        self.signed(*((pr, cr) if strict else (p, c)), ok, pr, part); return c[-1]

    def study(self, x):
        """Strings from elsewhere, credited by the reader's codes."""
        p, c, ok = self.reader.read(x); self.signed(p, c, ok, p)


def broken(world, own, rng):
    """World strings in which one node is broken, with the same share of strings failing first at each height as in `own`."""
    par = world.parses(own); first = np.where(par.all(1), 0, (~par).argmax(1) + 1); tree = world.sample(len(own), rng); X = tree[-1].copy()
    for h in range(1, world.L + 1):
        i = first == h
        if i.any(): Xb, has, _ = corrupt(world, [t[i] for t in tree], h, rng); X[i] = np.where(has[:, None], Xb, X[i])
    return X


def evaluate(world, ln, rng, n):
    tree = world.sample(n, rng); p, c, ok = ln.reader.read(tree[-1]); L = world.L; ar = np.arange(n); ver = []
    for h in range(1, L + 1):
        k = L - h; Xb, has, j = corrupt(world, tree, h, rng); okb = ln.reader.read(Xb)[2]
        ver.append(float(ok[k][ar, j][has].mean() - okb[k][ar, j][has].mean()))
    own = ln.gen.dream(n, rng)[1][-1]; oko = ln.reader.read(own)[2]
    return dict(kl=float(-world.entropy() - ln.gen.loglik(tree[-1]).mean()), valid=[float(z) for z in world.valid(own)], verify=ver,
                nmi=[nmi(c[k].ravel(), tree[k].ravel()) for k in reversed(range(L))], verified_world=[float(ok[k].mean()) for k in reversed(range(L))],
                verified_own=[float(oko[k].mean()) for k in reversed(range(L))], codes=[int(len(np.unique(c[k]))) for k in reversed(range(L))])


def run(job):
    a, arm, seed = job
    rng = np.random.default_rng(seed); world = RHM(a.v, a.nc, a.m, a.s, a.L, rng); rng = np.random.default_rng(2000 + seed)
    me = Learner(a, seed, world); twin = Learner(a, seed + 500, world) if arm.startswith("twin") else None; curve = []
    for t in tqdm(range(a.updates + 1), desc=f"{arm} seed {seed}", leave=False, mininterval=10):
        if t % a.every == 0: curve.append(dict(t=t, **evaluate(world, me, rng, a.eval_n)))
        late = a.offline > 0 and t >= a.offline
        if not late or arm == "teacher":
            for _ in range(2 if arm == "x2" else 1): me.watch(rng)
            if twin: twin.watch(rng)
        if a.offline and not late: continue
        if arm == "own": me.practise(rng)
        elif arm in ("own_pos", "own_neg"): me.practise(rng, part=arm[4:])
        elif arm == "own_strict": me.practise(rng, strict=True)
        elif arm in ("twin", "twin_strict"): me.study(twin.practise(rng, strict=arm == "twin_strict"))
        elif arm == "foreign": me.study(broken(world, me.gen.dream(a.batch, rng)[1][-1], rng))
    return dict(arm=arm, seed=seed, curve=curve)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v", type=int, default=8); ap.add_argument("--nc", type=int, default=8); ap.add_argument("--m", type=int, default=2)
    ap.add_argument("--s", type=int, default=2); ap.add_argument("--L", type=int, default=3); ap.add_argument("--kappa", type=int, default=2)
    ap.add_argument("--init", type=float, default=0.5); ap.add_argument("--lr", type=float, default=0.5); ap.add_argument("--rule", default="delta", choices=["delta", "unit", "outstar"])
    ap.add_argument("--batch", type=int, default=64); ap.add_argument("--eta", type=float, default=0.1); ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--s_rule", default="instar", choices=["instar", "recruit"]); ap.add_argument("--eta_u", type=float, default=0.05)
    ap.add_argument("--merge", action="store_true"); ap.add_argument("--eta_c", type=float, default=0.1); ap.add_argument("--gamma", type=float, default=0.3); ap.add_argument("--w0", type=float, default=-12.0)
    ap.add_argument("--updates", type=int, default=20000); ap.add_argument("--every", type=int, default=250); ap.add_argument("--eval_n", type=int, default=2000)
    ap.add_argument("--novelty", type=float, default=0.0, help="cap of the novelty weight (0: plain verdict)"); ap.add_argument("--nobase", action="store_true", help="novelty weight without its running mean subtracted"); ap.add_argument("--offline", type=int, default=0); ap.add_argument("--seeds", type=int, default=4); ap.add_argument("--arms", default="watch,own,own_strict,twin,foreign,x2")
    ap.add_argument("--workers", type=int, default=24); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    out = Path("/var/tmp/jbauer/generative_practice_rhm_ctx") / f"{a.tag}_L{a.L}_{time.strftime('%Y%m%d_%H%M%S')}"; out.mkdir(parents=True)
    jobs = [(a, arm, seed) for arm in a.arms.split(",") for seed in range(a.seeds)]
    with ProcessPoolExecutor(a.workers) as ex: res = list(tqdm(ex.map(run, jobs), total=len(jobs), desc="runs"))
    json.dump(dict(args=vars(a), results=res), open(out / "results.json", "w")); print(out)


if __name__ == "__main__": main()
