"""Read-back contrast in a network: the learner of readback_contrast.py with dense layers in place of the given wiring.

World: T independent noisy Z_3 trees of depth D side by side (judged_wake_sleep.World; T = 1: one tree). Singles and pairs of tokens are
uniform, a level's rule shows only in triples.

Learner: D layers of winner-take-all groups (K = 9 units, one active), as many groups per layer as the world has (`--sizes` overrides).
Every group is connected to every group of the layer below; which groups belong together is not given. Writer weights V[l][g, k, j, h]
(unit k of group g, layer l + 1, to unit h of group j of the layer below) and a bias c[l][j, h]; reader weights U[l][j, h, g, k] of its own
and a bias bU[l][g, k]. Tokens are the groups of layer 0 (3 units).
    write   the top groups draw a unit uniformly; every group below draws from softmax_h(c[j, h] + sum_g V[g, k_g, j, h]).
    read    one pass upward, a drawn unit per group: softmax_k(bU[g, k] + sum_j U[j, h_j, g, k]).
One local statistic per synapse, the wake step of a string as read: stat = < pre (post - predicted) >, with pre the unit read in the upper
layer, post the unit read in the lower layer (tokens: as given) and predicted the writer's probability of post given the units read above.

    wake       dV = lr stat(teacher strings). The reader takes the writer's step on its own weights (dU = dV transposed).
    cws_sym    dV = lr (stat(teacher strings) - stat(own samples, their tokens read back)); the reader takes the same step.
               `cws_symi`: reader and writer start independently. `cws_sym_twin`: the second term is read from the samples of a twin
               (another start) that runs cws_sym on its own samples alongside (rows `...|twin`: the twin itself).
    ws         classic wake-sleep: dV = lr stat(teacher strings); the reader learns from dreams, toward the units that wrote (delta rule).
    cws_sleep  the writer's step of cws_sym; the reader learns as in ws, from the units that wrote the own samples (the one arm besides
               ws that uses the writing state).
    exact      dV = lr x the exact likelihood gradient on teacher strings (posterior by enumeration; small networks only).
    rwsP       reweighted wake-sleep (Bornschein and Bengio 2015), the cure for a poor reader that needs no own sample in the writer's
               step: P readings of every teacher string, weighted by p_W(x, h) / q_R(h | x) and normalized per string; the reader learns
               from dreams as in ws. `rwswwP`: the reader learns from the same weighted readings instead (no own sample at all).
`--gamma`: every bundle of weights between a group and a group of the layer below has a gain, drawn once (log-normal, width gamma, the
largest of a group set to 1) and shared by the units of the group; weight = gain x variable, so start and step size scale with it.
`--rb`: the statistic is averaged over the unit of the upper group instead of taken at the drawn unit: stat = < q(pre) (post - predicted with
pre in place of the group's drawn unit, the other groups as drawn) >, with q the reader's probability of pre. Same mean, less noise; where
every child has one parent it is the statistic of the tree learner (readback_contrast.py). `--decay`: every weight shrinks by lr x decay per
step (a Gaussian prior on the weights, writer and reader alike).
`--lc`: local receptive fields in place of dense layers. Every layer has a group at every offset; the group at offset j of layer l + 1
sees the groups j, j + 3^l, j + 2 x 3^l of the layer below (three adjacent tokens in the first layer). Which offsets carry a rule is not
given: of the windows of three tokens only every third one is a triple of the world. `--lc 2`: the top layer stays dense (`--lc 1`: local as well, so the top group sees its three children of the tree and nothing else).
Biases: c keeps every unit of a group written equally often (its use in a batch the writer writes on its own; these strings are not read
and not counted), bU keeps every unit read equally often (from own samples where they are read, else from teacher strings). `ws` learns
bU by Sleep. A stored set of N teacher strings (`--N`) replaces fresh ones; it is drawn once per seed and shared by all arms.

Scores. Population loss KL(p_star || p_W): exact by enumeration where the hidden layers have at most 6561 x 81 configurations, else by
importance sampling (S readings per string of every hidden layer but the top one, which is summed out exactly; an upper bound in the mean;
`loss_lo`: the same from an eighth of the readings). The reader is the proposal: where its weights carry noise the estimate is far too
high (run M0: 0.77 against a counted 0.056). `--n_hist`: the loss with the writer's law counted from own samples, no reader involved
(`loss_h`, at most 9 tokens; `loss_b` with more tokens: mean over the blocks of 9 tokens, without what ties the blocks).
Rule strengths in own samples (`--n_rule` of them) without any use of the learner's units: valid triples at every level with a group's class decoded from its
tokens as first - second, relative to teacher strings. Reading: information between the unit read in a learner group and the state of a
world group. Wiring: for every child its strongest parent, and whether the three children of a world group share one.

    python readback_net.py check                                                   # planted solutions against the tree code
    python readback_net.py mix --tag N2 --D 2 --a 0.925 0.95 --seeds 0 16         # blank start, by own share
    python readback_net.py mix --tag L2 --D 2 --a 0.925 0.95 --lc 2 --keep        # local receptive fields, dense top; keep the weights at the end
"""
import argparse
import itertools
import json
import os
import re
from multiprocessing import Pool

os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
import numpy as np
from tqdm.auto import tqdm

import judged_wake_sleep as J
from readback_contrast import bad, done_rows, finish, resumable, save

Q, K = J.Q, J.K


def lse(u, axis):
    m = u.max(axis, keepdims=True); return (m + np.log(np.exp(u - m).sum(axis, keepdims=True))).squeeze(axis)


class Forest:
    """T independent trees side by side. Group G of level l + 1 has the children 3G, 3G + 1, 3G + 2 of the level below."""

    def __init__(self, D, a, T=1):
        self.w = J.World(D, a); self.D, self.a, self.T = D, tuple(a), T; self.n = [T * n for n in self.w.n]; self.n_tok = T * Q ** D

    def sample(self, rng, B):
        parts = [self.w.sample(rng, B) for _ in range(self.T)]
        return [np.concatenate([p[0][l] for p in parts], 1) for l in range(self.D)], np.concatenate([p[1] for p in parts], 1)

    def loglik(self, x, G=None):
        pi = np.full(K, 1 / K); m = Q ** self.D
        return sum(J.loglik(x[:, t * m:(t + 1) * m], self.w.G if G is None else G, pi, self.w.n) for t in range(self.T))


def visible(x, D):
    """Share of valid triples at every level, from the tokens alone: token triples at level 1; above, triples of classes, a group's class
    decoded as first - second of what its children show."""
    B = len(x); c = x.reshape(B, -1, 3); out = []
    for l in range(D):
        out.append((c.sum(2) % Q == 0).mean()); c = (c[:, :, 0] - c[:, :, 1]) % Q
        if l < D - 1: c = c.reshape(B, -1, 3)
    return (3 * np.array(out) - 1) / 2


def written(r):
    """Strength of every level's rule relative to the world's, from the visible strengths relative to teacher strings: a level's visible
    strength also carries the squared strengths of the levels below it (its classes are decoded through them)."""
    w = []
    for l in range(len(r)):
        den = np.prod([w[j] ** (2 ** (l - j)) for j in range(l)]) if l else 1.
        w.append(float(r[l] / den) if den > 0.02 else 0.)
    return w


class Net:
    def __init__(self, w, rng, sigma=0.3, hc=0.5, eps=0.1, sizes=None, shared=True, gamma=0., lc=0, rb=False):
        self.w, self.D, self.hc, self.eps, self.rb = w, w.D, hc, eps, rb; nl = self.D - (lc == 2) if lc else 0   # number of layers with local receptive fields
        self.n = list(w.n if sizes is None else sizes)
        if lc: self.n = [w.n_tok - 3 ** (l + 1) + 1 for l in range(nl)] + self.n[nl:]             # a group at every offset
        self.m = [w.n_tok] + self.n[:-1]; self.S = [Q] + [K] * (self.D - 1)
        sg = [sigma * np.sqrt(3 / (3 if l < nl else m)) for l, m in enumerate(self.m)]            # the reader's summed input starts as in the tree learner
        self.V = [s * rng.standard_normal((n, K, m, S)) for s, n, m, S in zip(sg, self.n, self.m, self.S)]
        gain = [np.exp(gamma * rng.standard_normal((n, 1, m, 1))) for n, m in zip(self.n, self.m)]         # a gain per bundle (group, group below), shared by its units
        gain = [g / g.max(2, keepdims=True) for g in gain]
        for l in range(nl):                                                                       # local receptive fields: gain 1 inside the window, 0 outside
            gain[l][:] = 0.
            for c in range(3): gain[l][np.arange(self.n[l]), 0, np.arange(self.n[l]) + c * 3 ** l, 0] = 1.
        self.s2 = [g ** 2 for g in gain]                                                          # weight = gain x variable: start and step size scale with it
        self.V = [g * v for g, v in zip(gain, self.V)]
        self.U = [v.transpose(2, 3, 0, 1).copy() for v in self.V] if shared else [g.transpose(2, 3, 0, 1) * s * rng.standard_normal((m, S, n, K)) for g, s, n, m, S in zip(gain, sg, self.n, self.m, self.S)]
        self.c = [np.zeros((m, S)) for m, S in zip(self.m, self.S)]; self.bU = [np.zeros((n, K)) for n in self.n]
        self.win = [np.arange(n)[:, None] + 3 ** l * np.arange(3)[None] if l < nl else np.tile(np.arange(m), (n, 1)) for l, (n, m) in enumerate(zip(self.n, self.m))]   # children of every group

    def down(self, l, k): return self.c[l][None] + (np.eye(K)[k].reshape(len(k), -1) @ self.V[l].reshape(self.n[l] * K, -1)).reshape(len(k), self.m[l], self.S[l])

    def up(self, l, ch): return self.bU[l][None] + (np.eye(self.S[l])[ch].reshape(len(ch), -1) @ self.U[l].reshape(self.m[l] * self.S[l], -1)).reshape(len(ch), self.n[l], K)

    def write(self, rng, B):
        """Top-down. Returns the units that wrote (k[l][B, n_l]), the tokens, and how often every unit of every layer is written (use[l][m_l, S_l])."""
        k = [None] * self.D; k[-1] = rng.integers(K, size=(B, self.n[-1])); use = [None] * self.D
        for l in range(self.D - 1, -1, -1):
            P = J.softmax(self.down(l, k[l])); use[l] = P.mean(0); ch = J.draw(P, rng)
            if l: k[l - 1] = ch
        return k, ch, use

    def read(self, x, rng):
        kh, q, child = [], [], x
        for l in range(self.D): q.append(J.softmax(self.up(l, child))); kh.append(J.draw(q[-1], rng)); child = kh[-1]
        return kh, q

    def stat(self, l, k, ch, q):
        """< pre (post - predicted) > for the weights between layer l + 1 (units k as read, with probabilities q) and the layer below (units ch as read)."""
        B = len(k); lg = self.down(l, k)
        if not self.rb: return (np.eye(K)[k].reshape(B, -1).T @ (np.eye(self.S[l])[ch] - J.softmax(lg)).reshape(B, -1)).reshape(self.n[l], K, self.m[l], self.S[l]) / B
        idx = self.win[l]; n, w = idx.shape; Vw = self.V[l][np.arange(n)[:, None], :, idx]                                             # [n, w, K, S]: every group's weights to its children
        base = lg[:, idx] - Vw[np.arange(n)[None, :, None], np.arange(w)[None, None, :], k[:, :, None]]                                # [B, n, w, S]: logits without what the drawn unit of the group adds
        Eb = np.exp(base - base.max(-1, keepdims=True)).transpose(1, 2, 0, 3); EV = np.exp(Vw - Vw.max(-1, keepdims=True))             # predicted with unit k' in place: Eb EV / sum_h Eb EV
        R = q.transpose(1, 0, 2)[:, None] / np.matmul(Eb, EV.transpose(0, 1, 3, 2))                                                    # [n, w, B, K]: q over the normalizer
        st = np.zeros_like(self.V[l]); st[np.arange(n)[:, None], :, idx] = (np.matmul(q.transpose(1, 2, 0)[:, None], np.eye(self.S[l])[ch][:, idx].transpose(1, 2, 0, 3)) - EV * np.matmul(R.transpose(0, 1, 3, 2), Eb)) / B
        return st

    def balance(self, use):
        for l in range(self.D): self.c[l] -= self.hc * np.log(self.S[l] * use[l])


def phase(L, x, rng):
    """Read x[B]; per layer the wake statistic and how often every unit is read."""
    kh, q = L.read(x, rng); child = [x] + kh[:-1]
    return [(L.stat(l, kh[l], child[l], q[l]), q[l].mean(0)) for l in range(L.D)]


def follow(L, pos, neg, lr, use):
    """Writer and reader take the same local step on separate weights; the biases keep every unit used equally often."""
    for l in range(L.D):
        d = pos[l][0] - (neg[l][0] if neg is not None else 0.)
        d = L.s2[l] * d; L.V[l] += lr * d; L.U[l] += lr * d.transpose(2, 3, 0, 1); L.bU[l] -= L.eps * np.log(K * (pos if neg is None else neg)[l][1])
    L.balance(use)


def sleep(L, k, x, lr):
    """Classic Sleep: the reader of every layer moves toward the unit that wrote, given the written units below."""
    B = len(x); child = [x] + k[:-1]
    for l in range(L.D):
        err = np.eye(K)[k[l]] - J.softmax(L.up(l, child[l]))
        L.U[l] += lr / B * L.s2[l].transpose(2, 3, 0, 1) * (np.eye(L.S[l])[child[l]].reshape(B, -1).T @ err.reshape(B, -1)).reshape(L.U[l].shape); L.bU[l] += lr * err.mean(0)


def rws(L, x, rng, P, lr, ww, rows=4096):
    """Reweighted wake-sleep: P readings of every string, weighted by p_W(x, h) / q_R(h | x) and normalized per string. The writer takes the
    weighted wake step (statistic at the drawn units). `ww`: the reader moves toward the same weighted readings. Returns the share of
    the readings that count, 1 / (P x sum of squared weights), mean over strings."""
    B = len(x); dV = [np.zeros_like(v) for v in L.V]; dU = [np.zeros_like(u) for u in L.U]; db = [np.zeros_like(b) for b in L.bU]; ess = 0.
    for i in range(0, B, max(rows // P, 1)):
        xc = x[i:i + max(rows // P, 1)]; b = len(xc); xs = np.tile(xc, (P, 1)); n = len(xs); kh, q = L.read(xs, rng); child = [xs] + kh[:-1]; lw = np.zeros(n); Pd = []
        for l in range(L.D):
            Pd.append(J.softmax(L.down(l, kh[l]))); lw += np.log(np.take_along_axis(Pd[l], child[l][..., None], 2)[..., 0]).sum(1) - np.log(np.take_along_axis(q[l], kh[l][..., None], 2)[..., 0]).sum(1)
        wt = J.softmax(lw.reshape(P, b).T).T.reshape(-1); ess += (1 / (P * (wt.reshape(P, b) ** 2).sum(0))).sum() / B        # the top units are uniform under the writer: no term
        for l in range(L.D):
            pre = np.eye(K)[kh[l]].reshape(n, -1) * wt[:, None]; dV[l] += (pre.T @ (np.eye(L.S[l])[child[l]] - Pd[l]).reshape(n, -1)).reshape(L.V[l].shape) / B
            if ww: err = (np.eye(K)[kh[l]] - q[l]) * wt[:, None, None]; dU[l] += (np.eye(L.S[l])[child[l]].reshape(n, -1).T @ err.reshape(n, -1)).reshape(L.U[l].shape) / B; db[l] += err.sum(0) / B
    for l in range(L.D): L.V[l] += lr * L.s2[l] * dV[l]; L.U[l] += lr * L.s2[l].transpose(2, 3, 0, 1) * dU[l]; L.bU[l] += lr * db[l]
    return float(ess)


# ---------------------------------------------------------------------------------------------------------------- exact by enumeration
def enumerable(L): return L.D <= 2 and K ** L.n[0] <= 6561 and (L.D == 1 or K ** L.n[1] <= 81)


def enum(L):
    """All configurations of the hidden layers (D <= 2): tokens given the first layer, the first layer given the second, its marginal."""
    C = [np.array(list(itertools.product(range(K), repeat=n))) for n in L.n]
    P0 = J.softmax(L.down(0, C[0]))                                                             # [N1, tokens, 3]
    if L.D == 1: return C, P0, None, None, np.full(len(C[0]), -L.n[0] * np.log(K))
    P1 = J.softmax(L.down(1, C[1]))                                                             # [N2, n1, K]
    lp21 = np.log(P1)[:, np.arange(L.n[0])[None], C[0]].sum(-1)                                 # [N2, N1] log p(c1 | c2)
    return C, P0, P1, lp21, lse(lp21, 0) - L.n[1] * np.log(K)


def loglik_exact(L, x, tabs=None):
    C, P0, P1, lp21, lp1 = enum(L) if tabs is None else tabs; lP0 = np.log(P0); ll = np.zeros((len(x), len(C[0])))
    for j in range(L.m[0]): ll += lP0[:, j, :].T[x[:, j]]
    return lse(ll + lp1[None], 1), ll


def exact_stats(L, x):
    """The exact likelihood gradient in the form of the wake statistic: pre and post averaged over the posterior of all hidden units."""
    B = len(x); tabs = enum(L); C, P0, P1, lp21, lp1 = tabs; lx, ll = loglik_exact(L, x, tabs)
    post1 = np.exp(ll + lp1[None] - lx[:, None]); A1 = np.eye(K)[C[0]].reshape(len(C[0]), -1); X = np.eye(Q)[x].reshape(B, -1)
    out = [(((post1 @ A1).T @ X - (A1 * post1.sum(0)[:, None]).T @ P0.reshape(len(C[0]), -1)) / B).reshape(L.V[0].shape)]
    if L.D == 2:
        W = np.exp(lp21 - L.n[1] * np.log(K) - lp1[None]) * post1.sum(0)[None]; A2 = np.eye(K)[C[1]].reshape(len(C[1]), -1)       # [N2, N1] posterior mass
        out.append(((A2.T @ W @ A1 - (A2 * W.sum(1)[:, None]).T @ P1.reshape(len(C[1]), -1)) / B).reshape(L.V[1].shape))
    return out


def loglik_is(L, x, rng, S, chunk=4096, sub=False):
    """log p_W(x) by importance sampling: S readings per string of every hidden layer but the top one, drawn from the reader layer by
    layer; the top layer is summed out exactly (sampled as well if it has more than 729 configurations). A lower bound in the mean.
    `sub`: also the estimate from the first S // 8 readings (the two agree where the readings suffice)."""
    top = K ** L.n[-1] <= 729; M = L.D - top
    if top: Ct = np.array(list(itertools.product(range(K), repeat=L.n[-1]))); lT = np.log(J.softmax(L.down(L.D - 1, Ct)))     # [Nt, m, S]
    xs = np.repeat(x, S, 0); lw = np.empty(len(xs))
    for i in range(0, len(xs), chunk):
        child = xs[i:i + chunk]; acc = np.zeros(len(child))
        for l in range(M):
            q = J.softmax(L.up(l, child)); z = J.draw(q, rng)
            acc += np.log(np.take_along_axis(J.softmax(L.down(l, z)), child[..., None], 2)[..., 0]).sum(1) - np.log(np.take_along_axis(q, z[..., None], 2)[..., 0]).sum(1); child = z
        if top:
            a = np.full((len(child), len(Ct)), -L.n[-1] * np.log(K))
            for g in range(L.m[-1]): a += lT[:, g, :].T[child[:, g]]
            acc += lse(a, 1)
        else: acc -= L.n[-1] * np.log(K)
        lw[i:i + chunk] = acc
    lw = lw.reshape(len(x), S); full = lse(lw, 1) - np.log(S)
    return (full, lse(lw[:, :S // 8], 1) - np.log(S // 8)) if sub else full


def loss_hist(L, rng, n):
    """KL(p_star || p_W) with the writer's law counted from n own samples (strings of at most 9 tokens; half a count added to every string).
    No use of the learner's units or of its reader."""
    w = L.w
    if not hasattr(w, 'all'): X = np.array(list(itertools.product(range(Q), repeat=w.n_tok))); w.all = (len(X), w.loglik(X))
    N, lp = w.all; pw = Q ** np.arange(w.n_tok)[::-1]; cnt = np.zeros(N)
    for _ in range(n // 16384): cnt += np.bincount(L.write(rng, 16384)[1] @ pw, minlength=N)
    return float((np.exp(lp) * (lp - np.log((cnt + 0.5) / (cnt.sum() + 0.5 * N)))).sum())


def loss_blocks(L, rng, n):
    """More than 9 tokens: the loss of the law of every block of 9 tokens (a child of the root with its tokens), counted from n own
    samples as in loss_hist; mean over the blocks. It leaves out what ties the blocks (the root's rule): a lower bound on the loss."""
    w = L.w; nb = w.n_tok // 9
    if not hasattr(w, 'block'): X = np.array(list(itertools.product(range(Q), repeat=9))); w.block = J.loglik(X, w.w.G[:2], np.full(K, 1 / K), [3, 1])
    lp = w.block; pw = Q ** np.arange(9)[::-1]; cnt = np.zeros((nb, len(lp)))
    for _ in range(n // 16384):
        x = L.write(rng, 16384)[1].reshape(16384, nb, 9) @ pw
        for b in range(nb): cnt[b] += np.bincount(x[:, b], minlength=len(lp))
    return float(np.mean([(np.exp(lp) * (lp - np.log((c + 0.5) / (c.sum() + 0.5 * len(lp))))).sum() for c in cnt]))


# ---------------------------------------------------------------------------------------------------------------- read-outs
def read_info(kh, kt):
    """Per level: information (nats) between the unit read in learner group g and the state / the class of world group t, [g, t]."""
    out = []
    for a, b in zip(kh, kt):
        B, n, nw = len(a), a.shape[1], b.shape[1]; res = []
        for tgt, R in ((b, K), (J.S_OF[b], Q)):
            idx = ((np.arange(n)[None, :, None] * nw + np.arange(nw)[None, None, :]) * K + a[:, :, None]) * R + tgt[:, None, :]
            p = np.bincount(idx.ravel(), minlength=n * nw * K * R).reshape(n, nw, K, R) / B
            pp = p.sum(3, keepdims=True) * p.sum(2, keepdims=True); nz = p > 0; t = np.zeros_like(p); t[nz] = p[nz] * np.log(p[nz] / np.broadcast_to(pp, p.shape)[nz]); res.append(t.sum((2, 3)))
        out.append(res)
    return out


def wiring(L):
    """Per layer: how many world groups have their three children on one learner group of their own (bind[t] = that group, -1 if none),
    and the share of a child's weight energy that lies outside its strongest parent."""
    ok, cross, below = [], [], None
    for l in range(L.D):
        v = L.V[l] - L.V[l].mean(3, keepdims=True); v = v - v.mean(1, keepdims=True); E = (v ** 2).sum((1, 3))                     # [g, j]
        dom = E.argmax(0); cross.append(float(1 - (E.max(0) / E.sum(0)).mean())); nw = L.w.n[l]; bind = np.full(nw, -1)
        for t in range(nw):
            kids = [3 * t + c for c in range(3)] if l == 0 else [below[3 * t + c] for c in range(3)]
            if min(kids) >= 0 and len(set(kids)) == 3 and len({dom[j] for j in kids}) == 1: bind[t] = dom[kids[0]]
        bind[[t for t in range(nw) if bind[t] >= 0 and (bind == bind[t]).sum() > 1]] = -1                                           # a group claimed twice binds nobody
        ok.append(int((bind >= 0).sum())); below = bind
    return ok, cross


def score(L, xt, kt, lw, ref, rng, cfg):
    w = L.w; out = {}
    if enumerable(L): out['loss'] = float((lw - loglik_exact(L, xt)[0]).mean())
    else: n = cfg['n_is']; full, lo = loglik_is(L, xt[:n], rng, cfg['S_is'], sub=True); out['loss'], out['loss_lo'] = float((lw[:n] - full).mean()), float((lw[:n] - lo).mean())
    nc = min(cfg['n_rule'], 16384); vis = np.mean([visible(L.write(rng, nc)[1], w.D) for _ in range(cfg['n_rule'] // nc)], 0)
    for l, v in enumerate(written(vis / ref)): out[f'rule{l + 1}'] = v
    kh = L.read(xt, rng)[0]
    for l, (st, cl) in enumerate(read_info(kh, kt)):
        out[f'info{l + 1}'] = float(st.max(0).mean() / np.log(K)); out[f'cinfo{l + 1}'] = float(cl.max(0).mean() / np.log(Q)); out[f'claim{l + 1}'] = int(len(set(st.argmax(0).tolist())))
    ok, cross = wiring(L)
    for l in range(L.D): out[f'ok{l + 1}'], out[f'cross{l + 1}'] = ok[l], cross[l]
    for l in range(L.D if cfg['lc'] else 0):                    # local receptive fields: share of a layer's weight energy outside the bundles of the tree
        v = L.V[l] - L.V[l].mean(3, keepdims=True); v = v - v.mean(1, keepdims=True); E = (v ** 2).sum((1, 3)); st = 3 ** l; dense = cfg['lc'] == 2 and l == L.D - 1
        tree = np.zeros(E.shape, bool); tree[[g if dense else 3 * st * g for g in range(w.n[l]) for c in range(3)], [st * (3 * g + c) for g in range(w.n[l]) for c in range(3)]] = True
        out[f'stray{l + 1}'] = float(1 - E[tree].sum() / E.sum()); idle = (L.s2[l][:, 0, :, 0] > 0) & ~tree
        out[f'junk{l + 1}'], out[f'sig{l + 1}'] = float(np.sqrt(E[idle].mean() / (K * L.S[l]))) if idle.any() else 0., float(np.sqrt(E[tree].mean() / (K * L.S[l])))      # rms weight in the bundles outside and inside the tree
    if cfg['n_hist'] and w.n_tok <= 9: out['loss_h'] = loss_hist(L, rng, cfg['n_hist'])
    if cfg['n_hist'] and w.n_tok > 9: out['loss_b'] = loss_blocks(L, rng, cfg['n_hist'])
    return out


def plant(L, G, lc=0):
    """Tree solution in the network: world group g of a level writes its three children with the table G[l][k, c, h]; all other weights
    are zero. Dense layers: learner group g, children 3g, 3g + 1, 3g + 2. Local receptive fields: the groups at the aligned offsets."""
    for l in range(L.D):
        L.V[l][:] = 0.; L.c[l][:] = 0.; L.bU[l][:] = 0.; st = 3 ** l if lc else 1; dense = not lc or (lc == 2 and l == L.D - 1)
        for g in range(L.w.n[l]):
            for c in range(3): L.V[l][g if dense else 3 * st * g, :, st * (3 * g + c), :] = np.log(G[l][:, c, :])
        L.U[l] = L.V[l].transpose(2, 3, 0, 1).copy()
    return L


# ---------------------------------------------------------------------------------------------------------------- protocol
ARMS = ('ws', 'wake', 'exact', 'cws_sym', 'cws_symi', 'cws_sym_twin', 'cws_sleep', 'rws4', 'rws16', 'rwsww4', 'rwsww16')


def mix(job):
    """Blank start, B strings per step, a share f of them own. All arms of a seed start from the same weights and share the stored set."""
    cfg, seed, arm, f = job; lr, Bt = cfg['lr'], cfg['B']; path = os.path.join(cfg['dir'], f"state_{cfg['tag']}{cfg['suffix']}_{arm}_{f}_s{seed}.pkl")
    if (rows := done_rows(path)) is not None: return rows
    w = Forest(cfg['D'], cfg['a'], cfg['T']); BO = int(round(f * Bt)); BT = Bt - BO
    X = w.sample(np.random.default_rng([seed, 99]), cfg['N'])[1] if cfg['N'] else None
    new = lambda s, shared=True: Net(w, np.random.default_rng([seed, s]), cfg['sigma'], cfg['homeo'], cfg['eps'], cfg['sizes'], shared, cfg['gamma'], cfg['lc'], cfg['rb'])

    def init():
        st = dict(L=new(17, arm not in ('ws', 'cws_symi', 'cws_sleep') and not arm.startswith('rws')), rng=np.random.default_rng([seed, 900 + ARMS.index(arm), int(1000 * f)]), step=0, T=0, O=0, rows=[])
        if arm == 'cws_sym_twin': st['L2'] = new(18)
        return st

    st = resumable(path, init); L, rng = st['L'], st['rng']; teacher = lambda B: w.sample(rng, B)[1] if X is None else X[rng.integers(len(X), size=B)]
    kt, xt = w.sample(np.random.default_rng(10 ** 6), cfg['n_test']); lw = w.loglik(xt); ref = visible(w.sample(np.random.default_rng(10 ** 6 + 1), 400000)[1], w.D)
    n = cfg['p'] // Bt; ev = J.eval_steps(n, cfg['evals']); row = lambda name, M: dict(seed=seed, arm=name, f=f, T=st['T'], O=st['O'], **score(M, xt, kt, lw, ref, rng, cfg))
    for step in range(st['step'] + 1, n + 1):
        if arm == 'ws':
            pos = phase(L, teacher(BT), rng)
            for l in range(L.D): L.V[l] += lr * L.s2[l] * pos[l][0]
            k, xo, use = L.write(rng, BO); sleep(L, k, xo, lr); L.balance(use)
        elif arm.startswith('rws'):                             # reweighted wake-sleep: the reader learns from dreams (rwsP) or from the weighted readings (rwswwP)
            ww = arm.startswith('rwsww'); st['ess'] = rws(L, teacher(BT), rng, int(re.sub(r'\D', '', arm)), lr, ww)
            if ww: L.balance(L.write(rng, BT)[2])
            else: k, xo, use = L.write(rng, BO); sleep(L, k, xo, lr); L.balance(use)
        elif arm == 'wake': follow(L, phase(L, teacher(BT), rng), None, lr, L.write(rng, BT)[2])
        elif arm == 'exact': x = teacher(BT); follow(L, [(s, p[1]) for s, p in zip(exact_stats(L, x), phase(L, x, rng))], None, lr, L.write(rng, BT)[2])
        elif arm in ('cws_sym', 'cws_symi'): k, xo, use = L.write(rng, BO); follow(L, phase(L, teacher(BT), rng), phase(L, xo, rng), lr, use)
        elif arm == 'cws_sleep':                                # the writer takes the contrast step; the reader learns by classic Sleep from the units that wrote the same own samples
            k, xo, use = L.write(rng, BO); pos, neg = phase(L, teacher(BT), rng), phase(L, xo, rng)
            for l in range(L.D): L.V[l] += lr * L.s2[l] * (pos[l][0] - neg[l][0])
            sleep(L, k, xo, lr); L.balance(use)
        elif arm == 'cws_sym_twin':                             # the twin runs cws_sym on its own samples; the learner's second term is read from the twin's samples
            L2 = st['L2']; k2, x2, use2 = L2.write(rng, BO); follow(L2, phase(L2, teacher(BT), rng), phase(L2, x2, rng), lr, use2)
            follow(L, phase(L, teacher(BT), rng), phase(L, L2.write(rng, BO)[1], rng), lr, L.write(rng, BO)[2])
        else: raise ValueError(arm)
        if cfg['decay']:
            for M in [L] + ([st['L2']] if arm == 'cws_sym_twin' else []):
                for l in range(M.D): M.V[l] *= 1 - lr * cfg['decay']; M.U[l] *= 1 - lr * cfg['decay']
        st['T'] += BT; st['O'] += BO; st['step'] = step
        if step in ev:
            st['rows'].append(row(arm, L))
            if arm.startswith('rws'): st['rows'][-1]['ess'] = st['ess']
            if arm == 'cws_sym_twin': st['rows'].append(row(arm + '|twin', st['L2']))
            if bad(st['rows'][-2 if arm == 'cws_sym_twin' else -1]): break
        if step % cfg['save_every'] == 0: save(path, st)
    if cfg['keep']: np.savez(os.path.join(cfg['dir'], f"final_{cfg['tag']}{cfg['suffix']}_{arm}_{f}_s{seed}.npz"), **{f'{n}{l}': getattr(L, n)[l] for n in ('V', 'U', 'c', 'bU') for l in range(L.D)})
    return finish(path, st['rows'])


def check(cfg):
    """Planted tree solutions in the dense network against the tree code: the world's tables (loss 0) and the fixed point of classic
    wake-sleep (the stall), exact loss and importance-sampled loss, rule strengths from the tokens, wiring and reading."""
    rng = np.random.default_rng(0)
    for D, a, T in ((1, (0.925,), 3), (2, (0.925, 0.95), 1), (3, (0.925, 0.95, 0.95), 1)):
        w = Forest(D, a, T); kt, xt = w.sample(np.random.default_rng(1), 8192); lw = w.loglik(xt); ref = visible(w.sample(np.random.default_rng(2), 400000)[1], D)
        th = J.theory(D, a); print(f'D {D} T {T}: visible strengths in teacher strings {np.round(ref, 4)}; stall law, written strengths', np.round([(b / al) ** 3 for b, al in zip(th["b"], a)], 4))
        for name, G in (('world', w.w.G), ('stall', th['G'])):
            L = plant(Net(w, rng), G); tree = float((lw - w.loglik(xt, G)).mean()); s = score(L, xt, kt, lw, ref, rng, dict(n_is=2048, S_is=64, n_rule=8192, lc=0, n_hist=2 ** 21 if D == 2 else 0))
            line = f'  {name}: tree code {tree:.4f}'
            if enumerable(L): line += f' | exact {float((lw - loglik_exact(L, xt)[0]).mean()):.4f}'
            for S in (16, 64, 256): line += f' | IS{S} {float((lw[:2048] - loglik_is(L, xt[:2048], rng, S)).mean()):.4f}'
            print(line, flush=True); print('   ', {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()})
        if enumerable(Net(w, rng)):                             # the exact statistic is the gradient of the exact log-likelihood (finite differences)
            L = Net(w, np.random.default_rng(5), sigma=1.0); x = xt[:256]; g = exact_stats(L, x); f0 = loglik_exact(L, x)[0].mean(); worst = 0.
            for l in range(D):
                for _ in range(20):
                    i = tuple(rng.integers(s) for s in L.V[l].shape); L.V[l][i] += 1e-5; worst = max(worst, abs((loglik_exact(L, x)[0].mean() - f0) / 1e-5 - g[l][i])); L.V[l][i] -= 1e-5
            print(f'  exact statistic against finite differences of the log-likelihood: largest difference {worst:.2e}')
    for lc, D in ((0, 2), (2, 2), (2, 3)):                         # the statistic averaged over the unit of the upper group has the mean of the one at the drawn unit
        w = Forest(D, (0.925, 0.95, 0.95)[:D], 1); A, Bn = Net(w, np.random.default_rng(7), sigma=1.0, lc=lc), Net(w, np.random.default_rng(7), sigma=1.0, lc=lc, rb=True); acc = [[0., 0., 0.] for _ in range(D)]; n = 200
        for _ in range(n):
            x = w.sample(rng, 2048)[1]; kh, q = A.read(x, rng); child = [x] + kh[:-1]
            for l in range(D): a, b = A.s2[l] * A.stat(l, kh[l], child[l], q[l]), Bn.stat(l, kh[l], child[l], q[l]); acc[l][0] += a / n; acc[l][1] += b / n; acc[l][2] += ((a - b) ** 2).mean() / n
        print(f'averaged statistic against the one at the drawn unit (lc {lc}, D {D}, {n * 2048:,} strings), per layer: largest difference of the means', [f'{np.abs(a - b).max():.1e}' for a, b, _ in acc], '; rms of a mean', [f'{np.sqrt((b ** 2).mean()):.1e}' for _, b, _ in acc], '; rms difference in one batch', [f'{np.sqrt(v):.1e}' for _, _, v in acc], flush=True)
    for D, a in ((2, (0.925, 0.95)), (3, (0.925, 0.95, 0.95))):   # local receptive fields at every offset, dense top: the tree solution on the aligned groups, all others blank
        w = Forest(D, a, 1); kt, xt = w.sample(np.random.default_rng(1), 8192); lw = w.loglik(xt); ref = visible(w.sample(np.random.default_rng(2), 400000)[1], D); th = J.theory(D, a)
        for name, G in (('world', w.w.G), ('stall', th['G'])):
            L = plant(Net(w, rng, lc=2), G, 2); line = f'local D {D} groups {L.n} {name}: tree code {float((lw - w.loglik(xt, G)).mean()):.4f}'
            for S in (16, 64, 256, 1024): line += f' | IS{S} {float((lw[:1024] - loglik_is(L, xt[:1024], rng, S)).mean()):.4f}'
            print(line, flush=True); print('   ', {k: (round(v, 3) if isinstance(v, float) else v) for k, v in score(L, xt, kt, lw, ref, rng, dict(n_is=1024, S_is=64, n_rule=131072, lc=2, n_hist=2 ** 21 if D == 2 else 0)).items()})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['mix', 'check'])
    ap.add_argument('--D', type=int, default=2); ap.add_argument('--T', type=int, default=1); ap.add_argument('--a', type=float, nargs='+', default=[0.925, 0.95]); ap.add_argument('--sizes', type=int, nargs='+', default=None)
    ap.add_argument('--sigma', type=float, default=0.3); ap.add_argument('--gamma', type=float, default=0.); ap.add_argument('--lc', type=int, default=0); ap.add_argument('--n_rule', type=int, default=8192); ap.add_argument('--rb', action='store_true'); ap.add_argument('--decay', type=float, default=0.); ap.add_argument('--n_hist', type=int, default=0); ap.add_argument('--homeo', type=float, default=0.5); ap.add_argument('--eps', type=float, default=0.1)
    ap.add_argument('--B', type=int, default=1024); ap.add_argument('--lr', type=float, default=3.0); ap.add_argument('--N', type=int, default=0)
    ap.add_argument('--p', type=int, default=16_384_000); ap.add_argument('--n_test', type=int, default=8192); ap.add_argument('--n_is', type=int, default=1024); ap.add_argument('--S_is', type=int, default=32)
    ap.add_argument('--evals', type=int, default=40); ap.add_argument('--save_every', type=int, default=2000); ap.add_argument('--keep', action='store_true')
    ap.add_argument('--seeds', type=int, nargs=2, default=[0, 8]); ap.add_argument('--arms', nargs='+', default=['ws', 'wake', 'cws_sym']); ap.add_argument('--fracs', type=float, nargs='+', default=[0.5])
    ap.add_argument('--tag', default='N'); ap.add_argument('--suffix', default=''); ap.add_argument('--procs', type=int, default=24); ap.add_argument('--dir', default='/var/tmp/jbauer/readback_net')
    cfg = vars(ap.parse_args()); os.makedirs(cfg['dir'], exist_ok=True)
    if cfg['cmd'] == 'check': return check(cfg)
    jobs = [(cfg, s, a, f) for s in range(*cfg['seeds']) for a in cfg['arms'] for f in ([0.5] if a in ('ws', 'cws_symi', 'cws_sym_twin', 'cws_sleep') or re.fullmatch(r'rws\d+', a) else [0.] if a in ('wake', 'exact') or a.startswith('rwsww') else cfg['fracs'])]
    out = os.path.join(cfg['dir'], f"{cfg['tag']}_mix{cfg['suffix']}.jsonl")
    with Pool(min(cfg['procs'], len(jobs))) as pool, open(out, 'w') as f:
        f.write(json.dumps(dict(config=cfg)) + '\n')
        for rows in tqdm(pool.imap_unordered(mix, jobs), total=len(jobs), desc='mix'):
            for r in rows: f.write(json.dumps(r) + '\n')
            f.flush()
    print(out)


if __name__ == '__main__': main()
