"""Three learned levels with a verifier that grows: familiarity memories over the learner's own reader states judge practice one level up.

World (q = 3, every sum mod q), 18 tokens, read top-down:
  level 3: one class t, shared by the two nodes ('tied'; 'free': each node draws its own t).
  level 2: a node with class t draws s1 and sets s2 = s1 - t, s3 = -s1 - s2: three check classes that sum to zero (9 of the 27 class triples).
  level 1: a check with class s draws a and writes the tokens (a, a - s, a + s): they sum to zero (9 of the 27 token triples), s = a - b.
Single tokens and token pairs are uniform; so are single check classes and pairs of them inside a node. 19,683 valid strings (tied).

Learner: three layers of winner-take-all groups, every group wired to every unit of the layer below.
  level 1: 6 groups of 9 states on the 18 tokens; level 2: 2 groups of 9 states on the 6 level-1 groups; level 3: 1 group of 3 states.
  Tables P[g, k, child, child state] hold what a state expects of each child. Separate reader (R) and writer (G), same weak random start.
  writing: states of the start level are drawn uniformly; a child draws its state from softmax(sum over the groups above of
           log P - log of the group's average P). 'local' practice at level l starts at level l (the levels above are not used).
  reading: a group draws its state from softmax(sum over children of log R[state, child, child's state]), bottom-up.
  rule:    P[state, child] <- P + eps (onehot(child's state) - P) at the credited state (two factors); a verdict gates it per child (third factor).

Verifier: for every level l a familiarity memory F_l over all triples of that level's children (level 3: the pair of level-2 groups).
  It stamps the pattern a teacher string shows there (tokens for F_1, the reader's states for F_2, F_3) with the count of teacher strings so
  far; a pattern is familiar if stamped within the last tau_l = 16 K^order teacher strings. No wiring is given: every triple has a memory.
  A child is 'ok' if every triple it belongs to shows a familiar pattern. F_l is 'selective' once some triple has at most half of its
  patterns familiar (after a burn-in of tau_l / 4 strings). Level l is plastic, and practised, only while F_l is selective.
  --passgate: and only once every child of the level below passes its own memory at that rate in the learner's own samples (running
  pass rate rbar). --need: an own sample practises level l with probability proportional to 1 - mean rbar_l (floor 0.05).

Sources:
  teacher string: read bottom-up; stamps F; moves R and G of every plastic level toward what was read (Watching).
  own sample, local practice at level l (l = 1, 2): states of level l drawn uniformly, written down to tokens, the tokens read back up to
      level l - 1. Sleep: R_l moves at the states that wrote. Verdict: G_l moves at the states that wrote, for the children that are ok
      under F_l (and only if the string passes every memory below l).
  classic wake-sleep: teacher strings move G only, own full-stack samples move R only (written states, all plastic levels).
Loss: sum over the nodes of KL(uniform on the node's 243 valid configurations || the writer's full-stack samples) + the dependence between
  the nodes, I_star - E_star[pmi_W(cell A; cell B)] on the nodes' level-2 cells (I_star = log q with the tie, 0 without). 'solved': loss < 0.2.
Arms differ in which of these are on (see ARMS). `--set n` replaces fresh teacher strings by a stored set of n strings, drawn with replacement.

    python grown_verifier.py --out /var/tmp/jbauer/grown_verifier/main.jsonl
"""
import argparse
import itertools
import json
import os
import time
from multiprocessing import Pool

os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
import numpy as np
from tqdm.auto import tqdm

FLOOR = 1e-4
sm = lambda u, ax=-1: (lambda e: e / e.sum(ax, keepdims=True))(np.exp(u - u.max(ax, keepdims=True)))


class World:
    def __init__(self, q=3, nodes=2, tie='tied', tie2=True):
        self.q, self.N, self.C, self.B, self.tie, self.tie2 = q, nodes, 3 * nodes, 9 * nodes, tie, tie2
        self.checks = np.arange(self.B).reshape(self.C, 3)
        self.node_checks = np.arange(self.C).reshape(nodes, 3)
        self.node_tokens = np.arange(self.B).reshape(nodes, 9)
        cfgs = []
        for t, s1, a1, a2, a3 in itertools.product(range(q), repeat=5):
            cls = (s1, (s1 - t) % q, (-2 * s1 + t) % q)
            cfgs.append([v for s, a in zip(cls, (a1, a2, a3)) for v in (a, (a - s) % q, (a + s) % q)])
        self.node_valid = (np.array(cfgs) * q ** np.arange(9)).sum(1)                              # index of every valid 9-token node configuration

    def teacher(self, rng, n):
        q = self.q
        t = np.repeat(rng.integers(q, size=(n, 1)), self.N, 1) if self.tie == 'tied' else rng.integers(q, size=(n, self.N))
        s1 = rng.integers(q, size=(n, self.N)); s2 = (s1 - t) % q
        s3 = (-s1 - s2) % q if self.tie2 else rng.integers(q, size=(n, self.N))
        cls = np.stack([s1, s2, s3], 2).reshape(n, self.C)
        a = rng.integers(q, size=(n, self.C)); b = (a - cls) % q; c = (-a - b) % q
        return np.stack([a, b, c], 2).reshape(n, self.B)

    def parse(self, x):
        q = self.q
        tri = x[:, self.checks]                                                                 # [n, C, 3]
        ok1 = tri.sum(2) % q == 0
        cls = (tri[..., 0] - tri[..., 1]) % q
        nc = cls[:, self.node_checks]                                                           # [n, N, 3]
        ok2 = ok1[:, self.node_checks].all(2) & (nc.sum(2) % q == 0)
        t = (nc[..., 0] - nc[..., 1]) % q
        ok3 = ok2.all(1) & (t == t[:, :1]).all(1)
        return dict(ok1=ok1, cls=cls, ok2=ok2, t=t, ok3=ok3, tri=tri[..., 0] * q + tri[..., 1], cell=t * q + nc[..., 0])


class Familiarity:
    def __init__(self, n_child, K, order):
        self.T = np.array(list(itertools.combinations(range(n_child), order)))
        self.pow, self.tau = K ** np.arange(order), 16 * K ** order
        self.stamp = np.full((len(self.T), K ** order), -np.inf)
        self.inc = np.zeros((len(self.T), n_child)); self.inc[np.arange(len(self.T))[:, None], self.T] = 1
        self.rows = np.arange(len(self.T))[None, :]

    def pattern(self, s): return (s[:, self.T] * self.pow).sum(2)
    def store(self, s, now): self.stamp[self.rows, self.pattern(s)] = now
    def familiar(self, s, now): return now - self.stamp[self.rows, self.pattern(s)] < self.tau     # [n, T]
    def ok(self, s, now): return (~self.familiar(s, now)).astype(float) @ self.inc == 0            # [n, child]
    def share(self, now): return (now - self.stamp < self.tau).mean(1)                             # familiar share of every triple's patterns
    def selective(self, now): return now >= self.tau / 4 and bool((self.share(now) <= .5).any())


def hebb(P, states, child, eps, mask=None, active=None, resp=None):
    """P[g, k, c, s] moves toward onehot(child[n, c]) at the credited state states[n, g], over the samples and children in mask[n, c]
    (and, for group g, over the samples in which it was active, active[n, g])."""
    G, K, C, S = P.shape
    m = np.ones(child.shape) if mask is None else mask.astype(float)
    oh = np.eye(S)[child] * m[:, :, None]
    out = np.empty_like(P)
    for g in range(G):
        s1 = np.eye(K)[states[:, g]] * (1. if active is None else active[:, g:g + 1])
        if resp is not None: m_g = m * resp[:, g]; oh_g = np.eye(S)[child] * m_g[:, :, None]
        else: m_g, oh_g = m, oh
        count = s1.T @ m_g                                                                     # [K, C]
        target = np.einsum('nk,ncs->kcs', s1, oh_g) / np.maximum(count, 1)[:, :, None]
        keep = ((1 - eps) ** count)[:, :, None]
        out[g] = keep * P[g] + (1 - keep) * target
    return out


def forget(P, states, eps, mask):
    """P[g, k, c, :] moves toward uniform at the credited state states[n, g], over the samples and children in mask[n, c]."""
    out = np.empty_like(P)
    for g in range(P.shape[0]):
        keep = ((1 - eps) ** (np.eye(P.shape[1])[states[:, g]].T @ mask.astype(float)))[:, :, None]
        out[g] = keep * P[g] + (1 - keep) / P.shape[3]
    return out


def demote(P, states, child, eps, mask, resp=None):
    """P[g, k, c, child[n, c]] shrinks by (1 - eps) per refusal at the credited state states[n, g] (weights mask[n, c]); rows renormalized."""
    out = np.empty_like(P)
    oh = np.eye(P.shape[3])[child] * mask[:, :, None]
    for g in range(P.shape[0]):
        p = P[g] * (1 - eps) ** np.einsum('nk,ncs->kcs', np.eye(P.shape[1])[states[:, g]], oh if resp is None else oh * resp[:, g, :, None])
        out[g] = p / p.sum(-1, keepdims=True)
    return out


class Learner:
    def __init__(self, rng, w, a, given1=False):
        q = w.q
        self.w, self.L = w, 3
        self.G_n, self.K, self.child_n, self.child_K = [None, w.C, w.N, 1], [q, q * q, q * q, q], [None, w.B, w.C, w.N], [None, q, q * q, q * q]
        self.G, self.R = [None], [None]
        for l in range(1, 4):
            p = sm(a * rng.normal(size=(self.G_n[l], self.K[l], self.child_n[l], self.child_K[l])))
            self.G.append(p); self.R.append(p.copy())
        self.given1 = given1
        if given1:                                                                              # level 1 at the world's code and frozen
            p = np.full((w.C, q * q, w.B, q), 1 / q)
            for g, k in itertools.product(range(w.C), range(q * q)):
                a_, b_ = k // q, k % q
                p[g, k, w.checks[g]] = np.eye(q)[[a_, b_, (-a_ - b_) % q]]
            self.G[1], self.R[1] = p, p.copy()
        self.F = [None, Familiarity(w.B, q, 3), Familiarity(w.C, q * q, 3), Familiarity(w.N, q * q, 2)]
        self.now, self.plastic = 0, [False, True, False, False]
        self.rbar = [None, np.full(w.B, 1 / q), np.full(w.C, 1 / q)]                               # running pass rate of every child under F_1, F_2

    lift = staticmethod(lambda P: np.log(P + FLOOR) - np.log(P.mean(1, keepdims=True) + FLOOR))

    def write(self, rng, n, start=3, G=None, active=None):
        """states of level `start` drawn uniformly, then top-down; k[0] are the tokens. active[n, g]: the groups of the start level that write
        (a silent group adds nothing to its children's input)."""
        G = G or self.G
        k = [None] * 4
        k[start] = rng.integers(self.K[start], size=(n, self.G_n[start]))
        for l in range(start, 0, -1):
            lf = self.lift(G[l])
            logit = sum(lf[g, k[l][:, g]] * (1. if (active is None or l != start) else active[:, g, None, None]) for g in range(self.G_n[l]))   # [n, child, child_K]
            k[l - 1] = (logit + rng.gumbel(size=logit.shape)).argmax(-1)
        return k

    def read(self, x, rng, upto=3):
        k = [x] + [None] * 3
        for l in range(1, upto + 1):
            u = np.log(self.R[l] + FLOOR)[:, :, np.arange(self.child_n[l])[:, None], k[l - 1].T].sum(2)   # [G, K, n]
            u = np.moveaxis(u, 2, 0)
            k[l] = (u + rng.gumbel(size=u.shape)).argmax(-1)
        return k

    def ideal_above(self, k1, rng):
        """a draw of the level-2 and level-3 states from the writer's own posterior given level-1 states (the ideal reader above level 1)."""
        J = np.array(list(itertools.product(range(self.K[2]), repeat=self.G_n[2])))                # [J, G2]
        l2, l3 = self.lift(self.G[2]), self.lift(self.G[3])
        lp1 = np.log(sm(sum(l2[g, J[:, g]] for g in range(self.G_n[2]))))                         # [J, C, K1]
        lpk1 = lp1[:, np.arange(self.G_n[1])[:, None], k1.T].sum(1)                                # [J, n]
        lp2 = np.log(sm(l3[0]))                                                                 # [K3, G2, K2]
        lpJ = lp2[:, np.arange(self.G_n[2])[None, :], J].sum(2)                                    # [K3, J]
        lj = (lpJ[:, :, None] + lpk1[None]).reshape(-1, len(k1)).T                                 # [n, K3 * J]
        idx = (lj + rng.gumbel(size=lj.shape)).argmax(1)
        return J[idx % len(J)], (idx // len(J))[:, None]

    def responsible(self, l, states, child, rng):
        """[n, G, child]: for every child, the group of level l whose writer table, at the given state, speaks most for the child's state."""
        lf = self.lift(self.G[l])
        v = np.stack([lf[g, states[:, g]][np.arange(len(child))[:, None], np.arange(child.shape[1])[None, :], child] for g in range(self.G_n[l])], 1)
        return np.eye(self.G_n[l])[(v + 1e-6 * rng.random(v.shape)).argmax(1)].transpose(0, 2, 1)

    def gates(self, passgate=0.):
        """level l is plastic while F_l is selective and (passgate > 0) every child of the level below passes its memory at that rate in own samples."""
        up = lambda l: (l == 2 and self.given1) or self.rbar[l - 1].min() >= passgate
        self.plastic = [False, True] + [self.F[l].selective(self.now) and up(l) for l in (2, 3)]


ARMS = {
    'watching (teacher only)':        dict(own=0.),
    'watching, fresh strings':        dict(own=0., fresh=True),                                   # with a stored set: fresh teacher strings after the set
    'watching, ideal reader above level 1': dict(own=0., ideal=True),
    'classic wake-sleep':             dict(own=.5, mode='ws'),
    'sleep only':                     dict(own=.5, mode='practice', sleep=True, verdict=()),
    'practice (sleep + verdict)':     dict(own=.5, mode='practice', sleep=True, verdict=(1, 2)),
    'practice, verdict only':         dict(own=.5, mode='practice', sleep=False, verdict=(1, 2)),
    'practice, verdict at level 1 only': dict(own=.5, mode='practice', sleep=True, verdict=(1,)),
    'practice, verdict at level 2 only': dict(own=.5, mode='practice', sleep=True, verdict=(2,)),
    'practice, credit by reading':    dict(own=.5, mode='practice', sleep=True, verdict=(1, 2), strict=True),
    'twin samples':                   dict(own=.5, mode='practice', sleep=True, verdict=(1, 2), twin=True),
    'practice, reader frozen':        dict(own=.5, mode='practice', sleep=True, verdict=(1, 2), freeze='reader'),
    'practice, proposals from the frozen writer': dict(own=.5, mode='practice', sleep=True, verdict=(1, 2), freeze='writer'),
    'practice, full-stack samples':   dict(own=.5, mode='practice', sleep=True, verdict=(1, 2), full=True),
    'practice, ideal reader on teacher strings': dict(own=.5, mode='practice', sleep=True, verdict=(1, 2), ideal=True),
}


def mi(a, b, na, nb):
    j = np.zeros((na, nb)); np.add.at(j, (a, b), 1); j /= j.sum()
    pa, pb = j.sum(1, keepdims=True), j.sum(0, keepdims=True)
    return float(np.sum(j * np.log(np.maximum(j, 1e-300) / np.maximum(pa @ pb, 1e-300))))


def match(k, truth, nk, nt):
    """best one-to-one assignment of groups to the world's variables: mean normalized MI of the matched pairs."""
    m = np.array([[mi(k[:, g], truth[:, c], nk, nt) / np.log(nt) for c in range(truth.shape[1])] for g in range(k.shape[1])])
    return float(max(sum(m[g, c] for c, g in enumerate(pg)) for pg in itertools.permutations(range(m.shape[0]), m.shape[1])) / m.shape[1])


def evaluate(m, rng, n=16384, nt=4096):
    w, q = m.w, m.w.q
    k = m.write(rng, n); x = k[0]; p = w.parse(x)
    out = dict(valid1=float(p['ok1'].mean()), valid2=float(p['ok2'].mean()), valid3=float(p['ok3'].mean()))
    kl = []
    for node in range(w.N):
        counts = np.bincount((x[:, w.node_tokens[node]] * q ** np.arange(9)).sum(1), minlength=q ** 9)[w.node_valid]
        kl.append(float(np.mean(-np.log(len(w.node_valid)) - np.log(np.maximum(counts / n, 1 / (2 * n))))))
    both = p['ok2'].all(1)
    tie = np.log(q) - (mi(p['t'][both, 0], p['t'][both, 1], q, q) if both.sum() >= 200 else 0.)
    # dependence between the nodes, scored on their level-2 cells: KL(p_star || p_W) = sum of the nodes' KL + I_star - E_star[pmi_W(cell A; cell B)]
    I_star = np.log(q) if w.tie == 'tied' else 0.
    cross = I_star
    if both.sum() >= 200:
        j = np.zeros((q * q, q * q)); np.add.at(j, (p['cell'][both, 0], p['cell'][both, 1]), 1)
        pmi = np.log(np.maximum(j, .5) * j.sum() / (np.maximum(j.sum(1, keepdims=True), .5) * np.maximum(j.sum(0, keepdims=True), .5)))
        pairs = (np.arange(q * q)[:, None] // q == np.arange(q * q)[None, :] // q) if w.tie == 'tied' else np.ones((q * q, q * q), bool)
        cross = float(I_star - pmi[pairs].mean())
    out.update(kl_nodes=float(np.sum(kl)), tie=float(tie), cross=cross, loss=float(np.sum(kl) + cross))
    # what each writer group controls: normalized MI of its state with every check's token triple (level 1) and class (level 2), valid checks only
    out['wbind1'] = [[round(mi(k[1][p['ok1'][:, c], g], p['tri'][p['ok1'][:, c], c], q * q, q * q) / np.log(q * q), 3) if p['ok1'][:, c].sum() >= 200 else 0. for c in range(w.C)] for g in range(w.C)]
    out['wbind2'] = [[round(mi(k[2][p['ok1'][:, c], g], p['cls'][p['ok1'][:, c], c], q * q, q) / np.log(q), 3) if p['ok1'][:, c].sum() >= 200 else 0. for c in range(w.C)] for g in range(w.N)]
    for l in (1, 2):                                                                            # local samples: what practice at level l sees
        pl = w.parse(m.write(rng, 2048, start=l)[0])
        out[f'local{l}_valid1'], out[f'local{l}_valid2'] = float(pl['ok1'].mean()), float(pl['ok2'].mean())
    xt = w.teacher(rng, nt); pt = w.parse(xt); kr = m.read(xt, rng)
    out.update(read1=match(kr[1], pt['tri'], q * q, q * q), read2=match(kr[2], pt['cell'], q * q, q * q), read3=float(mi(kr[3][:, 0], pt['t'][:, 0], q, q) / np.log(q)))
    # the verifier: teacher strings it refuses, and wrong strings it lets through
    out['F1_refuses_teacher'] = float(1 - m.F[1].ok(xt, m.now).all(1).mean())
    xc = xt.copy(); pos = rng.integers(w.B, size=nt); xc[np.arange(nt), pos] = (xc[np.arange(nt), pos] + 1 + rng.integers(q - 1, size=nt)) % q
    out['F1_passes_wrong'] = float(m.F[1].ok(xc, m.now).all(1).mean())                          # one token changed: a level-1 check broken
    out['F2_refuses_teacher'] = float(1 - m.F[2].ok(kr[1], m.now).all(1).mean())
    x2 = xt.copy(); c = rng.integers(w.C, size=nt); d = 1 + rng.integers(q - 1, size=nt)       # one check moved to another class: level 1 intact, level 2 broken
    x2[np.arange(nt), w.checks[c, 1]] = (x2[np.arange(nt), w.checks[c, 1]] - d) % q; x2[np.arange(nt), w.checks[c, 2]] = (x2[np.arange(nt), w.checks[c, 2]] + d) % q
    assert w.parse(x2)['ok1'].all() and not w.parse(x2)['ok2'].all(1).any()
    out['F2_passes_wrong'] = float(m.F[2].ok(m.read(x2, rng, upto=1)[1], m.now).all(1).mean())
    out['F2_share_min'], out['plastic'] = float(m.F[2].share(m.now).min()), [bool(v) for v in m.plastic]
    H = np.eye(q)[x[:4096]]
    out['pairs'] = float(np.abs(np.einsum('nis,njt->ijst', H, H) / len(H) - 1 / q ** 2)[~np.eye(w.B, dtype=bool)].max())
    return out


def teacher_step(m, x, rng, eps, cfg, frozen_reader, o):
    kr = m.read(x, rng)
    if cfg.get('ideal'): kr[2], kr[3] = m.ideal_above(kr[1], rng)
    for l in (1, 2, 3): m.F[l].store(kr[l - 1], m.now)
    m.now += len(x)
    for l in (1, 2, 3):
        if not m.plastic[l] or (l == 1 and m.given1): continue
        e = eps * (o['slow3'] if l == 3 else 1.)
        resp = m.responsible(l, kr[l], kr[l - 1], rng) if o['resp_t'] else None
        if cfg.get('mode') != 'ws' and not frozen_reader: m.R[l] = hebb(m.R[l], kr[l], kr[l - 1], e, resp=resp)
        m.G[l] = hebb(m.G[l], kr[l], kr[l - 1], e, resp=resp)


def own_step(m, src, rng, batch, eps, cfg, frozen_reader, G_frozen, o):
    """src: the network whose samples are used (the learner itself, or its twin)."""
    foreign = src is not m
    if cfg['mode'] == 'ws':
        k = src.write(rng, batch)
        if foreign: k = m.read(k[0], rng)
        elif o['passgate'] > 0:                                                                 # pass rates of its own samples, for the gate
            ok1 = m.F[1].ok(k[0], m.now); m.rbar[1] = m.rbar[1] + .02 * (ok1.mean(0) - m.rbar[1])
            if ok1.all(1).any(): m.rbar[2] = m.rbar[2] + .02 * (m.F[2].ok(m.read(k[0], rng, upto=1)[1], m.now)[ok1.all(1)].mean(0) - m.rbar[2])
        for l in (1, 2, 3):
            if m.plastic[l] and not (l == 1 and m.given1) and not frozen_reader: m.R[l] = hebb(m.R[l], k[l], k[l - 1], eps * (o['slow3'] if l == 3 else 1.))
        return
    levels = [l for l in (1, 2) if m.plastic[l] and not (l == 1 and m.given1)]
    if not levels: return
    if o['need']:                                                                              # practise the level that fails most
        need = np.array([max(1 - m.rbar[j].mean(), .05) for j in levels]); l = levels[rng.choice(len(levels), p=need / need.sum())]
    else: l = levels[rng.integers(len(levels))]
    active = None
    if o['solo'] < 1 and not cfg.get('full') and m.G_n[l] > 1:                                  # every group of level l writes with probability solo (at least one does)
        active = rng.random((batch, m.G_n[l])) < o['solo']
        none = ~active.any(1); active[none, rng.integers(m.G_n[l], size=none.sum())] = True
    k = src.write(rng, batch, start=3 if cfg.get('full') else l, G=G_frozen if not foreign else None, active=active)
    x = k[0]
    kr = m.read(x, rng, upto=l if (foreign or cfg.get('strict')) else l - 1)                    # children read back through the string
    credit = kr[l] if (foreign or cfg.get('strict')) else k[l]
    child = kr[l - 1]
    ok = m.F[l].ok(child, m.now)
    judged = np.ones((batch, 1), bool)
    for j in range(1, l): judged &= m.F[j].ok(kr[j - 1], m.now).all(1)[:, None]                 # the string has to pass every memory below
    refused, ok = judged & ~ok, judged & ok
    if o['whole']: ok &= ok.all(1, keepdims=True)                                               # one verdict per sample instead of one per child
    rb = m.rbar[l]
    if judged.any(): m.rbar[l] = rb + .02 * (ok[judged[:, 0]].mean(0) - rb)                     # running pass rate of every child
    act = None if (foreign or cfg.get('strict')) else active                                    # a reader does not know which groups wrote
    resp = m.responsible(l, credit, child, rng) if o['resp'] else None                         # credit for a child goes to one group only
    if cfg.get('sleep') and not frozen_reader: m.R[l] = hebb(m.R[l], credit, child, eps, mask=ok if (o['sleep_ok'] and l in cfg.get('verdict', ())) else None, active=act, resp=resp)
    if o['rpe'] and l in cfg.get('verdict', ()):                                                # verdict against the running pass rate: an accepted child counts 1 - rbar, a refused one demotes what was written with weight rbar
        if ok.any(): m.G[l] = hebb(m.G[l], credit, child, eps * o['vrate'], mask=ok * (1 - rb)[None, :], active=act, resp=resp)
        if refused.any(): m.G[l] = demote(m.G[l], credit, child, eps * o['vrate'], refused * rb[None, :], resp=resp)
        return
    if l in cfg.get('verdict', ()) and ok.any(): m.G[l] = hebb(m.G[l], credit, child, eps * o['vrate'], mask=ok, active=act, resp=resp)
    if l in cfg.get('verdict', ()) and o['nu'] > 0 and refused.any(): m.G[l] = forget(m.G[l], credit, eps * o['nu'], refused)   # a refused child: the state that wrote gives up some of what it expects there
    if cfg.get('full') and cfg.get('sleep') and not frozen_reader and not foreign:              # full-stack samples: the levels above l sleep as well
        for j in range(l + 1, 4):
            if m.plastic[j]: m.R[j] = hebb(m.R[j], k[j], k[j - 1], eps * (o['slow3'] if j == 3 else 1.))


def run(job):
    arm, seed, o = job
    cfg = dict(ARMS[arm.split(' @ ')[0]])
    if ' @ ' in arm: cfg['own'] = float(arm.split(' @ ')[1])
    rng = np.random.default_rng([seed, 7])
    w = World(tie=o['tie'], tie2=not o['free2'])
    m = Learner(np.random.default_rng([seed, 1]), w, o['a'], o['given1'])
    twin = Learner(np.random.default_rng([seed, 2]), w, o['a'], o['given1']) if cfg.get('twin') else None
    batch, eps, n_samples, curve, n_own, G_frozen = 64, o['eps'], o['samples'], [], 0, None
    X = w.teacher(np.random.default_rng([seed, 3]), o['set']) if o['set'] else None            # stored set: shown once in order (Watching), then replayed
    watch = max(o['watch'], o['set'])
    def draw(i):
        if X is None or (cfg.get('fresh') and i * batch >= len(X)): return w.teacher(rng, batch)
        return X[i * batch:(i + 1) * batch] if (i + 1) * batch <= len(X) else X[rng.integers(len(X), size=batch)]
    marks = set(np.unique(np.floor(np.geomspace(batch * 16, n_samples, o['marks']) / batch + 1e-9).astype(int)).tolist()) | {0}
    for i in range(int(n_samples / batch) + 1):
        done = i * batch
        if i in marks: curve.append(dict(samples=done, **evaluate(m, rng)))
        if i % 8 == 0:
            for mm in [m] + ([twin] if twin else []):
                mm.gates(o['passgate'] if cfg['own'] > 0 else 0.)
                if o['nogate3']: mm.plastic[3] = True
        after = done >= watch
        if cfg.get('freeze') == 'writer' and done >= o['freeze_at'] and G_frozen is None: G_frozen = [None] + [g.copy() for g in m.G[1:]]
        frozen_reader = cfg.get('freeze') == 'reader' and done >= o['freeze_at']
        own_now = cfg['own'] > 0 and after and n_own < cfg['own'] * (i - watch / batch + 1)
        if own_now:
            if twin is not None: own_step(twin, twin, rng, batch, eps, cfg, False, None, o)
            own_step(m, twin if twin is not None else m, rng, batch, eps, cfg, frozen_reader, G_frozen, o)
            n_own += 1
        else:
            for mm in [m] + ([twin] if twin else []): teacher_step(mm, draw(i), rng, eps, cfg, frozen_reader and mm is m, o)
    return dict(arm=arm, seed=seed, options=o, curve=curve)


def table(res, arms):
    for arm in arms:
        e = [r['curve'][-1] for r in res if r['arm'] == arm]
        med = lambda key: np.median([x[key] for x in e])
        print(f"  {arm:44s} loss {med('loss'):5.2f}  solved {sum(x['loss'] < .2 for x in e):2d}/{len(e)}  level 2 done {sum(x['kl_nodes'] < .2 for x in e):2d}  valid {med('valid1'):.2f}/{med('valid2'):.2f}/{med('valid3'):.2f}"
              f"  read {med('read1'):.2f}/{med('read2'):.2f}/{med('read3'):.2f}  F2 refuses teacher {med('F2_refuses_teacher'):.3f} passes wrong {med('F2_passes_wrong'):.3f}  pairs {med('pairs'):.3f}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='/var/tmp/jbauer/grown_verifier/main.jsonl')
    ap.add_argument('--samples', type=float, default=4e6); ap.add_argument('--seeds', type=int, default=8); ap.add_argument('--seed0', type=int, default=0); ap.add_argument('--arms', default='|'.join(ARMS))
    ap.add_argument('--a', type=float, default=.1); ap.add_argument('--eps', type=float, default=.003); ap.add_argument('--watch', type=float, default=0); ap.add_argument('--set', type=int, default=0); ap.add_argument('--marks', type=int, default=30)
    ap.add_argument('--tie', default='tied'); ap.add_argument('--free2', action='store_true'); ap.add_argument('--given1', action='store_true'); ap.add_argument('--procs', type=int, default=30)
    ap.add_argument('--vrate', type=float, default=1., help='rate of the verdict step relative to eps'); ap.add_argument('--sleep_ok', action='store_true', help='sleep only on the children the verdict passes')
    ap.add_argument('--whole', action='store_true', help='one verdict per sample'); ap.add_argument('--slow3', type=float, default=1., help='rate of level 3 relative to eps'); ap.add_argument('--nogate3', action='store_true', help='level 3 plastic from the start'); ap.add_argument('--solo', type=float, default=1., help='local practice: probability that a group of the start level writes'); ap.add_argument('--nu', type=float, default=0., help='rate, relative to eps, at which a refused child is unlearned'); ap.add_argument('--freeze_at', type=float, default=0., help='sample count at which the freeze arms freeze the reader / copy the writer'); ap.add_argument('--rpe', action='store_true', help='verdict relative to the running pass rate, refused children demoted'); ap.add_argument('--resp', action='store_true', help='own samples: a child credits only the group that spoke most for it'); ap.add_argument('--resp_t', action='store_true', help='the same for teacher strings')
    ap.add_argument('--passgate', type=float, default=0., help='a level opens only when every child of the level below passes its memory at this rate in own samples'); ap.add_argument('--need', action='store_true', help='own samples go to the levels in proportion to their failure rate')
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    o = dict(a=args.a, eps=args.eps, samples=args.samples, watch=args.watch, set=args.set, marks=args.marks, tie=args.tie, free2=args.free2, given1=args.given1, vrate=args.vrate, sleep_ok=args.sleep_ok, whole=args.whole, slow3=args.slow3, nogate3=args.nogate3, solo=args.solo, nu=args.nu, freeze_at=args.freeze_at, rpe=args.rpe, resp=args.resp, resp_t=args.resp_t, passgate=args.passgate, need=args.need)
    arms = args.arms.split('|')
    res = [json.loads(line) for line in open(args.out)] if os.path.exists(args.out) else []      # one line per finished run: a restarted sweep goes on
    have = {(r['arm'], r['seed']) for r in res}
    jobs = [(arm, s, o) for s in range(args.seed0, args.seed0 + args.seeds) for arm in arms if (arm, s) not in have]
    t0 = time.time()
    with Pool(min(args.procs, max(len(jobs), 1))) as pool, open(args.out, 'a') as f:
        for r in tqdm(pool.imap_unordered(run, jobs, chunksize=1), total=len(jobs)):
            res.append(r); f.write(json.dumps(r) + '\n'); f.flush()
    print(f'{time.time() - t0:.0f} s -> {args.out}')
    table(res, arms)
