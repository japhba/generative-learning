"""Judged wake-sleep on a noisy Z_3 tree: one Helmholtz machine, Watching by classic wake-sleep, Practice by a verdict on own strings read back.

World (every sum mod 3), depth D, 3^D tokens. A group at level l = 1..D has a state k = (a, s); its three children are meant to show the
letters (a, a - s, a + s): they sum to zero and s = first - second is the group's class. For l = 1 the children are tokens: a token shows its
letter with fidelity a_0 (probability (1 + 2 a_0) / 3, each other letter (1 - a_0) / 3). For l >= 2 the children are groups of level l - 1:
a child's class is the meant letter with fidelity a_{l-1}, its own a is uniform. The root state is uniform. Single units and pairs of units
are uniform at every level; a level's rule shows only in triples (strength a^3).

Learner: the same tree of groups (K = 9 states, wiring given), nothing else. Writer logits V[l][g, k, c, h] (child c of group g in state k
shows h), root prior rho; reader logits U[l][g, k, c, h] and bias bU: q(k | children) = softmax(bU + sum_c U[g, k, c, h_c]). One pass, bottom-up,
a sampled state per group. All tables start as weak Gaussian noise.

Sources and updates (delta rules on the logits; batch means):
  wake      teacher string, read bottom-up into sampled states; the writer moves toward what was read, at the states that were read.
  sleep     own sample written top-down; the reader of every level moves toward the state that wrote, given the written children (Hinton 1995).
  practice  own sample written top-down, its tokens read back bottom-up. For every group the judge returns r = teacher share / own share of
            the pattern its three children show (tokens at level 1, the reader's states above; shares are running means, kept by the
            reader's probabilities of the top code). The writer moves with weight r - 1 at the state that wrote (three factors).
  exact     teacher string, exact posterior of the writer by sum-product (stronger baseline).
  rws       teacher string read P times by the same reader, readings weighted by p_W(x, z) / q_R(z | x) and normalised per string (reweighted
            wake-sleep, Bornschein and Bengio 2015; stronger baseline). rwswwP: the reader learns from the same readings; rwsstP: the stored
            strings of Watching instead of fresh ones; rwsP_practice: half the budget so, then practice.
The judge's teacher shares come from teacher strings read by the reader; nothing but the tokens of an own sample reaches reader and judge.

    python judged_wake_sleep.py theory
    python judged_wake_sleep.py watch --tag main --seeds 0 32        # phase 1, checkpoints
    python judged_wake_sleep.py arms --tag main --seeds 0 32         # phase 2 from the checkpoints
    python judged_wake_sleep.py mix --tag main --seeds 0 16          # interleaved, by own share
"""
import argparse
import copy
import itertools
import json
import os
import pickle
import re
import time
from collections import deque
from multiprocessing import Pool

os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
import numpy as np
from tqdm.auto import tqdm

Q, K = 3, 9
A_OF, S_OF = np.arange(K) // Q, np.arange(K) % Q                                  # state k = 3 a + s
MEANT = np.stack([A_OF, (A_OF - S_OF) % Q, (A_OF + S_OF) % Q], 1)                 # [k, c]: the letter child c is meant to show


def softmax(u):
    e = np.exp(u - u.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)


def draw(p, rng):
    """One index per row of p[..., S]."""
    return np.minimum((rng.random(p.shape[:-1] + (1,)) > p.cumsum(-1)).sum(-1), p.shape[-1] - 1)


def channel(a): return np.where(np.eye(Q, dtype=bool), (1 + 2 * a) / 3, (1 - a) / 3)        # [meant, shown]


def world_tables(D, a):
    """G[l][k, c, h]: tokens for l = 0, the 9 states of a child group above (class through the channel, own a uniform)."""
    G = [channel(a[0])[MEANT]]
    for l in range(1, D): G.append(channel(a[l])[MEANT][:, :, S_OF] / Q)
    return G


class World:
    def __init__(self, D=3, a=(0.925, 0.95, 0.95)):
        self.D, self.a, self.n = D, tuple(a), [Q ** (D - l) for l in range(1, D + 1)]
        self.G = world_tables(D, a)
        self.S = [Q] + [K] * (D - 1)

    def sample(self, rng, B, G=None, rho=None):
        """Top-down. Returns the states of every level (k[l][B, n_l]) and the tokens."""
        G = self.G if G is None else G
        k = [None] * self.D
        k[-1] = rng.integers(K, size=(B, 1)) if rho is None else draw(np.broadcast_to(rho, (B, 1, K)), rng)
        for l in range(self.D - 1, -1, -1):
            P = G[l][k[l]] if G[l].ndim == 3 else G[l][np.arange(self.n[l])[None], k[l]]
            ch = draw(P, rng).reshape(B, -1)
            if l: k[l - 1] = ch
        return k, ch


def loglik(x, G, rho, n):
    """log p(x) of a tree writer by the upward pass. G[l]: [k, c, h] (shared) or [g, k, c, h]."""
    B = len(x); lam = None
    for l in range(len(G)):
        g = G[l] if G[l].ndim == 4 else np.broadcast_to(G[l], (n[l],) + G[l].shape)
        if l == 0: m = g.transpose(0, 2, 3, 1)[np.arange(n[0])[None, :, None], np.arange(3)[None, None, :], x.reshape(B, n[0], 3)]     # [B, g, c, k]
        else: m = np.einsum('gkch,bgch->bgck', g, lam.reshape(B, n[l], 3, K))
        lam = m.prod(2)                                                                                                             # [B, g, k]
    return np.log(lam[:, 0] @ rho)


# ---------------------------------------------------------------------------------------------------------------- theory
def class_fidelity(b, b_assumed=None):
    """A group's three children show their letters with fidelity b. The reader draws the group's state from the posterior it would have
    if the fidelity were b_assumed (default b: calibrated). Returns the fidelity of the class it reads, E[omega^(read - true)], and the
    full channel C[true state, read state]."""
    b_assumed = b if b_assumed is None else b_assumed
    pats = np.array(list(itertools.product(range(Q), repeat=3)))                                # [27, 3] shown letters
    like = lambda f: channel(f)[MEANT[:, None, :], pats[None, :, :]].prod(2)                    # [k, pattern]
    post = like(b_assumed); post = post / post.sum(0, keepdims=True)
    C = like(b) @ post.T                                                                        # [true k, read k]
    same = S_OF[:, None] == S_OF[None, :]
    p0 = (C * same).sum(1).mean()
    return (3 * p0 - 1) / 2, C


def theory(D, a):
    """Fixed point of classic wake-sleep (writer = world composed with the reading channel of the level below) and what it costs."""
    lam, b = [], [a[0]]
    for l in range(1, D):
        lam.append(class_fidelity(b[-1])[0]); b.append(a[l] * lam[-1])
    lam.append(class_fidelity(b[-1])[0])
    return dict(b=b, lam=lam, G=world_tables(D, b))


def sharp_theory(D, a, sharp):
    """Fixed point of wake-sleep when the reader hands up a state drawn from its posterior raised to the power sharp[l] (1: classic; large:
    the most probable state). The table of a level settles where it equals the law of the read children given the read state."""
    pats = np.array(list(itertools.product(range(Q), repeat=3)))
    like = lambda f: channel(f)[MEANT[:, None, :], pats[None, :, :]].prod(2)                    # [k, pattern]
    hit = pats[None, :, :] == MEANT[:, None, :]; same = S_OF[:, None] == S_OF[None, :]; lam, bs, lams = 1.0, [], []
    for l in range(D):
        f = a[l] * lam; b = f
        for _ in range(5000):
            post = like(b) ** sharp[l]; post = post / post.sum(0, keepdims=True); joint = post * like(f).mean(0)[None]
            bn = (3 * ((joint[:, :, None] * hit).sum(1) / joint.sum(1)[:, None]).mean() - 1) / 2
            if abs(bn - b) < 1e-13: break
            b = 0.5 * b + 0.5 * bn
        lam = float((3 * ((like(f) @ post.T) * same).sum(1).mean() - 1) / 2); bs.append(float(bn)); lams.append(lam)
    return dict(b=bs, lam=lams, G=world_tables(D, bs))


def class_reading(b, b_assumed):
    """Fidelity and log score of the class when the three children show their letters with fidelity b and the reader draws the state
    from the posterior it would have at fidelity b_assumed."""
    pats = np.array(list(itertools.product(range(Q), repeat=3)))
    like = lambda f: channel(f)[MEANT[:, None, :], pats[None, :, :]].prod(2)                    # [k, pattern]
    post = like(b_assumed); post = post / post.sum(0, keepdims=True)
    pcls = (S_OF[:, None] == S_OF[None, :]).astype(float) @ post                                # [true k, pattern]: probability of the true class
    return float((3 * (like(b) * pcls).sum(1).mean() - 1) / 2), float((like(b) * np.log(pcls)).sum(1).mean())


def reading_of_teacher(a, sharp):
    """Per level: fidelity and log score of the class read from teacher strings. sharp = False: the reader of classic wake-sleep (it
    assumes the fidelity its children really have). sharp = True: a reader that has taken over the world's rules in Sleep."""
    lam, out = 1.0, []
    for l in range(len(a)): out.append(class_reading(a[l] * lam, a[l] if sharp else a[l] * lam)); lam = out[-1][0]
    return [o[0] for o in out], [o[1] for o in out]


def kl_of(w, G, rng, n_test=200000):
    """KL(world || tree writer with shared tables G) in nats, by sampling."""
    x = w.sample(rng, n_test)[1]; pi = np.full(K, 1 / K)
    return float((loglik(x, w.G, pi, w.n) - loglik(x, G, pi, w.n)).mean())


# ---------------------------------------------------------------------------------------------------------------- learner
class Learner:
    down = False                                            # Practice: a group's verdict also credits the writing of every group below it
    sharp = None                                            # per level: the reader's logits are multiplied by this factor when it reads (None: classic)

    def __init__(self, w, rng, sigma=0.3, homeo=0.):
        self.w, self.D, self.n, self.S, self.homeo = w, w.D, w.n, w.S, homeo
        self.V = [sigma * rng.standard_normal((n, K, 3, S)) for n, S in zip(self.n, self.S)]
        self.U = [sigma * rng.standard_normal((n, K, 3, S)) for n, S in zip(self.n, self.S)]
        self.bU = [np.zeros((n, K)) for n in self.n]
        self.rho = np.zeros(K)
        self.pT = [np.full((n, S ** 3), 1 / S ** 3) for n, S in zip(self.n, self.S)]            # judge: teacher share of every pattern
        self.pO = [np.full((n, S ** 3), 1 / S ** 3) for n, S in zip(self.n, self.S)]            #        own share
        self.gi = [np.arange(n) for n in self.n]

    def tables(self): return [softmax(v) for v in self.V]

    def write(self, rng, B):
        G = self.tables(); k = [None] * self.D
        k[-1] = draw(np.broadcast_to(softmax(self.rho), (B, 1, K)), rng)
        for l in range(self.D - 1, -1, -1):
            ch = draw(G[l][self.gi[l][None], k[l]], rng).reshape(B, -1)
            if l: k[l - 1] = ch
        return k, ch

    def read(self, x, rng, mean=False):
        """Bottom-up, one pass. Returns the sampled state and the reader's probabilities of every group, [B, n_l] and [B, n_l, K]."""
        B, kh, q, child = len(x), [], [], x
        for l in range(self.D):
            ch = child.reshape(B, self.n[l], 3)
            Ut = self.U[l].transpose(0, 2, 3, 1)                                                # [g, c, h, k]
            logit = self.bU[l][None] + Ut[self.gi[l][None, :, None], np.arange(3)[None, None, :], ch].sum(2)
            q.append(softmax(logit if self.sharp is None else logit * self.sharp[l])); kh.append(draw(q[-1], rng)); child = kh[-1]
        return kh, q

    # ------------------------------------------------------------------ updates
    def _writer_step(self, l, state, child, wgt, lr):
        """V[l][g, state, c, :] moves toward onehot(child) with weight wgt[B, g] (the delta rule of a softmax row, batch mean)."""
        B, n, S = state.shape[0], self.n[l], self.S[l]
        P = softmax(self.V[l])
        row = self.gi[l][None] * K + state                                                      # [B, g]
        tot = np.bincount(row.ravel(), weights=wgt.ravel(), minlength=n * K).reshape(n, K)
        idx = (row[:, :, None] * 3 + np.arange(3)[None, None]) * S + child.reshape(B, n, 3)
        cnt = np.bincount(idx.ravel(), weights=np.repeat(wgt, 3, 1).ravel(), minlength=n * K * 3 * S).reshape(n, K, 3, S)
        self.V[l] += lr / B * (cnt - tot[:, :, None, None] * P); self.balance(l)

    def balance(self, l):
        """Homeostasis of the writer: every state of a child is used equally often, averaged over the states of its parent (a bias per
        child state, moved against the log of its use; the root uses its states equally and its prior is not learned)."""
        if self.homeo: self.V[l] -= self.homeo * np.log(softmax(self.V[l]).mean(1) * self.S[l])[:, None]

    def _root_step(self, state, wgt, lr):
        if self.homeo: return
        tot = np.bincount(state[:, 0], weights=wgt[:, 0], minlength=K)
        self.rho += lr / len(state) * (tot - wgt.sum() * softmax(self.rho))

    def wake(self, x, rng, lr, levels=None):
        kh, q = self.read(x, rng); child = [x] + kh[:-1]
        for l in (range(self.D) if levels is None else levels): self._writer_step(l, kh[l], child[l], np.ones(kh[l].shape), lr)
        if levels is None or self.D - 1 in levels: self._root_step(kh[-1], np.ones(kh[-1].shape), lr)
        return kh, q

    def sleep(self, k, x, lr, levels=None, wgt=None):
        """Reader of every level toward the state that wrote, from the written children (wgt[B]: a weight per sample)."""
        B, child = len(x), [x] + k[:-1]
        for l in (range(self.D) if levels is None else levels):
            ch = child[l].reshape(B, self.n[l], 3)
            Ut = self.U[l].transpose(0, 2, 3, 1)
            q = softmax(self.bU[l][None] + Ut[self.gi[l][None, :, None], np.arange(3)[None, None, :], ch].sum(2))
            err = -q; np.put_along_axis(err, k[l][:, :, None], 1 + np.take_along_axis(err, k[l][:, :, None], 2), 2)
            if wgt is not None: err = err * wgt[:, None, None]
            oh = np.eye(self.S[l])[ch]                                                          # [B, g, c, h]
            self.U[l] += lr / B * np.einsum('bgk,bgch->gkch', err, oh)
            self.bU[l] += lr / B * err.sum(0)

    def log_joint(self, x, k):
        """log p_W(x, z) of strings x[B] with the states k[l][B, n_l] as their causes."""
        B = len(x); G = self.tables(); child = [x] + k[:-1]; lp = np.log(softmax(self.rho))[k[-1][:, 0]]
        for l in range(self.D): lp = lp + np.log(G[l][self.gi[l][None, :, None], k[l][:, :, None], np.arange(3)[None, None, :], child[l].reshape(B, self.n[l], 3)]).sum((1, 2))
        return lp

    def patterns(self, x, q):
        """What every group's three children show, as the reader has it: token triples at level 1 (index), products of the children's
        reader probabilities above ([B, n_l, 729])."""
        B = len(x); out = [(x.reshape(B, self.n[0], 3) * Q ** np.arange(3)).sum(2)]
        for l in range(1, self.D):
            c = q[l - 1].reshape(B, self.n[l], 3, K)
            out.append(np.einsum('bgi,bgj,bgk->bgijk', c[:, :, 0], c[:, :, 1], c[:, :, 2]).reshape(B, self.n[l], K ** 3))
        return out

    def count(self, pat, which, rate):
        tab = self.pT if which == 'T' else self.pO
        for l in range(self.D):
            if l == 0: f = np.stack([np.bincount(pat[0][:, g], minlength=Q ** 3) for g in range(self.n[0])]) / len(pat[0])
            else: f = pat[l].mean(0)
            tab[l] += rate * (f - tab[l])

    def verdict(self, pat, pO=None, clip=20., floor=1e-5):
        """r[l][B, n_l]: teacher share over own share of the pattern (averaged over the reader's probabilities of the pattern)."""
        pO = self.pO if pO is None else pO; out = []
        for l in range(self.D):
            ratio = np.minimum((self.pT[l] + floor) / (pO[l] + floor), clip)
            out.append(ratio[self.gi[0][None], pat[0]] if l == 0 else np.einsum('bgp,gp->bg', pat[l], ratio))
        return out

    def practice(self, k, x, r, lr, levels=None, credit=None, down=None):
        """Writer toward what was written, weight r - 1, at the state that wrote (credit: other states to credit, e.g. the read ones).
        down: the weight of a group is its own verdict plus those of all groups above it (the verdict of a group reaches its subtree)."""
        st = k if credit is None else credit; child = [x] + st[:-1]; wgt = [ri - 1 for ri in r]
        if self.down if down is None else down:
            for l in range(self.D - 2, -1, -1): wgt[l] = wgt[l] + np.repeat(wgt[l + 1], 3, 1)
        for l in (range(self.D) if levels is None else levels): self._writer_step(l, st[l], child[l], wgt[l], lr)
        if levels is None or self.D - 1 in levels: self._root_step(st[-1], wgt[-1], lr)

    def exact(self, x, lr):
        """Gradient step on log p_W(x) with the exact posterior (upward and downward pass)."""
        B, D, n = len(x), self.D, self.n; G = self.tables(); lam, m = [], []
        for l in range(D):
            if l == 0: ml = G[0].transpose(0, 2, 3, 1)[self.gi[0][None, :, None], np.arange(3)[None, None, :], x.reshape(B, n[0], 3)]
            else: ml = np.einsum('gkch,bgch->bgck', G[l], lam[-1].reshape(B, n[l], 3, K))
            m.append(ml); lam.append(ml.prod(2))
        pi = softmax(self.rho); beta = np.broadcast_to(pi, (B, 1, K)); px = (lam[-1][:, 0] * pi).sum(1)
        if not self.homeo: self.rho += lr / B * ((beta * lam[-1] / px[:, None, None])[:, 0] - pi).sum(0)
        for l in range(D - 1, -1, -1):
            gam = beta * lam[l] / px[:, None, None]                                             # [B, g, k] posterior of the state
            rest = np.stack([m[l][:, :, [1, 2]].prod(2), m[l][:, :, [0, 2]].prod(2), m[l][:, :, [0, 1]].prod(2)], 2)    # [B, g, c, k]
            if l == 0:
                oh = np.eye(Q)[x.reshape(B, n[0], 3)]                                           # [B, g, c, h]
                xi = np.einsum('bgk,bgch->gkch', gam, oh)
            else:
                lc = lam[l - 1].reshape(B, n[l], 3, K)
                joint = np.einsum('bgk,bgck,gkch,bgch->bgkch', beta, rest, G[l], lc)            # unnormalised joint of state and child state
                xi = (joint / px[:, None, None, None, None]).sum(0)
                beta_child = np.einsum('bgk,bgck,gkch->bgch', beta, rest, G[l]).reshape(B, n[l - 1], K)
            self.V[l] += lr / B * (xi - gam.sum(0)[:, :, None, None] * G[l]); self.balance(l)
            if l: beta = beta_child

    # ------------------------------------------------------------------ read-outs
    def classes(self):
        """cls[l][g, k]: the class that state k of group g stands for, from the modes of the writer's tables (level 1: token triple)."""
        cls = []
        for l in range(self.D):
            mode = self.V[l].argmax(-1)                                                         # [g, k, c]
            if l: mode = cls[-1][(self.gi[l][:, None] * 3 + np.arange(3)[None])[:, None, :], mode]      # class of the modal child state
            cls.append((mode[..., 0] - mode[..., 1]) % Q)
        return cls

    def world_table(self, l, cls):
        """The world's table of level l + 1 written in the learner's own labels: every state stands for the world state its modal
        children show, and a child's states are used equally within a class."""
        mode = self.V[l].argmax(-1); n = self.n[l]
        let = mode if l == 0 else cls[l - 1][(self.gi[l][:, None] * 3 + np.arange(3)[None])[:, None, :], mode]      # [g, k, c] letters shown
        meant = MEANT[let[..., 0] * Q + (let[..., 0] - let[..., 1]) % Q]                         # [g, k, c] letters the state means
        if l == 0: return channel(self.w.a[0])[meant]
        cc = cls[l - 1].reshape(n, 3, K)                                                        # class of every state of every child
        size = np.stack([(cc == c).sum(-1) for c in range(Q)], -1)                              # [g, c, class] states per class
        return channel(self.w.a[l])[meant[..., None], cc[:, None]] / np.maximum(np.take_along_axis(size, cc, -1), 1)[:, None]

    def score(self, xt, kt, rng, n_own=8192):
        """Population loss, the share of valid triples the writer writes at every level, and how well teacher strings are read."""
        w = self.w; pi = np.full(K, 1 / K)
        G = self.tables(); lw = loglik(xt, w.G, pi, w.n); out = dict(loss=float((lw - loglik(xt, G, softmax(self.rho), self.n)).mean()))
        cls = self.classes(); k, x = self.write(rng, n_own); child = [x] + k[:-1]
        out['rowsd1'] = float(((3 * G[0].max(-1) - 1) / 2).std())                                # spread of the fidelity of the token rows
        for l in range(self.D):                                                                 # loss if level l + 1 alone were the world's table
            Gl = list(G); Gl[l] = self.world_table(l, cls); out[f'fix{l + 1}'] = float((lw - loglik(xt, Gl, softmax(self.rho), self.n)).mean())
        for l in range(self.D):
            let = child[l].reshape(n_own, self.n[l], 3)
            if l: let = cls[l - 1][(self.gi[l][:, None] * 3 + np.arange(3)[None])[None], let]
            out[f'valid{l + 1}'] = float((let.sum(2) % Q == 0).mean())
        kh, q = self.read(xt, rng)
        for l in range(self.D):
            agree = cls[l][self.gi[l][None], kh[l]] == S_OF[kt[l]]
            out[f'read{l + 1}'] = float((3 * agree.mean() - 1) / 2)                              # fidelity of the class read from teacher strings
            pc = np.stack([(q[l] * (cls[l][None] == c)).sum(-1) for c in range(Q)], -1)          # the reader's probability of every class
            out[f'll{l + 1}'] = float(np.log(np.take_along_axis(pc, S_OF[kt[l]][..., None], -1) + 1e-12).mean())    # log score of the true class
            mi = []
            for g in range(self.n[l]):                                                          # information on the true class, per group
                joint = np.zeros((K, Q)); np.add.at(joint, (kh[l][:, g], S_OF[kt[l][:, g]]), 1); joint /= joint.sum(); nz = joint > 0
                mi.append((joint[nz] * np.log(joint[nz] / np.outer(joint.sum(1), joint.sum(0))[nz])).sum())
            out[f'mi{l + 1}'] = float(np.mean(mi))
        return out


# ---------------------------------------------------------------------------------------------------------------- protocol
def at_fixed_point(w, rng, noise=0.05, homeo=0.):
    """A learner placed at the fixed point of classic wake-sleep that the theory predicts (writer = world through the reading channel,
    reader = its inverse on written states), with weak noise on every logit."""
    L = Learner(w, rng, sigma=noise, homeo=homeo); G = theory(w.D, w.a)['G']
    for l in range(w.D): L.V[l] += np.log(G[l])[None]; L.U[l] += np.log(G[l])[None]
    return L


def watch_step(L, w, rng, B, lr, rate, x=None):
    """Classic wake-sleep: one batch of teacher strings (wake; the judge takes its teacher shares), one batch of dreams (sleep; own shares)."""
    x = w.sample(rng, B)[1] if x is None else x
    kh, q = L.wake(x, rng, lr); L.count(L.patterns(x, q), 'T', rate)
    k, xo = L.write(rng, B); L.sleep(k, xo, lr)
    L.count(L.patterns(xo, L.read(xo, rng)[1]), 'O', rate)
    return x


def judge_pass(L, w, rng, B, steps, X=None):
    """Teacher shares and own shares as plain averages over `steps` batches read by the current reader (no learning)."""
    for l in range(L.D): L.pT[l][:] = 0; L.pO[l][:] = 0
    for i in range(steps):
        x = w.sample(rng, B)[1] if X is None else X[rng.integers(len(X), size=B)]
        L.count(L.patterns(x, L.read(x, rng)[1]), 'T', 1 / (i + 1))
        xo = L.write(rng, B)[1]; L.count(L.patterns(xo, L.read(xo, rng)[1]), 'O', 1 / (i + 1))


def source_shares(L, src, rng, B, steps):
    """Shares of the patterns that strings written by `src` show when L reads them (plain average)."""
    pF = [np.zeros_like(p) for p in L.pO]
    for i in range(steps):
        xo = src.write(rng, B)[1]; pat = L.patterns(xo, L.read(xo, rng)[1])
        for l in range(L.D): pF[l] += ((np.stack([np.bincount(pat[0][:, g], minlength=Q ** 3) for g in range(L.n[0])]) / B if l == 0 else pat[l].mean(0)) - pF[l]) / (i + 1)
    return pF


def track(pF, pat, rate):
    for l in range(len(pF)): pF[l] += rate * ((np.stack([np.bincount(pat[0][:, g], minlength=Q ** 3) for g in range(pF[0].shape[0])]) / len(pat[0]) if l == 0 else pat[l].mean(0)) - pF[l])


ARMS = ('teacher', 'sleep', 'practice', 'flywheel', 'readcredit', 'twin', 'twin_live', 'exact', 'relapse', 'twin_shadow', 'twin_iw', 'own_iw', 'twin_probe', 'rand_probe', 'teacher_probe', 'scalar', 'scalar_fly', 'flywheel_thin', 'rws4', 'rws16', 'rwsww4', 'rwsww16', 'rws64', 'rwsww64', 'rwsst16', 'rwsstww16', 'rws4_practice', 'rws16_practice')
TWO = dict(relapse=('flywheel', 'teacher'), rws4_practice=('rws4', 'practice'), rws16_practice=('rws16', 'practice'))     # arms of two halves


def arm_step(arm, L, w, rng, B, lr, rate, st):
    """One batch of phase 2. Returns (teacher strings used, own or foreign strings used)."""
    if arm == 'teacher':                                    # classic wake-sleep goes on: fresh teacher strings, dreams for the reader
        watch_step(L, w, rng, B, lr, rate); return B, B
    if arm == 'exact':                                      # fresh teacher strings, exact posterior (stronger baseline)
        L.exact(w.sample(rng, B)[1], lr); return B, 0
    if arm == 'sleep':                                      # own samples without the verdict: the reader alone learns
        k, xo = L.write(rng, B); L.sleep(k, xo, lr); return 0, B
    if arm in ('practice', 'flywheel', 'flywheel_thin'):    # own samples read back, verdict, credit at the state that wrote
        k, xo = L.write(rng, B); kh, q = L.read(xo, rng); pat = L.patterns(xo, q)
        L.count(pat, 'O', rate); L.practice(k, xo, L.verdict(pat), lr)
        if arm != 'practice':                               # the reader follows the writer; stored teacher strings are read again for the judge
            L.sleep(k, xo, lr); st['i'] = st.get('i', 0) + 1
            if arm == 'flywheel' or st['i'] % 8 == 0:       # flywheel_thin: one batch of stored strings for every eight batches of own samples
                x = st['X'][rng.integers(len(st['X']), size=B)]; L.count(L.patterns(x, L.read(x, rng)[1]), 'T', rate)
        return 0, B
    if arm in ('scalar', 'scalar_fly'):                     # one number per sample: the product of the group verdicts, credited at every state that wrote
        k, xo = L.write(rng, B); kh, q = L.read(xo, rng); pat = L.patterns(xo, q); L.count(pat, 'O', rate); r = L.verdict(pat)
        R = np.minimum(np.prod(np.concatenate(r, 1), 1, keepdims=True), 20.); L.practice(k, xo, [np.broadcast_to(R, ri.shape) for ri in r], lr)
        if arm == 'scalar_fly':
            L.sleep(k, xo, lr); x = st['X'][rng.integers(len(st['X']), size=B)]; L.count(L.patterns(x, L.read(x, rng)[1]), 'T', rate)
        return 0, B
    if arm.startswith('rws'):                               # reweighted wake-sleep (Bornschein & Bengio 2015): P readings of every teacher string, weighted
        m = re.fullmatch(r'rws(st)?(ww)?(\d+)', arm); stored, ww, P = bool(m[1]), bool(m[2]), int(m[3])        # by p_W(x, z) / q_R(z | x), normalised per string
        if stored: st['S'] += B                             # rwsst: no fresh string, the stored strings of Watching are read again
        x = np.tile(st['X'][rng.integers(len(st['X']), size=B)] if stored else w.sample(rng, B)[1], (P, 1)); kh, q = L.read(x, rng)
        lw = L.log_joint(x, kh) - sum(np.log(np.take_along_axis(q[l], kh[l][..., None], 2)[..., 0]).sum(1) for l in range(L.D))
        wt = P * softmax(lw.reshape(P, B).T).T.reshape(-1); child = [x] + kh[:-1]
        for l in range(L.D): L._writer_step(l, kh[l], child[l], np.broadcast_to(wt[:, None], kh[l].shape), lr)
        if ww: L.sleep(kh, x, lr, wgt=wt); return 0 if stored else B, 0      # ww: the reader learns from the same weighted readings (no own sample at all)
        k, xo = L.write(rng, B); L.sleep(k, xo, lr); return 0 if stored else B, B
    if arm in ('readcredit', 'twin', 'twin_live', 'twin_shadow', 'twin_iw', 'own_iw'):       # verdict, credit at the states the reader assigns
        if arm == 'twin_live': arm_step('practice', st['twin'], w, rng, B, lr, rate, None)       # the twin practices on its own strings
        if arm == 'twin_shadow': arm_step('readcredit', st['twin'], w, rng, B, lr, rate, None)   # ... by the very rule the learner uses
        xo = (L if arm in ('readcredit', 'own_iw') else st['twin']).write(rng, B)[1]
        kh, q = L.read(xo, rng); pat = L.patterns(xo, q)
        if arm in ('readcredit', 'own_iw'): L.count(pat, 'O', rate); r = L.verdict(pat)
        else: track(st['pF'], pat, rate); r = L.verdict(pat, pO=st['pF'])
        if arm.endswith('_iw'): r = [ri + 1 for ri in r]    # weight r instead of r - 1: the string stands in for a teacher string
        L.practice(None, xo, r, lr, credit=kh, down=False if arm.endswith('_iw') else None); return 0, B
    if arm.endswith('_probe'):                              # another string as a probe: own samples only keep the own shares up to date; the verdict
        xo = L.write(rng, B)[1]; L.count(L.patterns(xo, L.read(xo, rng)[1]), 'O', rate)         # compares teacher and own shares of the pattern
        xp = st['twin'].write(rng, B)[1] if arm == 'twin_probe' else rng.integers(Q, size=xo.shape) if arm == 'rand_probe' else w.sample(rng, B)[1]     # the probe shows
        kh, q = L.read(xp, rng); L.practice(None, xp, L.verdict(L.patterns(xp, q)), lr, credit=kh)                                                      # credit where it is read
        return (B, B) if arm == 'teacher_probe' else (0, 2 * B)
    raise ValueError(arm)


def eval_steps(n, m=26): return set(np.unique(np.round(np.geomspace(8, n, m)).astype(int)).tolist()) | {n}


def ckpt_path(cfg, seed, which=None): return os.path.join(cfg['dir'], f"ckpt_{cfg['tag']}{cfg['ckpt'] if which is None else which}_s{seed}.pkl")


def watch(job):
    """Phase 1 for one seed: classic wake-sleep on fresh teacher strings from a blank start (or from the predicted fixed point). Checkpoints
    after p_early and after p1 teacher strings: the learner, the last n_store strings as the stored set, and the judge's shares as plain
    averages over the stored set under the reader of that moment."""
    cfg, seed = job; rng = np.random.default_rng([seed, 0]); w = World(cfg['D'], cfg['a']); B = cfg['B']
    kt, xt = w.sample(np.random.default_rng(10 ** 6), cfg['n_test'])
    L = Learner(w, rng, homeo=cfg['homeo']) if cfg['start'] == 'scratch' else at_fixed_point(w, rng, homeo=cfg['homeo'])
    if cfg['sharp']: L.sharp = tuple(cfg['sharp'])
    n = cfg['p1'] // B; ev = eval_steps(n, 40); keep, rows = deque(maxlen=cfg['n_store'] // B), []
    marks = {p // B: which for which, p in (('early', cfg['p_early']), ('', cfg['p1'])) if p}
    for step in range(1, n + 1):
        keep.append(watch_step(L, w, rng, B, cfg['lr'], cfg['rate']).astype(np.int8))
        if step in ev: rows.append(dict(seed=seed, arm='watch', T=step * B, O=step * B, **L.score(xt, kt, rng)))
        if step in marks:
            X = np.concatenate(keep); Lc = copy.deepcopy(L); judge_pass(Lc, w, rng, B, cfg['judge_steps'], X.astype(np.int64))
            with open(ckpt_path(cfg, seed, marks[step]), 'wb') as f: pickle.dump(dict(L=Lc, X=X), f)
    return rows


def phase2(job):
    """One arm from one seed's checkpoint. The twin of seed s is seed s ^ 1."""
    cfg, seed, arm = job; B, lr, rate = cfg['B'], cfg['lr'], cfg['rate']
    with open(ckpt_path(cfg, seed), 'rb') as f: ck = pickle.load(f)
    L, w = ck['L'], ck['L'].w; st = dict(X=ck['X'].astype(np.int64), S=0); rng = np.random.default_rng([seed, 1 + ARMS.index(arm)]); L.down = bool(cfg['down'])
    kt, xt = w.sample(np.random.default_rng(10 ** 6), cfg['n_test'])
    if cfg['sharp']: L.sharp = tuple(cfg['sharp']); judge_pass(L, w, rng, B, cfg['judge_steps'], st['X'])      # the judge's shares under the sharpened reader
    if arm in ('twin', 'twin_live', 'twin_shadow', 'twin_iw', 'twin_probe'):
        with open(ckpt_path(cfg, seed ^ 1), 'rb') as f: st['twin'] = pickle.load(f)['L']
        st['twin'].down = L.down
        if cfg['sharp']: st['twin'].sharp = tuple(cfg['sharp'])
        st['pF'] = source_shares(L, st['twin'], rng, B, cfg['judge_steps'])
    n = cfg['p2'] // B * (cfg['long'] if arm == 'teacher' else 1); ev = eval_steps(n); T = O = 0
    rows = [dict(seed=seed, arm=arm, T=0, O=0, S=0, **L.score(xt, kt, rng))]                  # T fresh teacher strings, O own or foreign strings, S stored strings read again by rwsst
    for step in range(1, n + 1):
        now = TWO[arm][step > n // 2] if arm in TWO else arm
        if arm.endswith('_practice') and step == n // 2 + 1: judge_pass(L, w, rng, B, cfg['judge_steps'], st['X'])  # Practice after Watching with several readings: the judge's shares under the reader of that moment
        dT, dO = arm_step(now, L, w, rng, B, lr, rate, st); T += dT; O += dO
        if step in ev or (arm in TWO and step == n // 2): rows.append(dict(seed=seed, arm=arm, T=T, O=O, S=st['S'], **L.score(xt, kt, rng)))
    if arm == 'practice':                                   # strictly offline: the reader was frozen; now Sleep alone on the improved writer
        for step in range(1, cfg['p_sleep'] // B + 1):
            arm_step('sleep', L, w, rng, B, lr, rate, st); O += B
            if step in eval_steps(cfg['p_sleep'] // B, 8): rows.append(dict(seed=seed, arm='practice+sleep', T=T, O=O, S=st['S'], **L.score(xt, kt, rng)))
    if cfg['argmax_end']:                                   # the final reader on teacher strings: a drawn state per group, and its most probable state
        for name, sharp in (('drawn', L.sharp), ('most probable', (50.,) * L.D)):
            Ls = copy.deepcopy(L); Ls.sharp = sharp; rows.append(dict(seed=seed, arm=f'{arm}|{name}', T=T, O=O, S=st['S'], **Ls.score(xt, kt, np.random.default_rng([seed, 99]))))
    return rows


def mix(job):
    """Interleaved from a blank start: of every 8 batches, 8 f are own samples (Sleep; with `judged` also the verdict and the three-factor
    step) and the rest teacher strings (wake; teacher shares). Rows by total samples."""
    cfg, seed, f, judged = job; rng = np.random.default_rng([seed, 100 + int(1000 * f) + judged]); w = World(cfg['D'], cfg['a']); B, lr, rate = cfg['B'], cfg['lr'], cfg['rate']
    kt, xt = w.sample(np.random.default_rng(10 ** 6), cfg['n_test']); L = Learner(w, rng, homeo=cfg['homeo']); L.down = bool(cfg['down']); L.sharp = tuple(cfg['sharp']) if cfg['sharp'] else None
    n = cfg['p_mix'] // B; ev = eval_steps(n); rows = []; T = O = 0; n_own = int(round(8 * f))
    for step in range(1, n + 1):
        if (step * n_own) // 8 > ((step - 1) * n_own) // 8:                     # own batch (spread evenly)
            k, xo = L.write(rng, B); pat = L.patterns(xo, L.read(xo, rng)[1]); L.count(pat, 'O', rate); O += B
            if judged: L.practice(k, xo, L.verdict(pat), lr)
            L.sleep(k, xo, lr)
        else:
            x = w.sample(rng, B)[1]; kh, q = L.wake(x, rng, lr); L.count(L.patterns(x, q), 'T', rate); T += B
        if step in ev: rows.append(dict(seed=seed, arm='mix', f=f, judged=judged, T=T, O=O, **L.score(xt, kt, rng)))
    return rows


def surface(job):
    """Can shallow statistics tell own samples from teacher strings at the checkpoint? For singles and pairs of tokens (every pair of the
    27 positions) and for the triples of classes the reader reads at levels 1 and 2 (the patterns the rules of levels 2 and 3 live in):
    the squared distance between the frequency vectors of N own samples and N teacher strings, over the same distance between two
    sets of N teacher strings. 1 means: not told apart at this N."""
    cfg, seed = job; N = cfg['n_surface']
    with open(ckpt_path(cfg, seed), 'rb') as f: L = pickle.load(f)['L']
    w, rng = L.w, np.random.default_rng([seed, 999]); n = L.n[0] * 3; cls = L.classes()
    def feats(x):
        one = np.eye(Q)[x].reshape(len(x), -1)                                                  # [N, 81]
        pair = (one.T @ one) / len(x); iu = np.triu_indices(n, 1); pair = pair.reshape(n, Q, n, Q).transpose(0, 2, 1, 3)[iu].ravel()
        kh, q = L.read(x, rng); out = dict(single=one.mean(0), pair=pair)
        for l in (1, 2):
            c = cls[l - 1][L.gi[l - 1][None], kh[l - 1]].reshape(len(x), L.n[l], 3)             # classes read from the children of every level-(l+1) group
            out[f'classes{l}'] = np.stack([np.bincount((c[:, g] * Q ** np.arange(3)).sum(1), minlength=27) for g in range(L.n[l])]).ravel() / len(x)
        return out
    fo, fa, fb = feats(L.write(rng, N)[1]), feats(w.sample(rng, N)[1]), feats(w.sample(rng, N)[1])
    return [dict(seed=seed, arm='surface', T=0, O=0, **{k: float(((fo[k] - fa[k]) ** 2).sum() / ((fb[k] - fa[k]) ** 2).sum()) for k in fo})]


def temper(job):
    """Evaluation only: how the checkpoint's reader reads teacher strings when its logits are multiplied by one factor per level. `matched`
    turns a reader calibrated for the fidelity at the fixed point of classic wake-sleep into one that assumes the world's fidelity."""
    cfg, seed = job; a = cfg['a']; th = theory(cfg['D'], a); llr = lambda f: np.log((1 + 2 * f) / (1 - f))
    with open(ckpt_path(cfg, seed), 'rb') as f: L = pickle.load(f)['L']
    kt, xt = L.w.sample(np.random.default_rng(10 ** 6), cfg['n_test']); rows = []
    for name, sharp in (('calibrated', None), ('matched', tuple(float(llr(a[l]) / llr(th['b'][l])) for l in range(cfg['D']))), ('most probable', (50.,) * cfg['D'])):
        Ls = copy.deepcopy(L); Ls.sharp = sharp; out = Ls.score(xt, kt, np.random.default_rng([seed, 99]))
        rows.append(dict(seed=seed, arm=name, T=0, O=0, sharp=sharp, **out))
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['theory', 'watch', 'arms', 'mix', 'surface', 'temper'])
    ap.add_argument('--D', type=int, default=3); ap.add_argument('--a', type=float, nargs='+', default=[0.925, 0.95, 0.95])
    ap.add_argument('--B', type=int, default=512); ap.add_argument('--lr', type=float, default=3.0); ap.add_argument('--rate', type=float, default=0.02)
    ap.add_argument('--p1', type=int, default=10_240_000); ap.add_argument('--p2', type=int, default=3_072_000); ap.add_argument('--p_sleep', type=int, default=512_000)
    ap.add_argument('--long', type=int, default=1); ap.add_argument('--p_mix', type=int, default=16_384_000)
    ap.add_argument('--start', choices=['scratch', 'fixed'], default='scratch'); ap.add_argument('--tag', default='main')
    ap.add_argument('--seeds', type=int, nargs=2, default=[0, 8]); ap.add_argument('--arms', nargs='+', default=list(ARMS)); ap.add_argument('--fracs', type=float, nargs='+', default=[0.125, 0.25, 0.5, 0.75, 0.875])
    ap.add_argument('--n_test', type=int, default=16384); ap.add_argument('--n_surface', type=int, default=200000); ap.add_argument('--n_store', type=int, default=131072); ap.add_argument('--judge_steps', type=int, default=400)
    ap.add_argument('--procs', type=int, default=24); ap.add_argument('--dir', default='/var/tmp/jbauer/judged_wake_sleep'); ap.add_argument('--suffix', default=''); ap.add_argument('--ckpt', default=''); ap.add_argument('--p_early', type=int, default=0); ap.add_argument('--homeo', type=float, default=0.5); ap.add_argument('--down', type=int, default=0); ap.add_argument('--sharp', type=float, nargs='+', default=None); ap.add_argument('--argmax_end', type=int, default=0)
    cfg = vars(ap.parse_args()); os.makedirs(cfg['dir'], exist_ok=True); seeds = range(*cfg['seeds'])
    if cfg['cmd'] == 'theory':
        w = World(cfg['D'], cfg['a']); a = cfg['a']; th = theory(cfg['D'], a); rng = np.random.default_rng(0)
        out = dict(a=a, lam=th['lam'], b=th['b'], share=[(b / x) ** 3 for b, x in zip(th['b'], a)], valid_ws=[(1 + 2 * b ** 3) / 3 for b in th['b']], valid_world=[(1 + 2 * x ** 3) / 3 for x in a])
        out['loss_ws'] = float(np.mean([kl_of(w, th['G'], rng) for _ in range(5)]))
        out['loss_flat_above'] = [float(kl_of(w, world_tables(cfg['D'], list(th['b'][:l]) + [0.] * (cfg['D'] - l)), rng)) for l in range(1, cfg['D'])]      # levels above l unwritten
        out['read_before'], out['ll_before'] = reading_of_teacher(a, False); out['read_after'], out['ll_after'] = reading_of_teacher(a, True)
        out['F_small'] = {str(b): class_fidelity(b)[0] / b ** 4 for b in (0.02, 0.05, 0.1, 0.2)}
        out['sharp'] = {}
        for name, sh in (('2 above level 1', [1.] + [2.] * (cfg['D'] - 1)), ('16 everywhere', [16.] * cfg['D'])):       # a reader that hands up a sharpened code
            ts = sharp_theory(cfg['D'], a, sh); out['sharp'][name] = dict(b=ts['b'], lam=ts['lam'], share=[(b / x) ** 3 for b, x in zip(ts['b'], a)], loss=float(np.mean([kl_of(w, ts['G'], rng) for _ in range(5)])))
        out['sharp_deeper'] = [(b / x) ** 3 for b, x in zip(sharp_theory(6, [0.925] + [0.95] * 5, [1.] + [2.] * 5)['b'], [0.925] + [0.95] * 5)]
        out['deeper'] = {str(al): [(b / x) ** 3 for b, x in zip(theory(6, al)['b'], al)] for al in ([0.925] + [0.95] * 5, [0.97] + [0.98] * 5, [0.925] + [1 - 1e-9] * 5, [0.99] + [0.99] * 5)}
        for k, v in out.items(): print(k, np.round(v, 3) if isinstance(v, (list, float)) else v)
        with open(os.path.join(cfg['dir'], 'theory.json'), 'w') as f: json.dump(out, f, indent=1)
        return
    jobs = dict(watch=[(cfg, s) for s in seeds], arms=[(cfg, s, a) for s in seeds for a in cfg['arms']], mix=[(cfg, s, f, j) for s in seeds for f in cfg['fracs'] for j in (0, 1)], surface=[(cfg, s) for s in seeds], temper=[(cfg, s) for s in seeds])[cfg['cmd']]
    fn = dict(watch=watch, arms=phase2, mix=mix, surface=surface, temper=temper)[cfg['cmd']]; out = os.path.join(cfg['dir'], f"{cfg['tag']}_{cfg['cmd']}{cfg['suffix']}.jsonl")
    with Pool(min(cfg['procs'], len(jobs))) as pool, open(out, 'w') as f:
        f.write(json.dumps(dict(config={k: v for k, v in cfg.items()})) + '\n')
        for rows in tqdm(pool.imap_unordered(fn, jobs), total=len(jobs), desc=cfg['cmd']):
            for r in rows: f.write(json.dumps(r) + '\n')
            f.flush()
    print(out)


if __name__ == '__main__': main()
