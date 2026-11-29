"""Binding under several levels above: a depth-L winner-take-all network on the tied block world (L = 3: two levels above the checks).

World: C = 2^(L-1) checks of three blocks (symbols in Z_q, a check holds if its symbols sum to 0 mod q, its class is s1 - s2). Above the checks a
binary tree: every node holds a value in Z_q, the top uniform; a node's first child copies it, its second child adds a shift drawn uniformly from
{0, ..., m_l - 1} (m_l productions of a level-l node; m_l = q: the two children independent, no tie). The check classes are the leaves. m lists
the productions bottom up (m[0]: level 2, the pair classes; m[1]: level 3, the top for C = 4). Teacher uniform on the valid strings; single
symbols and symbol pairs uniform. L = 2 with m = [m2] is the world of tied_binding.py.

Learner (separate reader R and writer W per level, weights = log probabilities, weak random start, rule P <- P + eps (onehot - P)):
  level 1: C groups of q^2 states, every group wired to every block; level l >= 2: C / 2^(l-1) groups of K states, every group wired to every
  group of level l - 1; the top group draws its state from a uniform prior. Writing as in tied_binding.py (lift combination), reading bottom up
  (each level reads the states drawn at the level below). Verifier: one unit per check (wiring given) that has counted the triples teacher
  strings showed.
Own samples ('start'): 'top' = the full stack writes, every level's reader sleeps on it; '1' = level-1 states drawn independently (uniform),
only level 1 learns from it; '1+top' = half the own samples so, the other half written by the full stack, which teaches levels 2 and up
(their readers sleep on it); '12' = half start at level 1, half at level 2; 'ladder' = half the own samples start at level 1, the rest at each level above in equal parts, states at the start
level drawn uniformly, and each sample teaches only the level it started at.

    python tied_binding3.py --L 3 --q 4 --m 1,2 --out /var/tmp/jbauer/tied_binding3/A.json
"""
import argparse, itertools, json, os, time
from multiprocessing import Pool
import numpy as np
from tied_binding import FLOOR, sm, hebb, assign


def logsumexp(a, ax):
    mx = a.max(ax, keepdims=True)
    return (mx + np.log(np.exp(a - mx).sum(ax, keepdims=True))).squeeze(ax)


class World:
    def __init__(self, L, q, m, tree='copy'):
        """tree 'copy': a node's first child copies it, its second adds a shift (uniform on {0..m_l - 1}); 'broadcast': both children add
        independent shifts (the node's value is then not fixed by its children, and every correlation is diluted at every level)."""
        assert len(m) == L - 1
        self.L, self.q, self.m, self.tree = L, q, list(m), tree
        self.C = 2 ** (L - 1); self.B = 3 * self.C
        self.checks = np.arange(self.B).reshape(self.C, 3)
        self.tied = any(mm < q for mm in self.m)
        self.T = []                                                                             # p(child value u | node value v) per level, child
        for mm in self.m:
            sh = np.zeros((q, q)); sh[np.arange(q)[:, None], (np.arange(q)[:, None] + np.arange(mm)[None]) % q] = 1. / mm
            self.T.append((np.eye(q) if tree == 'copy' else sh, sh))
        allc = np.array(list(itertools.product(range(q), repeat=self.C)))
        with np.errstate(divide='ignore'): self.lp_class = np.log(self.class_prob(allc))       # log p(classes), indexed base q

    def class_prob(self, c, poss=False):
        """probability of the check classes c [n, C] (upward messages); poss: also, per level >= 2, whether each subtree is possible."""
        msg, out = np.eye(self.q)[c], []
        for T0, T1 in self.T:
            msg = (msg[:, 0::2] @ T0.T) * (msg[:, 1::2] @ T1.T)
            out.append(msg.sum(-1) > 0)
        p = msg[:, 0].mean(-1)
        return (p, out) if poss else p

    def teacher(self, rng, n, nodes=False):
        q = self.q
        v = rng.integers(q, size=(n, 1)); vals = [v]
        for l in reversed(range(self.L - 1)):
            v = np.repeat(v, 2, axis=1)
            v[:, 1::2] = (v[:, 1::2] + rng.integers(self.m[l], size=v[:, 1::2].shape)) % q
            if self.tree == 'broadcast': v[:, 0::2] = (v[:, 0::2] + rng.integers(self.m[l], size=v[:, 0::2].shape)) % q
            vals.append(v)
        a = rng.integers(q, size=(n, self.C))
        b = (a - v) % q
        x = np.stack([a, b, (-a - b) % q], 2).reshape(n, self.B)
        return (x, [None] + vals[::-1]) if nodes else x

    def classes(self, x):
        return (x[:, self.checks[:, 0]] - x[:, self.checks[:, 1]]) % self.q

    def log_p(self, x):
        """teacher log probability of the strings x (a check given its class: q equally likely triples)."""
        with np.errstate(invalid='ignore'):
            return np.where(self.checks_ok(x).all(1), self.lp_class[self.classes(x) @ self.q ** np.arange(self.C)[::-1]] - self.C * np.log(self.q), -np.inf)

    def valid(self, x):
        return np.isfinite(self.log_p(x))

    def p_valid_uniform(self):
        return np.isfinite(self.lp_class).mean() * self.q ** -self.C

    def tie_rates(self, x):
        """per level l >= 2: share of level-l subtrees whose classes the teacher could produce, among those whose two halves it could."""
        _, poss = self.class_prob(self.classes(x), poss=True)
        out, prev = [], np.ones((len(x), self.C), bool)
        for p in poss:
            ok = prev[:, 0::2] & prev[:, 1::2]
            out.append(float(p[ok].mean()) if ok.any() else float('nan')); prev = p
        return out

    def eval_set(self, seed, n):
        """strings to evaluate KL and binding on, and their teacher log probabilities: every valid string if the teacher is uniform on at most n
        of them, else n teacher draws (fixed per seed)."""
        if self.tree == 'copy' and np.isfinite(self.lp_class).sum() * self.q ** self.C <= n:
            q = self.q
            tri = np.array([(a, b, (-a - b) % q) for a in range(q) for b in range(q)])
            X = tri[np.array(list(itertools.product(range(q * q), repeat=self.C)))].reshape(-1, self.B)
            X = X[self.valid(X)]
        else:
            X = self.teacher(np.random.default_rng([seed, 3]), n)
        return X, self.log_p(X)

    def checks_ok(self, x):
        return x[:, self.checks].sum(2) % self.q == 0


class Net:
    def __init__(self, rng, w, K, a):
        self.w, L = w, w.L
        self.G = [w.B] + [w.C // 2 ** l for l in range(L)]                                      # G[0] blocks, G[1] = C, ..., G[L] = 1
        self.K = [w.q, w.q ** 2] + [K] * (L - 1)
        self.W, self.R = [None], [None]
        for l in range(1, L + 1):
            n0 = rng.normal(size=(self.G[l], self.K[l], self.G[l - 1], self.K[l - 1]))
            self.W.append(sm(a * n0)); self.R.append(sm(a * n0))
        self.J = [None] + [np.array(list(itertools.product(range(self.K[l]), repeat=self.G[l]))) for l in range(1, L + 1)]   # joint states per level
        self.seen = np.zeros((w.C, w.q, w.q, w.q), bool)
        self.seen2 = np.zeros((max(1, w.C // 2), w.q ** 6), bool)                               # level-2 judges: six-block patterns each pair has shown
        self.Linh = np.zeros((self.K[2], self.K[2])) if L >= 3 and self.G[2] == 2 else None   # inhibition between the two level-2 reader groups

    def lift(self, P):
        return np.log(P + FLOOR) - np.log(P.mean(1, keepdims=True) + FLOOR)

    def write(self, rng, n, start=None):
        """states at level `start` (default the top) drawn uniformly, then down; returns k[0] = string, k[l] = level-l states (None above start)."""
        L = self.w.L; start = L if start is None else start
        k = [None] * (L + 1)
        k[start] = rng.integers(self.K[start], size=(n, self.G[start]))
        for l in range(start, 0, -1):
            lw = self.lift(self.W[l])
            logit = sum(lw[g, k[l][:, g]] for g in range(self.G[l]))                            # [n, G[l-1], K[l-1]]
            k[l - 1] = (logit + rng.gumbel(size=logit.shape)).argmax(-1)
        return k

    def read_up(self, l, kb, rng):
        u = sum(np.log(self.R[l] + FLOOR)[:, :, g, kb[:, g]] for g in range(self.G[l - 1]))     # [G[l], K[l], n]
        u = np.moveaxis(u, 2, 0)
        return (u + rng.gumbel(size=u.shape)).argmax(-1)

    def read(self, x, rng):
        k = [x]
        for l in range(1, self.w.L + 1): k.append(self.read_up(l, k[-1], rng))
        return k

    def tables(self, dt=np.float64):
        """log prior of every level's joint states, log p(joint states of level l-1 | of level l), log p(symbol | J1) per block as [q, J1, B]."""
        L = self.w.L
        lsm = lambda u: u - logsumexp(u, -1)[..., None]
        lp, lcond = {L: np.full(len(self.J[L]), -np.log(len(self.J[L])), dt)}, {}
        for l in range(L, 1, -1):
            lw = self.lift(self.W[l]).astype(dt)
            lc = lsm(sum(lw[g, self.J[l][:, g]] for g in range(self.G[l])))                    # [Jl, G[l-1], K[l-1]]
            lcond[l] = sum(lc[:, g, self.J[l - 1][:, g]] for g in range(self.G[l - 1]))        # [Jl, Jl-1]
            lp[l - 1] = logsumexp(lp[l][:, None] + lcond[l], 0)
        lw = np.ascontiguousarray(self.lift(self.W[1]).astype(dt).transpose(3, 0, 1, 2))    # [q, G1, K1, B]
        u = sum(lw[:, g, self.J[1][:, g]] for g in range(self.G[1]))                          # [q, J1, B]
        mx = u.max(0)
        return lp, lcond, u - (mx + np.log(np.exp(u - mx).sum(0)))

    def lpx(self, lp0, x):
        """log p(x | J1) as [n, J1]."""
        return sum((x == s).astype(lp0.dtype) @ lp0[s].T for s in range(self.w.q))

    def log_marginal(self, X, chunk=256):
        lp, _, lp0 = self.tables()
        return np.concatenate([logsumexp(lp[1][None] + self.lpx(lp0, X[i:i + chunk]), 1) for i in range(0, len(X), chunk)])

    def exact_post(self, x, rng):
        """a draw of the joint states of every level from the writer's own posterior given x (the ideal reader), float32, inverse CDF."""
        lp, lcond, lp0 = self.tables(np.float32)
        def draw(lj):                                                                           # lj [n, J]
            c = np.cumsum(np.exp(lj - lj.max(1, keepdims=True)), 1)
            return np.minimum((c < rng.random((len(lj), 1), dtype=np.float32) * c[:, -1:]).sum(1), lj.shape[1] - 1)
        idx = draw(lp[1][None] + self.lpx(lp0, x))
        k = [x, self.J[1][idx]]
        for l in range(2, self.w.L + 1):
            idx = draw(lp[l][None] + lcond[l][:, idx].T)
            k.append(self.J[l][idx])
        return k


def verdict(net, w, x):
    return net.seen[np.arange(w.C)[None, :], x[:, w.checks[:, 0]], x[:, w.checks[:, 1]], x[:, w.checks[:, 2]]].all(1)


def pair_patterns(w, x):
    return x.reshape(len(x), -1, 6) @ w.q ** np.arange(6)                                        # [n, pairs]


def verdict2(net, w, x):
    """level-2 judges (wiring given: the six blocks of each pair of checks): every pair has shown its pattern in teacher strings."""
    return net.seen2[np.arange(net.seen2.shape[0])[None, :], pair_patterns(w, x)].all(1)


def read_inhibited(net, x, rng):
    """reading with lateral inhibition between the two level-2 groups (joint draw of their states, penalty Linh on co-active pairs)."""
    k = [x, net.read_up(1, x, rng)]
    u = np.moveaxis(sum(np.log(net.R[2] + FLOOR)[:, :, g, k[1][:, g]] for g in range(net.G[1])), 2, 0)    # [n, 2, K2]
    K = net.K[2]
    v = (u[:, 0, :, None] + u[:, 1, None, :] - net.Linh[None]).reshape(len(x), -1)
    flat = (v + rng.gumbel(size=v.shape)).argmax(1)
    k.append(np.stack([flat // K, flat % K], 1))
    for l in range(3, net.w.L + 1): k.append(net.read_up(l, k[-1], rng))
    return k, sm(u)


def nmi(a, b, Ka, Kb):
    j = np.zeros((Ka, Kb)); np.add.at(j, (a, b), 1); j /= j.sum()
    pa, pb = j.sum(1, keepdims=True), j.sum(0, keepdims=True)
    return float(np.sum(j * np.log(np.maximum(j, 1e-300) / np.maximum(pa @ pb, 1e-300))) / np.log(Kb))


def binding(net, X):
    """normalized MI between each reader level-1 group's posterior and each check's triple [G1, C], teacher strings X (uniform)."""
    w = net.w
    y = sm(sum(np.log(net.R[1] + FLOOR)[:, :, b, X[:, b]] for b in range(w.B)).transpose(2, 0, 1))  # [N, G1, K1]
    tri = np.eye(w.q ** 2)[X[:, w.checks[:, 0]] * w.q + X[:, w.checks[:, 1]]]                 # [N, C, q^2]
    out = np.zeros((net.G[1], w.C))
    for g in range(net.G[1]):
        for c in range(w.C):
            j = y[:, g].T @ tri[:, c] / len(X)
            pk, pt = j.sum(1, keepdims=True), j.sum(0, keepdims=True)
            out[g, c] = np.sum(j * np.log(np.maximum(j, 1e-300) / np.maximum(pk @ pt, 1e-300))) / np.log(w.q ** 2)
    return out


def deep_reading(net, rng, n=4000):
    """per level l >= 2: best one-to-one assignment of reader groups to the tree's level-l nodes, normalized MI of the reading of teacher
    strings and the node's value."""
    w = net.w
    x, v = w.teacher(rng, n, nodes=True)
    k = net.read(x, rng)
    out = []
    for l in range(2, w.L + 1):
        M = np.array([[nmi(k[l][:, g], v[l][:, j], net.K[l], w.q) for j in range(v[l].shape[1])] for g in range(net.G[l])])
        out.append(assign(M)[0])
    return out


def evaluate(net, w, Xe, lpe, rng):
    kl = float(np.mean(lpe - net.log_marginal(Xe)))
    sc, worst = assign(binding(net, Xe))
    k = net.write(rng, 4000); x = k[0]
    out = dict(kl=kl, valid=float(w.valid(x).mean()), checks=float(w.checks_ok(x).mean()), bind=sc, bind_worst=worst)
    for l, (t, d) in enumerate(zip(w.tie_rates(x), deep_reading(net, rng)), start=2):
        out[f'tie{l}'], out[f'deep{l}'] = t, d
    H = np.eye(w.q)[x]
    out['pairs'] = float(max(abs(H[:, i].T @ H[:, j] / len(x) - 1 / w.q ** 2).max() for i, j in itertools.combinations(range(w.B), 2)))
    return out


ARMS = {
    'watching (teacher only)':                          dict(own=0.),
    'watching, exact posterior':                        dict(own=0., exact=True),
    'classic wake-sleep':                               dict(own=.5, sleep=True, ws=True),
    'sleep only':                                       dict(own=.5, sleep=True),
    'practice (sleep + verdict)':                       dict(own=.5, sleep=True, verdict=True),
    'practice, strict credit':                          dict(own=.5, sleep=True, verdict=True, strict=True),
    'twin samples (credit by reading)':                 dict(own=.5, sleep=True, verdict=True, twin=True),
    'local practice (level 1 drawn independently)':     dict(own=.5, sleep=True, verdict=True, start='1'),
    'local sleep only (level 1 drawn independently)':   dict(own=.5, sleep=True, start='1'),
    'local practice + full-stack sleep above':           dict(own=.5, sleep=True, verdict=True, start='1+top'),
    'ladder practice (each level drawn independently)': dict(own=.5, sleep=True, verdict=True, start='ladder'),
    'ladder sleep only (each level drawn independently)': dict(own=.5, sleep=True, start='ladder'),
    'ladder practice, strict credit':                   dict(own=.5, sleep=True, verdict=True, start='ladder', strict=True),
    'ladder practice on twin samples':                  dict(own=.5, sleep=True, verdict=True, start='ladder', twin=True),
    'ladder practice on equal-validity foreign':        dict(own=.5, sleep=True, verdict=True, start='ladder', foreign=True),
    'ladder practice, verdict only':                    dict(own=.5, sleep=False, verdict=True, start='ladder'),
    'local practice on twin samples':                   dict(own=.5, sleep=True, verdict=True, start='1', twin=True),
    'practice, judges at levels 1-2':                   dict(own=.5, sleep=True, verdict=True, judge2=True),
    'ladder practice, judges at levels 1-2':            dict(own=.5, sleep=True, verdict=True, judge2=True, start='ladder'),
    'local 1-2 practice, judges at levels 1-2':         dict(own=.5, sleep=True, verdict=True, judge2=True, start='12'),
    'ladder, judges 1-2, verdict only':                 dict(own=.5, sleep=False, verdict=True, judge2=True, start='ladder'),
    'ladder, judges 1-2, strict credit':                dict(own=.5, sleep=True, verdict=True, judge2=True, start='ladder', strict=True),
    'ladder, judges 1-2, on twin samples':              dict(own=.5, sleep=True, verdict=True, judge2=True, start='ladder', twin=True),
    'ladder, judges 1-2, on equal-validity foreign':    dict(own=.5, sleep=True, verdict=True, judge2=True, start='ladder', foreign=True),
    'local practice, inhibition at level 2':            dict(own=.5, sleep=True, verdict=True, start='1', inhibit2=True),
    'watching + inhibition at level 2':                 dict(own=0., inhibit2=True),
}


def starts(cfg, L, batch):
    s = cfg.get('start', 'top')
    if s == 'top': return [(L, batch)]
    if s == '1': return [(1, batch)]
    if s == '1+top': return [(1, batch // 2), (L, batch // 2)]
    if s == '12': return [(1, batch // 2), (2, batch // 2)]
    return [(1, batch // 2)] + [(l, batch // 2 // (L - 1)) for l in range(2, L + 1)]


def run(job):
    cfg = dict(ARMS[job['arm'].split(' @ ')[0]])
    if ' @ ' in job['arm']: cfg['own'] = float(job['arm'].split(' @ ')[1])                     # 'local practice (...) @ 0.75'
    L, q, eps = job['L'], job['q'], job['eps']
    rng = np.random.default_rng([job['seed'], 7])
    w = World(L, q, job['m'], job.get('tree', 'copy'))
    Xe, lpe = w.eval_set(job['seed'], job['n_eval'])
    net = Net(np.random.default_rng([job['seed'], 1]), w, job['K'], job['a'])
    twin = Net(np.random.default_rng([job['seed'], 2]), w, job['K'], job['a']) if cfg.get('twin') else None
    batch, curve, n_own = 64, [], 0
    job['stage'] = int(job.get('stage', 0) // batch * batch)
    marks = set(np.unique(np.round(np.geomspace(batch, job['samples'], 30) / batch).astype(int)).tolist()) | {0}
    t0 = time.time()
    for i in range(int(job['samples'] / batch) + 1):
        if i in marks: curve.append(dict(samples=i * batch, **evaluate(net, w, Xe, lpe, rng)))
        own_now = cfg['own'] > 0 and n_own < cfg['own'] * (i + 1)
        if i * batch == job.get('stage', 0): E = [None] + [eps * s for s in job['slow']]            # levels >= 2 frozen until the stage
        elif i == 0: E = [None, eps] + [0.] * (L - 1)
        for mdl in [net] + ([twin] if twin is not None else []):
            if own_now:
                src = twin if (twin is not None and mdl is net) else mdl                       # the twin practises on its own samples
                for start, nb in starts(cfg, L, batch):
                    k = src.write(rng, nb, start); x = k[0]
                    if cfg.get('foreign'):                                                      # teacher strings, each replaced by a uniform string with
                        v_own = w.valid(x).mean(); xf = w.teacher(rng, nb)                      # the probability that keeps validity equal to own samples'
                        pu = w.p_valid_uniform(); junk = rng.random(nb) > max(v_own - pu, 0) / (1 - pu)
                        xf[junk] = rng.integers(q, size=(junk.sum(), w.B)); x = xf
                    V = verdict(mdl, w, x)
                    if cfg.get('strict') or cfg.get('foreign') or (twin is not None and mdl is net):
                        k = mdl.read(x, rng)                                                    # credit by reading
                    mode = cfg.get('start', 'top')
                    levels = range(1, L + 1) if mode == 'top' else range(2, L + 1) if (mode == '1+top' and start == L) else [start]
                    if cfg.get('sleep'):
                        for l in levels: mdl.R[l] = hebb(mdl.R[l], k[l], k[l - 1], E[l])
                    if cfg.get('verdict') and 1 in levels and V.any():
                        mdl.W[1] = hebb(mdl.W[1], k[1][V], x[V], E[1])
                    if cfg.get('judge2') and 2 in levels:                                       # the level-2 writer learns from own samples both judges pass
                        V2 = V & verdict2(mdl, w, x)
                        if V2.any(): mdl.W[2] = hebb(mdl.W[2], k[2][V2], k[1][V2], E[2])
            else:
                x = w.teacher(rng, batch)
                mdl.seen[np.arange(w.C)[None, :].repeat(batch, 0), x[:, w.checks[:, 0]], x[:, w.checks[:, 1]], x[:, w.checks[:, 2]]] = True
                mdl.seen2[np.arange(mdl.seen2.shape[0])[None, :].repeat(batch, 0), pair_patterns(w, x)] = True
                if cfg.get('inhibit2'):
                    k, y = read_inhibited(mdl, x, rng)
                    cov = y[:, 0].T @ y[:, 1] / batch - np.outer(y[:, 0].mean(0), y[:, 1].mean(0))
                    mdl.Linh = np.maximum(0, mdl.Linh + eps * cfg.get('c', 30) * mdl.K[2] ** 2 * cov)
                else:
                    k = mdl.exact_post(x, rng) if cfg.get('exact') else mdl.read(x, rng)
                for l in range(1, L + 1):
                    if not cfg.get('ws'): mdl.R[l] = hebb(mdl.R[l], k[l], k[l - 1], E[l])
                    mdl.W[l] = hebb(mdl.W[l], k[l], k[l - 1], E[l])
        if own_now: n_own += 1
    out = dict(job, curve=curve, secs=time.time() - t0)
    if job.get('keep_net'): out['net'] = net
    return out


def summary(res, worlds, arms):
    for wl in worlds:
        print(f'\nworld {wl}: end of run (median over seeds) and number of seeds with KL < 0.1')
        for arm in arms:
            e = [r['curve'][-1] for r in res if r['arm'] == arm and r['world'] == wl]
            if not e: continue
            med = lambda k: np.median([x[k] for x in e]) if k in e[0] else float('nan')
            deep = '  '.join(f"tie{l} {med(f'tie{l}'):.2f} deep{l} {med(f'deep{l}'):.2f}" for l in range(2, 9) if f'tie{l}' in e[0])
            print(f"  {arm:50s} KL {med('kl'):6.3f}  solved {sum(x['kl'] < .1 for x in e):2d}/{len(e)}  valid {med('valid'):.3f}  checks {med('checks'):.3f}  "
                  f"bind {med('bind'):.2f} (worst {med('bind_worst'):.2f})  {deep}  pairs {med('pairs'):.3f}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--samples', type=float, default=3e6); ap.add_argument('--seeds', type=int, default=12)
    ap.add_argument('--arms', default='|'.join(ARMS)); ap.add_argument('--L', type=int, default=3); ap.add_argument('--q', type=int, default=4)
    ap.add_argument('--worlds', default='1,2', help="';'-separated productions per world, bottom up (e.g. '1,2;2,2;4,4')")
    ap.add_argument('--slow', default='', help='rate factor per level, comma separated (default all 1)'); ap.add_argument('--K', type=int, default=0)
    ap.add_argument('--a', type=float, default=.1); ap.add_argument('--eps', type=float, default=.003); ap.add_argument('--n_eval', type=int, default=4096)
    ap.add_argument('--procs', type=int, default=30); ap.add_argument('--tree', default='copy'); ap.add_argument('--stage', type=float, default=0)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    slow = [float(s) for s in args.slow.split(',')] if args.slow else [1.] * args.L
    worlds, arms = args.worlds.split(';'), args.arms.split('|')
    jobs = [dict(arm=arm, world=wl, m=[int(v) for v in wl.split(',')], seed=s, L=args.L, q=args.q, K=args.K or args.q, a=args.a, eps=args.eps,
                 samples=args.samples, slow=slow, n_eval=args.n_eval, tree=args.tree, stage=args.stage) for wl in worlds for arm in arms for s in range(args.seeds)]
    jobs.sort(key=lambda j: -('exact' in j['arm']))                                             # the slow arm first
    t0 = time.time()
    with Pool(min(args.procs, len(jobs))) as pool:
        res = pool.map(run, jobs, chunksize=1)
    json.dump(res, open(args.out, 'w'))
    print(f'{time.time() - t0:.0f} s')
    summary(res, worlds, arms)
