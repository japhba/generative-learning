"""A rule of order three seen through uncertain codes: exact expected updates, no sampled strings.

One group with K states writes three children with values in Z_q. The world keeps the q^2 triples with y1 + y2 + y3 = 0 (mod q), each child
softened by an amplitude a; singles and pairs of children are uniform. The class of a group is y1 - y2 (q = 3: three values, read off any
pair; it is the child of the next level). Each child is seen only through a symmetric channel L[o, y] = p(o | y): the string below it.
The reader's code for a child is the posterior mu_o(y), read in one pass, with certainty c = 1 - kappa = E|mu_hat|^2.

Arms (expected update of the writer's logits rho (K,), V (K, 3, q)):
  means         Watching, the group reads the mean code of its children (bound with the best reader of that family)
  sampled       Watching, the group reads a sampled code; reader as trained by Sleep on the writing state (classic wake-sleep)
  sleepstring   Watching, sampled code; reader as trained by Sleep on own strings read back
  exact         Watching with the writer's exact posterior
  pracN         Practice, own strings read back as negatives of the means bound (no writing state, no verdict)
  pracR         Practice, own strings credited at their writing state with the verdict r - 1, r = teacher / own frequency of the read-back sampled code

Time: gradient flow in the amplitude s of V[k, i, y] = s (q 1{y = Y_ki} - 1) / (q - 1); for q = 2 this is p(h | k) = exp(V h) / 2 cosh V.
Run: python order3_uncertain_codes.py theory | scan | depth | flows | flows2 | all"""
import json, sys, numpy as np
from itertools import product
from multiprocessing import Pool
from pathlib import Path
from tqdm.auto import tqdm

OUT = Path('/nfs/gatsbystor/jbauer/generative-learning/results/order3_uncertain_codes')
ARMS = ['means', 'sampled', 'sleepstring', 'exact', 'pracN', 'pracR']

# ---------------------------------------------------------------- world and channels
def triples(q): return np.array([(a, (a - s) % q, (s - 2 * a) % q) for s in range(q) for a in range(q)])          # valid triples; class s = y1 - y2
def soften(q, a): return a * np.eye(q) + (1 - a) / q
def world(q, a): Y, A = triples(q), soften(q, a); return np.einsum('ka,kb,kc->abc', A[Y[:, 0]], A[Y[:, 1]], A[Y[:, 2]]) / len(Y)
def merge(L):                                                                                                    # atoms with the same posterior are one atom
    _, inv = np.unique(np.round(L / L.sum(1, keepdims=True), 10), axis=0, return_inverse=True); out = np.zeros((inv.max() + 1, L.shape[1])); np.add.at(out, inv.ravel(), L); return out
def token_channel(q, phi, T=1):                                                                                  # T noisy tokens per unit, each right with probability phi + (1 - phi) / q
    L1 = soften(q, phi); L = L1
    for _ in range(T - 1): L = merge((L[:, None, :] * L1[None, :, :]).reshape(-1, q))
    return L
def up(L, q, a=1.0):                                                                                             # channel of a group's class, given the channel of its children
    Y, E, out = triples(q), L @ soften(q, a).T, np.zeros((len(L),) * 3 + (q,))
    for y in Y: out[..., (y[0] - y[1]) % q] += np.einsum('i,j,l->ijl', E[:, y[0]], E[:, y[1]], E[:, y[2]]) / q
    return merge(out.reshape(-1, q))
def chan(L):
    q = L.shape[1]; mu = L / L.sum(1, keepdims=True); M = L.T @ mu; c = (np.trace(M) - 1) / (q - 1)
    assert np.allclose(M, c * np.eye(q) + (1 - c) / q, atol=1e-9); return mu, M, c                               # attenuation lemma: E[mu(y') | y] = c 1{y' = y} + (1 - c) / q

# ---------------------------------------------------------------- learner
def lsoft(V): V = V - V.max(-1, keepdims=True); return V - np.log(np.exp(V).sum(-1, keepdims=True))
def soft(V): return np.exp(lsoft(V))
def _marg(W): return W.sum((1, 2, 3)), [W.sum((2, 3)), W.sum((1, 3)), W.sum((1, 2))]
def wake(P, C, rho, V, A):
    """Teacher atoms P (n, n, n); responsibilities softmax_k(log pi_k + sum_i A[k, i, o_i]); the writer moves to the code C[o_i]."""
    pi, G = soft(rho), soft(V); lq = np.log(pi)[:, None, None, None] + A[:, 0, :, None, None] + A[:, 1, None, :, None] + A[:, 2, None, None, :]
    lq = lq - lq.max(0); Q = np.exp(lq); w, m = _marg(P * Q / Q.sum(0))
    return w - pi, V.shape[-1] / (V.shape[-1] - 1) * (np.stack([m[i] @ C for i in range(3)], 1) - w[:, None, None] * G)
def ml(P, B, rho, V):
    """Gradient of sum_c P(c) log sum_k pi_k prod_i (G[k, i, :] @ B[:, c_i]): maximum likelihood on the law P through the channel B (q, n)."""
    pi, G = soft(rho), soft(V); E = G @ B; J = pi[:, None, None, None] * E[:, 0, :, None, None] * E[:, 1, None, :, None] * E[:, 2, None, None, :]; w, m = _marg(P * J / J.sum(0))
    return w - pi, V.shape[-1] / (V.shape[-1] - 1) * (np.stack([G[:, i] * ((m[i] / E[:, i]) @ B.T) for i in range(3)], 1) - w[:, None, None] * G)

class Setting:
    def __init__(s, q, a, L):
        s.q, s.a, s.L, s.Y = q, a, L, triples(q); s.mu, s.M, s.c = chan(L); s.kappa = 1 - s.c; s.I = np.eye(q); s.K = q * q
        s.pstar = world(q, a); s.pT = np.einsum('abc,ia,jb,lc->ijl', s.pstar, L, L, L); s.pThat = np.einsum('abc,ad,be,cf->def', s.pstar, s.M, s.M, s.M)
        s.valid = np.zeros((q,) * 3, bool); s.valid[tuple(s.Y.T)] = True; s.p0 = np.einsum('i,j,l->ijl', *(L.sum(1) / q,) * 3)
        s.ref = s.score(np.zeros(1), np.zeros((1, 3, q)))['kl']
    def means(s, rho, V, P=None): return wake(s.pT if P is None else P, s.mu, rho, V, lsoft(V) @ s.mu.T)
    def sampled(s, rho, V): return ml(s.pThat, s.I, rho, V)
    def sleepstring(s, rho, V): return wake(s.pThat, s.I, rho, V, np.log(soft(V) @ s.M))
    def exact(s, rho, V): return ml(s.pT, s.L.T, rho, V)
    def pracR(s, rho, V): return ml(s.pThat, s.M, rho, V)
    def own_atoms(s, rho, V): pi, E = soft(rho), soft(V) @ s.L.T; return np.einsum('k,ki,kj,kl->ijl', pi, E[:, 0], E[:, 1], E[:, 2])
    def pracN(s, rho, V, neg=None): a, b = s.means(rho, V), s.means(rho, V, s.own_atoms(rho, V) if neg is None else neg); return a[0] - b[0], a[1] - b[1]
    def pracN0(s, rho, V): return s.pracN(rho, V, s.p0)                                                           # negatives without any rule: independent uniform children
    def mixWR(s, rho, V): a, b = s.sleepstring(rho, V), s.pracR(rho, V); return (a[0] + b[0]) / 2, (a[1] + b[1]) / 2   # teacher strings read (half) + own strings with verdict (half)
    def law(s, rho, V): pi, G = soft(rho), soft(V); return np.einsum('k,ka,kb,kc->abc', pi, G[:, 0], G[:, 1], G[:, 2])
    def score(s, rho, V):
        py = s.law(rho, V); po = np.einsum('abc,ia,jb,lc->ijl', py, s.L, s.L, s.L)
        return dict(kl=float((s.pT * np.log(s.pT / po)).sum()), amp=float((py[s.valid].sum() * s.q - 1) / (s.q - 1) / s.a**3))
    # symmetric start: state k writes the valid triple Y_k with amplitude s
    def sym(s, amp): return np.zeros(s.K), amp * (s.q * np.eye(s.q)[s.Y] - 1) / (s.q - 1)
    def t_of(s, amp): g = np.exp(amp * s.q / (s.q - 1)); return (s.q * g / (g + s.q - 1) - 1) / (s.q - 1)         # written correlation of a child with its state
    def f(s, arm, amp):
        drho, dV = getattr(s, arm)(*s.sym(amp)); assert np.abs(drho).max() < 1e-9; oh = np.eye(s.q)[s.Y].astype(bool)
        return (s.q - 1) / s.q * (dV[oh].mean() - dV[~oh].mean())

def bisect(fun, lo, hi, n=60):
    flo = fun(lo)
    for _ in range(n):
        mid = (lo + hi) / 2
        if (fun(mid) > 0) == (flo > 0): lo = mid
        else: hi = mid
    return (lo + hi) / 2
def phi_of_kappa(q, kappa, T): return bisect(lambda phi: chan(token_channel(q, phi, T))[2] - (1 - kappa), 1e-6, 1 - 1e-9)

def profile(S, arm, grid=np.geomspace(1e-3, 12, 500)):
    """Flow along the symmetric line: rates at zero, roots (basin edge s*, end state), time from s = 0.1 to 90 % of the rule."""
    h = 1e-3; fp, fm = S.f(arm, h), S.f(arm, -h); lam, beta = (fp - fm) / (2 * h), (fp + fm) / (2 * h * h)
    fv = np.array([S.f(arm, x) for x in grid]); ok = np.abs(fv) > 1e-10; g, fv = grid[ok], fv[ok]; idx = np.nonzero(np.sign(fv[1:]) != np.sign(fv[:-1]))[0]   # near saturation the flow is zero to rounding: left out
    roots = [bisect(lambda x: S.f(arm, x), g[i], g[i + 1], 50) for i in idx]; res = dict(lam=lam, beta=beta, roots=roots, fmax=float(fv.max()))
    up_roots = [r for i, r in zip(idx, roots) if fv[i] < 0]; down_roots = [r for i, r in zip(idx, roots) if fv[i] > 0]   # unstable / stable
    res['s_star'] = up_roots[0] if up_roots else (0.0 if fv[0] > 0 else None); res['s_end'] = down_roots[-1] if down_roots else (float('inf') if fv[-1] > 0 else 0.0)
    res['amp_end'] = (0.0 if res['s_end'] == 0 else 1.0 if not np.isfinite(res['s_end']) else S.t_of(res['s_end'])**3) / S.a**3
    s90 = bisect(lambda x: S.t_of(x)**3 - 0.9 * S.a**3, 1e-3, 40); xs = np.geomspace(0.1, s90, 4000); fx = np.array([S.f(arm, x) for x in xs])
    res['t90'] = float(np.trapezoid(1 / fx, xs)) if (fx > 0).all() else None
    return res

# ---------------------------------------------------------------- checks of the algebra
def identities(q=2, kappa=0.3, a=0.9, seed=0):
    """Practice R as a sum over own strings with their writing state equals the gradient of -KL(teacher code law || own code law);
    with the exact ratio of string probabilities as verdict it equals the exact-posterior update; the reader's 2 x 2 linear matrix."""
    rng = np.random.default_rng(seed); S = Setting(q, a, token_channel(q, np.sqrt(1 - kappa))); rho, V = rng.normal(size=S.K), rng.normal(size=(S.K, 3, q)); pi, G = soft(rho), soft(V); out = {}
    for name, ch, PT, arm in [('pracR = verdict on read-back code x score at the writing state', S.M, S.pThat, S.pracR), ('exact-ratio verdict x score = exact posterior', S.L.T, S.pT, S.exact)]:
        n = ch.shape[1]; PW = np.einsum('k,ka,kb,kc,ai,bj,cl->ijl', pi, G[:, 0], G[:, 1], G[:, 2], ch, ch, ch); r = PT / PW; drho, dV = np.zeros(S.K), np.zeros((S.K, 3, q))
        for k, y, c in product(range(S.K), product(range(q), repeat=3), product(range(n), repeat=3)):
            w = pi[k] * np.prod([G[k, i, y[i]] * ch[y[i], c[i]] for i in range(3)]) * (r[c] - 1); drho += w * ((np.arange(S.K) == k) - pi)
            for i in range(3): dV[k, i] += w * (S.I[y[i]] - G[k, i])
        g = arm(rho, V); out[name] = float(max(np.abs(drho - g[0]).max(), np.abs(dV * q / (q - 1) - g[1]).max()))
    out['sampled = wake on the sampled code with the clean-Sleep reader'] = float(np.abs(S.sampled(rho, V)[1] - wake(S.pThat, S.I, rho, V, lsoft(V))[1]).max())
    if q == 2:                                                                                                   # reader learned at the writer's rate: Hessian of the means bound in (s, r)
        P, m, wts = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]), S.mu[:, 0] - S.mu[:, 1], S.pT
        def B(sv, rv):
            mm = np.stack(np.meshgrid(m, m, m, indexing='ij'), -1); u = mm @ P.T; qk = np.exp(rv * u - np.log(np.exp(rv * u).sum(-1, keepdims=True))); F = np.log(1 / 4) + sv * u - 3 * np.log(2 * np.cosh(sv))
            return (wts * (qk * (F - np.log(qk))).sum(-1)).sum()
        h = 1e-3; H = np.array([[(B(h, 0) - 2 * B(0, 0) + B(-h, 0)) / h**2, (B(h, h) - B(h, -h) - B(-h, h) + B(-h, -h)) / (4 * h * h)], [0, (B(0, h) - 2 * B(0, 0) + B(0, -h)) / h**2]]); H[1, 0] = H[0, 1]
        out['reader matrix: measured'] = (H / 12).round(5).tolist(); out['reader matrix: theory'] = (np.array([[-1, 1 - kappa], [1 - kappa, -(1 - kappa)]]) / 4).round(5).tolist()
    return out

# ---------------------------------------------------------------- one level, binary: rates, roots, critical kappa
def _has(args): T, a, arm, kappa = args; S = Setting(2, a, token_channel(2, phi_of_kappa(2, kappa, T), T)); return max(S.f(arm, x) for x in np.geomspace(0.02, 12, 160))
def theory():
    res = dict(identities=identities(), rows=[], kc=[])
    for T, a in tqdm([(1, 1.0), (1, 0.8), (4, 1.0)], desc='T, a'):
        for kappa in tqdm([0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8], desc='kappa', leave=False):
            S = Setting(2, a, token_channel(2, phi_of_kappa(2, kappa, T), T)); c, K = S.c, S.K
            th = dict(means=(-kappa / K, c**3 * a**3 / K), sampled=(0, c**3 * a**3 / K), sleepstring=(-kappa / K, c**5 * a**3 / K), exact=(0, c**3 * a**3 / K), pracN=(0, c**3 * a**3 / K), pracR=(0, c**6 * a**3 / K))
            for arm in ARMS: res['rows'].append(dict(T=T, a=a, kappa=kappa, arm=arm, ref=S.ref, lam_theory=th[arm][0], beta_theory=th[arm][1], **profile(S, arm)))
        for arm in ['means', 'sleepstring']: res['kc'].append(dict(T=T, a=a, arm=arm, kappa_c=bisect(lambda kappa: _has((T, a, arm, kappa)), 0.005, 0.95, 26)))   # largest kappa with a learned state on the line
    return res

# ---------------------------------------------------------------- full flows (all states and children free)
def _flow(job):
    q, a, kappa, arm, start, seed, steps, lr = job; S = Setting(q, a, token_channel(q, np.sqrt(1 - kappa))); rng = np.random.default_rng(seed)
    if start == 'small': rho, V = np.zeros(S.K), 0.1 * rng.normal(size=(S.K, 3, q))                               # weak random start, K = q^2 states
    if start == 'mixture':                                                                                       # one sharp state for every one of the q^3 triples: valid and not
        allY = np.array(list(product(range(q), repeat=3))); rho, V = 0.01 * rng.normal(size=len(allY)), 1.5 * (q * np.eye(q)[allY] - 1) / (q - 1) + 0.01 * rng.normal(size=(len(allY), 3, q))
    if start == 'world': rho, V = S.sym(bisect(lambda x: S.t_of(x) - min(a, 0.98), 1e-3, 40)); V = V + 0.01 * rng.normal(size=V.shape)   # the world's own writer (amplitude capped at 0.98)
    rec = set(np.unique(np.round(np.geomspace(1, steps, 120)).astype(int)).tolist()); out = [dict(step=0, **S.score(rho, V))]
    if arm == 'twinread': rhoB, VB = np.zeros(S.K), 0.1 * np.random.default_rng(seed + 1000).normal(size=(S.K, 3, q))   # a twin with another start, practicing on its own strings
    for t in range(1, steps + 1):
        if arm == 'twinread':                                                                                    # the verdict rule on the twin's strings, credited at the state the reader reads: teacher wake minus twin wake
            Ar = np.log(soft(V) @ S.M); pB = np.einsum('abc,ad,be,cf->def', S.law(rhoB, VB), S.M, S.M, S.M); d1, d2, dB = wake(S.pThat, S.I, rho, V, Ar), wake(pB, S.I, rho, V, Ar), S.pracR(rhoB, VB)
            d = (d1[0] - d2[0], d1[1] - d2[1]); rhoB, VB = rhoB + lr * dB[0], VB + lr * dB[1]
        else: d = getattr(S, arm)(rho, V)
        rho, V = rho + lr * d[0], V + lr * d[1]
        if t in rec: out.append(dict(step=t, **S.score(rho, V)))
    return dict(q=q, a=a, kappa=kappa, arm=arm, start=start, seed=seed, lr=lr, ref=S.ref, curve=out)

def flows(steps=300000, lr=0.5, seeds=8):
    jobs = [(2, 1.0, kappa, arm, start, seed, steps, lr) for kappa in [0.1, 0.3, 0.5] for start in ['small', 'mixture', 'world'] for arm in ARMS + ['pracN0', 'mixWR'] for seed in range(seeds if start != 'world' else 2)]
    with Pool(28) as pool: return list(tqdm(pool.imap_unordered(_flow, jobs), total=len(jobs), desc='flows'))

def flows2(steps=300000, lr=0.5, seeds=8):                                                                      # a soft rule (the end state is not at saturation), and the twin's strings
    jobs = [(2, 0.8, kappa, arm, 'small', seed, steps, lr) for kappa in [0.1, 0.3] for arm in ARMS + ['pracN0', 'mixWR', 'twinread'] for seed in range(seeds)] + [(2, 1.0, kappa, 'twinread', 'small', seed, steps, lr) for kappa in [0.1, 0.3, 0.5] for seed in range(seeds)]
    with Pool(28) as pool: return list(tqdm(pool.imap_unordered(_flow, jobs), total=len(jobs), desc='flows2'))

def _scan(job):
    a, kappa = job; S = Setting(2, a, token_channel(2, np.sqrt(1 - kappa))); out = dict(a=a, kappa=kappa)
    for arm in ARMS: p = profile(S, arm); out[arm] = dict(t_star=None if p['s_star'] is None else float(np.tanh(p['s_star'])), t_end=float(np.tanh(min(p['s_end'], 30.0))), amp_end=p['amp_end'], t90=p['t90'])
    return out
def scan():                                                                                                      # the symmetric line on a fine grid of kappa
    jobs = [(a, float(kappa)) for a in [1.0, 0.8] for kappa in np.round(np.concatenate([np.linspace(0.005, 0.25, 99), np.linspace(0.26, 0.8, 28)]), 5)]
    with Pool(28) as pool: return list(tqdm(pool.imap(_scan, jobs), total=len(jobs), desc='scan'))

# ---------------------------------------------------------------- depth: the Z_3 hierarchy with noisy tokens
def depth(levels=4):
    res = []
    for phi in tqdm([0.97, 0.95, 0.92, 0.9, 0.87, 0.85, 0.82, 0.8, 0.75, 0.7, 0.6], desc='token fidelity'):
        L = token_channel(3, phi)
        for lev in tqdm(range(1, levels + 1), desc='level', leave=False):                                        # the group at level lev + 1 reads its children through the channel of level lev
            row = dict(phi=phi, child_level=lev, atoms=len(L), kappa=1 - chan(L)[2])
            if len(L) <= 80: S = Setting(3, 1.0, L); row['ref'] = S.ref; row['arms'] = {arm: profile(S, arm, np.geomspace(1e-3, 12, 160)) for arm in ARMS}
            res.append(row)
            if lev < levels: L = up(L, 3)
    return res
def kappa_map(levels=5):                                                                                         # certainty of the class along the hierarchy: exact recursion of the channel
    out = []
    for phi in tqdm(np.round(np.linspace(0.5, 0.99, 50), 4), desc='kappa map'):
        L = token_channel(3, phi); ks = []
        for lev in range(levels):
            ks.append(1 - chan(L)[2])
            if lev < levels - 1: L = up(L, 3)
        out.append(dict(phi=float(phi), kappa=ks, sampled=kappa_population(float(phi))))
    return out
def kappa_population(phi, levels=12, N=400000, seed=0):
    """The same recursion for more levels with a sampled population of codes (the exact channel has too many atoms from level 6 on). True class 0 by symmetry."""
    rng = np.random.default_rng(seed); q = 3; Y = triples(q); L = token_channel(q, phi); o = rng.choice(q, N, p=L[:, 0]); mu = (L / L.sum(1, keepdims=True))[o]; ks = []
    for lev in range(levels):
        ks.append(float(1 - ((mu * np.exp(2j * np.pi * np.arange(q) / q)).sum(1).real).mean()))                  # c = E[mu_hat], true value 0
        if lev == levels - 1: break
        y = Y[rng.integers(q, size=N)]                                                                           # the class-0 triples (a, a, -2a): the first q rows of Y
        ch = [np.take_along_axis(mu[rng.integers(N, size=N)], (np.arange(q)[None, :] - y[:, i:i + 1]) % q, 1) for i in range(3)]   # a code with true value 0, shifted to true value y_i
        new = np.zeros((N, q))
        for t in Y: new[:, (t[0] - t[1]) % q] += ch[0][:, t[0]] * ch[1][:, t[1]] * ch[2][:, t[2]]
        mu = new / new.sum(1, keepdims=True)
    return ks

if __name__ == '__main__':
    what = sys.argv[1]; OUT.mkdir(parents=True, exist_ok=True)
    if what in ('theory', 'all'): json.dump(theory(), open(OUT / 'theory.json', 'w'))
    if what in ('depth', 'all'): json.dump(dict(depth=depth(), kappa_map=kappa_map()), open(OUT / 'depth.json', 'w'))
    if what in ('flows', 'all'): json.dump(flows(), open(OUT / 'flows.json', 'w'))
    if what in ('flows2', 'all'): json.dump(flows2(), open(OUT / 'flows2.json', 'w'))
    if what in ('scan', 'all'): json.dump(scan(), open(OUT / 'scan.json', 'w'))
