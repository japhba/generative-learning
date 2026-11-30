"""Ratio-verdict practice (experiments/RATIO_VERDICT_PROTOCOL.md).

One deep level: root z on K values, s slots, slot symbol h_j on v = K m values (m synonyms per root value, noise eps).
Writer p_W(h | z) = prod_j softmax(W_j[z]); reader A = sampled-WTA prototypes learned from teacher strings only (its density
r_A is the writer's family); reader B = the writer's own sleep-trained reader (classic wake-sleep credit).
Practice: own string h~, verdict R = log r_A(h~) - log p_W(h~) - baseline, REINFORCE on the writer (fixed point p_W = r_A).
All v^s strings are enumerated for exact KLs. Arrays are vectorized over independent worlds (axis 0).
"""
import argparse, time
from pathlib import Path
import numpy as np
from tqdm.auto import tqdm

TWIN_RULE = "own_fwd"  # the twin practises with the learner's own-sample rule
ARMS = ["own", "own_fwd", "accept", "teacher", "twin", "exact", "wired", "sleep_only", "mix"]


def softmax(x, axis=-1):
    x = x - x.max(axis, keepdims=True); e = np.exp(x); return e / e.sum(axis, keepdims=True)


def logsumexp(x, axis=-1):
    mx = x.max(axis, keepdims=True); return (mx + np.log(np.exp(x - mx).sum(axis, keepdims=True))).squeeze(axis)


class Worlds:
    def __init__(self, rng, S, K, s, m, eps):
        self.S, self.K, self.s, self.m, self.v, self.eps = S, K, s, m, K * m, eps
        v = self.v
        self.codes = np.stack([np.stack([rng.permutation(v).reshape(K, m) for _ in range(s)]) for _ in range(S)])  # S,s,K,m
        P = np.full((S, K, s, v), eps / v)
        n, j, z = np.meshgrid(np.arange(S), np.arange(s), np.arange(K), indexing="ij")
        for a in range(m): P[n, z, j, self.codes[n, j, z, a]] += (1 - eps) / m
        self.P = P  # p_star(h_j | z), S,K,s,v
        self.all = np.stack(np.meshgrid(*[np.arange(v)] * s, indexing="ij"), -1).reshape(-1, s)  # v^s, s
        self.logp_star, self.logpz_star = self.joint_log(np.log(P), np.full((S, K), -np.log(K)))

    def joint_log(self, logPh, logpz):
        """log p(h) for every string and log p(z, h): returns (S, N) and (S, K, N)."""
        S, K, s, v = logPh.shape
        L = logpz.reshape(S, K, *([1] * s))
        for j in range(s):
            shape = [S, K] + [1] * s; shape[2 + j] = v
            L = L + logPh[:, :, j, :].reshape(shape)
        L = L.reshape(S, K, -1)
        return logsumexp(L, 1), L

    def sample(self, rng, B):
        z = rng.integers(self.K, size=(self.S, B))
        probs = self.P[np.arange(self.S)[:, None], z]  # S,B,s,v
        return z, draw(rng, probs)


def draw(rng, probs):
    """Sample categorical along last axis."""
    c = probs.cumsum(-1); u = rng.random(probs.shape[:-1] + (1,)) * c[..., -1:]
    return (c < u).sum(-1).clip(max=probs.shape[-1] - 1)


def gather(T, h):
    """T: S,U,s,v ; h: S,B,s -> S,B,U,s values T[n,u,j,h[n,b,j]]."""
    S, U, s, v = T.shape; B = h.shape[1]
    n = np.arange(S)[:, None, None, None]; u = np.arange(U)[None, None, :, None]; j = np.arange(s)[None, None, None, :]
    return T[n, u, j, h[:, :, None, :]]


class Learner:
    """Writer W (logits), reader A (prototypes), reader B (sleep)."""

    def __init__(self, rng, w: Worlds, sigma0, Kr, floor):
        S, K, s, v = w.S, w.K, w.s, w.v
        self.K, self.s, self.v, self.Kr, self.floor = K, s, v, Kr, floor
        self.W = sigma0 * rng.standard_normal((S, K, s, v))
        PA = 1 + 0.1 * rng.random((S, Kr, s, v)); self.PA = PA / PA.sum(-1, keepdims=True)
        self.Bl = np.zeros((S, s, v, K)); self.bB = np.zeros((S, K))
        self.base = np.zeros(S); self.tau = np.full(S, -np.inf); self.recent = []; self.ess = []

    # --- writer
    def pW(self): return softmax(self.W)

    def logpW_strings(self, h, logpWh=None):
        """log p_W(h) (S,B) and log p_W(z, h) (S,B,K)."""
        logpWh = np.log(self.pW()) if logpWh is None else logpWh
        lz = gather(logpWh, h).sum(-1) - np.log(self.K)
        return logsumexp(lz, -1), lz

    def write(self, rng, B, T=1.0):
        S = self.W.shape[0]
        z = rng.integers(self.K, size=(S, B))
        probs = softmax(self.W / T)[np.arange(S)[:, None], z]
        return z, draw(rng, probs)

    def wake(self, z, h, eta):
        """Move W[z] toward string h: delta rule on softmax logits (per slot)."""
        S, B = z.shape; p = self.pW()
        n = np.arange(S)[:, None]
        g = -p[n, z]  # S,B,s,v
        np.put_along_axis(g, h[..., None], np.take_along_axis(g, h[..., None], -1) + 1, -1)
        np.add.at(self.W, (np.broadcast_to(n, z.shape), z), eta * g)

    def reinforce(self, z, h, R, eta):
        S, B = z.shape; p = self.pW(); n = np.arange(S)[:, None]
        g = -p[n, z]
        np.put_along_axis(g, h[..., None], np.take_along_axis(g, h[..., None], -1) + 1, -1)
        np.add.at(self.W, (np.broadcast_to(n, z.shape), z), eta * R[..., None, None] * g)

    # --- reader A (teacher only)
    def logrA(self, h):
        lu = np.log(gather(self.PA, h)).sum(-1) - np.log(self.Kr)  # S,B,Kr
        return logsumexp(lu, -1), lu

    def readA(self, rng, h, eta):
        _, lu = self.logrA(h)
        u = draw(rng, softmax(lu))  # sampled winner, S,B
        S, B = u.shape; n = np.arange(S)[:, None]
        tgt = np.zeros((S, B, self.s, self.v)); np.put_along_axis(tgt, h[..., None], 1.0, -1)
        np.add.at(self.PA, (np.broadcast_to(n, u.shape), u), eta * (tgt - self.PA[n, u]))
        self.PA = (1 - self.floor) * self.PA + self.floor / self.v
        return u

    # --- reader B (the writer's own sleep reader)
    def qB(self, h):
        S = h.shape[0]; n = np.arange(S)[:, None, None]; j = np.arange(self.s)[None, None, :]
        return softmax(self.Bl[n, j, h].sum(2) + self.bB[:, None, :])  # S,B,K

    def sleep(self, z, h, eta):
        q = self.qB(h); S, B = z.shape
        err = -q; np.put_along_axis(err, z[..., None], np.take_along_axis(err, z[..., None], -1) + 1, -1)
        n = np.arange(S)[:, None]
        for j in range(self.s): np.add.at(self.Bl, (np.broadcast_to(n, z.shape), j, h[:, :, j]), eta * err)
        self.bB += eta * err.mean(1)


def step(L: Learner, arm, rng, w: Worlds, B, eta, twin=None, own_frac=0.0, h=None, rngw=None):
    """One update of a continuation arm (or of Watching when arm == 'teacher'). rng: the learner's own randomness;
    rngw: the world's (teacher strings); h: teacher strings given from outside (Watching, shared with the twin)."""
    if arm.startswith("mix"):  # mix:<own arm>:<fraction>, interleaved with teacher strings
        _, sub, fr = arm.split(":"); arm = sub if rng.random() < float(fr) else "teacher"
    if arm == "own_plain":  # control: own strings credited by the writing state, no verdict (expected update zero)
        z, hh = L.write(rng, B); L.reinforce(z, hh, np.ones(z.shape), eta["f"]); L.sleep(z, hh, eta["b"]); return
    if arm in ("own", "accept"):
        z, hh = L.write(rng, B)
        lr, _ = L.logrA(hh)
        if arm == "accept": R = (lr >= L.tau[:, None]).astype(float)
        else: R = lr - L.logpW_strings(hh)[0]
        R = R - R.mean(1, keepdims=True)  # batch baseline
        L.reinforce(z, hh, R, eta["p"])
        L.sleep(z, hh, eta["b"])
        return
    if arm == "own_fwd":
        # importance verdict r_A / p_W, self-normalized over the batch: wake on own strings credited by the writing state;
        # its expectation is the gradient of -KL(r_A || p_W) (mass-covering), fixed point p_W = r_A
        T = eta.get("T", 1.0)
        z, hh = L.write(rng, B, T)
        lw = L.logrA(hh)[0] - L.logpW_strings(hh, np.log(softmax(L.W / T)))[0]  # ratio to the proposal (tempered writer)
        if eta.get("clip"): wgt = np.minimum(np.exp(lw), eta["clip"])  # unbiased up to the clip: E_q[r/q] = 1
        else: wgt = np.exp(lw - lw.max(1, keepdims=True)); wgt = wgt / wgt.mean(1, keepdims=True)
        L.reinforce(z, hh, wgt, eta["f"])
        L.sleep(z, hh, eta["b"])
        L.ess.append((wgt.mean(1) ** 2 / (wgt ** 2).mean(1)))
        return
    if arm == "sleep_only":
        z, hh = L.write(rng, B); L.sleep(z, hh, eta["b"]); return
    if arm == "exact_rA":
        # diagnostic oracle: strings drawn from the reader's law r_A, writer credited by its exact posterior. The importance
        # verdict's expected update is exactly this (own_fwd = exact_rA at the cost of the importance weights' variance)
        S = L.W.shape[0]; n = np.arange(S)[:, None]
        u = rng.integers(L.Kr, size=(S, B)); hh = draw(rng, L.PA[n, u])
        _, lz = L.logpW_strings(hh); zh = draw(rng, softmax(lz)); L.wake(zh, hh, eta["w"])
        zs, hs = L.write(rng, B); L.sleep(zs, hs, eta["b"]); return
    if h is None:
        if arm == "twin":
            step(twin, TWIN_RULE, twin.rng, w, B, eta)
            _, h = twin.write(twin.rng, B)
        else:
            _, h = w.sample(rngw, B)
    # reader A learns from the string (teacher-like processing)
    u = L.readA(rng, h, eta["a"])
    lr, _ = L.logrA(h)
    L.recent.append(lr); L.recent = L.recent[-32:]
    L.tau = np.quantile(np.concatenate(L.recent, 1), 0.1, axis=1)
    if arm == "exact":
        _, lz = L.logpW_strings(h); zh = draw(rng, softmax(lz))
    elif arm == "wired":
        zh = u % L.K
    else:
        zh = draw(rng, L.qB(h))
    L.wake(zh, h, eta["w"])
    zs, hs = L.write(rng, B); L.sleep(zs, hs, eta["b"])  # classic sleep, one own string per teacher string


def evaluate(L: Learner, w: Worlds):
    """Exact KLs and readings over all strings (S,)."""
    lW, _ = w.joint_log(np.log(L.pW()), np.full((w.S, L.K), -np.log(L.K)))
    lA, _ = w.joint_log(np.log(L.PA), np.full((w.S, L.Kr), -np.log(L.Kr)))
    ps = np.exp(w.logp_star); pW = np.exp(lW)
    out = dict(kl_fwd=(ps * (w.logp_star - lW)).sum(1), kl_rev=(pW * (lW - w.logp_star)).sum(1),
               kl_A=(ps * (w.logp_star - lA)).sum(1), kl_WA=(pW * (lW - lA)).sum(1))
    pzh = np.exp(w.logpz_star)  # S,K,N joint
    hs = w.all[None].repeat(w.S, 0)  # S,N,s
    for name, post in (("readA", softmax(L.logrA(hs)[1])), ("readB", L.qB(hs))):
        uh = post.argmax(-1)  # S,N
        U = post.shape[-1]
        J = np.zeros((w.S, L.K, U))
        for n in range(w.S): np.add.at(J[n], (slice(None), uh[n]), pzh[n])
        pz = J.sum(2, keepdims=True); pu = J.sum(1, keepdims=True)
        mi = (J * (np.log(J + 1e-30) - np.log(pz * pu + 1e-30))).sum((1, 2))
        out[name] = mi / np.log(L.K)
    return out


def run(args):
    rngw = np.random.default_rng(args.seed)
    w = Worlds(rngw, args.worlds, args.K, args.s, args.m, args.eps)
    eta = dict(a=args.eta_a, w=args.eta_w, b=args.eta_b, p=args.eta_p, f=args.eta_f or args.eta_w, T=args.temp, clip=args.clip)
    def mk(k):
        r = np.random.default_rng([args.seed, k]); L = Learner(r, w, args.sigma0, args.Kr, args.floor); L.rng = r; return L
    L = mk(1); twin = mk(2)
    ck = sorted(set(int(c) for c in args.checks))
    curves = {}
    # Watching: learner and twin see the same teacher strings
    hist = [(0, evaluate(L, w))]; t = 0
    for c in tqdm([c for c in ck if 0 < c <= args.watch], desc="watch", leave=False):
        while t < c:
            _, h = w.sample(rngw, args.B)
            step(L, "teacher", L.rng, w, args.B, eta, h=h); step(twin, "teacher", twin.rng, w, args.B, eta, h=h)
            t += args.B
        hist.append((t, evaluate(L, w)))
    curves["watch"] = hist
    import copy
    for arm in tqdm(args.arms, desc="arms", leave=False):
        L2, tw2 = copy.deepcopy(L), copy.deepcopy(twin)
        L2.rng = np.random.default_rng([args.seed, 10, sum(map(ord, arm))]); tw2.rng = np.random.default_rng([args.seed, 20])
        rw = np.random.default_rng([args.seed, 30])  # same continuation teacher strings for every arm
        t = 0; hist = [(0, evaluate(L2, w))]
        for c in [c for c in ck if 0 < c <= args.cont]:
            while t < c:
                step(L2, arm, L2.rng, w, args.B, eta, twin=tw2, rngw=rw, own_frac=args.own_frac); t += args.B
            hist.append((t, evaluate(L2, w)))
        curves[arm] = hist
        if L2.ess: print(arm, 'ESS fraction by quarter', [f'{np.mean(q):.3f}' for q in np.array_split(np.array(L2.ess), 4)])
    return w, curves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--worlds", type=int, default=16)
    ap.add_argument("--K", type=int, default=8); ap.add_argument("--s", type=int, default=4)
    ap.add_argument("--m", type=int, default=2); ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--Kr", type=int, default=8); ap.add_argument("--floor", type=float, default=1e-4)
    ap.add_argument("--sigma0", type=float, default=0.01)
    ap.add_argument("--eta_a", type=float, default=0.05); ap.add_argument("--eta_w", type=float, default=0.1)
    ap.add_argument("--eta_b", type=float, default=0.1); ap.add_argument("--eta_p", type=float, default=0.05); ap.add_argument("--eta_f", type=float, default=None); ap.add_argument("--temp", type=float, default=1.0); ap.add_argument("--clip", type=float, default=None)
    ap.add_argument("--B", type=int, default=8)
    ap.add_argument("--watch", type=int, default=1024); ap.add_argument("--cont", type=int, default=8192)
    ap.add_argument("--checks", type=float, nargs="+", default=[0, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384])
    ap.add_argument("--arms", nargs="+", default=ARMS); ap.add_argument("--own_frac", type=float, default=0.5)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()
    t0 = time.time()
    w, curves = run(args)
    flat = {}
    for arm, hist in curves.items():
        flat[f"{arm}/t"] = np.array([h[0] for h in hist])
        for k in hist[0][1]: flat[f"{arm}/{k}"] = np.stack([h[1][k] for h in hist])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **flat, args=str(vars(args)))
    for arm, hist in curves.items():
        print(arm, " ".join(f"{h[0]}:{np.median(h[1]['kl_fwd']):.2f}/{np.median(h[1]['kl_rev']):.2f}/A{np.median(h[1]['kl_A']):.2f}/rA{np.median(h[1]['readA']):.2f}/rB{np.median(h[1]['readB']):.2f}" for h in hist))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
