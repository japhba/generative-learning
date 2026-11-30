"""Frontier practice with a locally computed ratio verdict (tex/spec_feasibility.tex, Prop. 4; tex/frontier_solution.tex).

World (from ratio_verdict.py with eps = 0): root z on K values, s slots, slot symbol on v = K m values, disjoint synonym
codes, so p_star is uniform on its support. Learner: writer W (softmax logits per slot), sleep reader B (naive Bayes,
trained by sleep on own strings), judge = table of strings seen in Watching (Hebbian counting, never sees the writer).
Practice: own string (z~, h~), verdict V = 1[h~ seen], weight R = V / p_S_hat - 1 (p_S_hat: running pass rate), three-factor
update of W[z~] (score function at the writing state). For a writer uniform on its support V / p_S is the ratio
r_A / p_W, so its expected update is exact-credit wake on the judge's law (Prop. 2). Teacher strings are credited by B
(classic wake-sleep; one own string for sleep per teacher string, free of sample cost).
Prediction: practice escapes the frontier at rate eta_W C, teacher strings at eta_W C phi(eta_B / (eta_W C)) < eta_W C, so
own beats teacher at matched rates eta_B = eta_W; the plain indicator (e = p_S) does not.
"""
import argparse, copy, time
from pathlib import Path
import numpy as np
from tqdm.auto import tqdm
from ratio_verdict import Worlds, Learner, softmax, draw, evaluate as evaluate_rv


def evaluate(L, w):
    """Forward KL on the support, mass the writer puts on valid strings, and reading of the root (NMI) by B."""
    with np.errstate(divide="ignore", invalid="ignore"):
        lW, _ = w.joint_log(np.log(L.pW()), np.full((w.S, L.K), -np.log(L.K)))
        ps = np.exp(w.logp_star); on = ps > 0
        kl = np.where(on, ps * (np.where(on, w.logp_star, 0) - lW), 0).sum(1)
        valid = (np.exp(lW) * on).sum(1)
        pW = np.exp(lW) / np.exp(lW).sum(1, keepdims=True)
        cover = (np.minimum(pW, ps)).sum(1)  # 1 - total variation
        rB = evaluate_rv(L, w)["readB"]
    return dict(kl_fwd=kl, valid=valid, cover=cover, readB=rB)


class Judge:
    """Counters at the judge's check units: teacher strings seen in Watching (T) and running frequencies of the strings it is
    shown in practice (O, one table per source). Both are local Hebbian counts; neither touches the writer."""
    def __init__(self, w: Worlds): self.v, self.s = w.v, w.s; self.T = np.zeros((w.S, w.v ** w.s))
    def idx(self, h): return np.ravel_multi_index(tuple(h[..., j] for j in range(self.s)), (self.v,) * self.s)
    def see(self, h): n = np.arange(h.shape[0])[:, None]; np.add.at(self.T, (np.broadcast_to(n, h.shape[:2]), self.idx(h)), 1)
    def verdict(self, h): n = np.arange(h.shape[0])[:, None]; return (self.T[n, self.idx(h)] > 0).astype(float)
    def rJ(self, h): n = np.arange(h.shape[0])[:, None]; return (self.T / self.T.sum(1, keepdims=True))[n, self.idx(h)]


def own_freq(L, J, h, key="O", lam=None):
    lam = LAM if lam is None else lam
    """Running frequency of each string among the strings this learner shows the judge (initialized uniform)."""
    S = h.shape[0]; n = np.arange(S)[:, None]
    if not hasattr(L, key): setattr(L, key, np.full((S, J.v ** J.s), 1.0 / J.v ** J.s))
    O = getattr(L, key); f = O[n, J.idx(h)].copy()
    H = np.zeros_like(O); np.add.at(H, (np.broadcast_to(n, h.shape[:2]), J.idx(h)), 1.0 / h.shape[1])
    setattr(L, key, (1 - lam) * O + lam * H)
    return f


def practice(L, J, rng, B, eta, rule):
    z, h = L.write(rng, B); V = J.verdict(h)
    L.pS = 0.99 * L.pS + 0.01 * V.mean(1)
    if rule == "rescaled": R = V / L.pS[:, None] - 1
    elif rule == "plain": R = V - L.pS[:, None]
    elif rule == "none": R = np.ones_like(V)
    elif rule == "ratio_exact": R = np.minimum(J.rJ(h) / np.exp(L.logpW_strings(h)[0]), CLIP) - 1  # README ratio verdict, p_W exact
    elif rule == "ratio_local": R = np.minimum(J.rJ(h) / own_freq(L, J, h), CLIP) - 1  # same, p_W estimated by the judge's counters
    L.reinforce(z, h, R, eta["w"]); L.sleep(z, h, eta["b"])


def teacher_step(L, h, rng, eta, credit="B", R=None):
    if credit == "exact": _, lz = L.logpW_strings(h); zh = draw(rng, softmax(lz))
    else: zh = draw(rng, L.qB(h))
    if R is None: L.wake(zh, h, eta["w"])
    else: L.reinforce(zh, h, R, eta["w"])
    zs, hs = L.write(rng, h.shape[1]); L.sleep(zs, hs, eta["b"])  # classic sleep, no sample cost


def step(L, J, arm, rng, rngw, w, B, eta, twin=None):
    if arm.startswith("frozenB|"): eta = dict(eta, b=0.0); arm = arm.split("|")[1]  # the sleep reader never learns
    if arm.startswith("mix"):  # mix:<rule>:<frac>: that source with probability frac, else a fresh teacher string
        _, rule, fr = arm.split(":"); arm = rule if rng.random() < float(fr) else "teacher"
    if arm in ("rescaled", "plain", "none", "ratio_exact", "ratio_local"): return practice(L, J, rng, B, eta, arm)
    if arm == "sleep_only": z, h = L.write(rng, B); L.sleep(z, h, eta["b"]); return
    if arm in ("twin", "twin_verdict"):  # a twin practising in parallel with the main rule; its strings credited by B
        practice(twin, J, twin.rng, B, eta, MAIN); _, h = twin.write(twin.rng, B)
        if arm == "twin": return teacher_step(L, h, rng, eta)
        return teacher_step(L, h, rng, eta, R=np.minimum(J.rJ(h) / own_freq(L, J, h, "Otw"), CLIP))  # same verdict, B credit
    _, h = w.sample(rngw, B)
    teacher_step(L, h, rng, eta, credit="exact" if arm == "teacher_exact" else "B")


def run(a):
    rngw = np.random.default_rng(a.seed)
    w = Worlds(rngw, a.worlds, a.K, a.s, a.m, 0.0)
    eta = dict(w=a.eta_w, b=a.eta_b)
    def mk(k):
        r = np.random.default_rng([a.seed, k]); L = Learner(r, w, a.sigma0, a.K, 1e-4); L.rng = r
        L.pS = np.full(w.S, w.K * (w.m / w.v) ** w.s); L.pSt = L.pS.copy(); return L
    L, twin, J = mk(1), mk(2), Judge(w)
    t = 0; watch = [(0, evaluate(L, w))]
    for c in [c for c in a.checks if 0 < c <= a.watch]:
        while t < c:
            _, h = w.sample(rngw, a.B); J.see(h)
            teacher_step(L, h, L.rng, eta); teacher_step(twin, h, twin.rng, eta); t += a.B
        watch.append((t, evaluate(L, w)))
    curves = {"watch": watch}
    for arm in tqdm(a.arms, desc=f"arms eta_b={a.eta_b}", leave=False):
        L2, tw2 = copy.deepcopy(L), copy.deepcopy(twin)
        L2.rng = np.random.default_rng([a.seed, 10, sum(map(ord, arm))]); tw2.rng = np.random.default_rng([a.seed, 20])
        rw = np.random.default_rng([a.seed, 30]); t = 0; hist = [(0, evaluate(L2, w))]
        for c in [c for c in a.checks if 0 < c <= a.cont]:
            while t < c: step(L2, J, arm, L2.rng, rw, w, a.B, eta, tw2); t += a.B
            hist.append((t, evaluate(L2, w)))
        curves[arm] = hist
    return curves


CLIP, MAIN, LAM = 20.0, "ratio_local", 0.01
ARMS = ["teacher", "teacher_exact", "ratio_local", "ratio_exact", "rescaled", "plain", "none", "sleep_only", "twin",
        "twin_verdict"] + [f"mix:{r}:{f}" for r in ("ratio_local", "twin_verdict", "none", "sleep_only") for f in (0.125, 0.25, 0.5, 0.75)] \
       + ["mix:ratio_exact:0.5", "frozenB|mix:ratio_local:0.5", "frozenB|teacher"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--worlds", type=int, default=32)
    ap.add_argument("--K", type=int, default=8); ap.add_argument("--s", type=int, default=2); ap.add_argument("--m", type=int, default=2)
    ap.add_argument("--sigma0", type=float, default=0.01); ap.add_argument("--eta_w", type=float, default=0.1)
    ap.add_argument("--eta_b", type=float, default=0.1); ap.add_argument("--B", type=int, default=8)
    ap.add_argument("--watch", type=int, default=512); ap.add_argument("--cont", type=int, default=8192)
    ap.add_argument("--checks", type=int, nargs="+", default=[0, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384])
    ap.add_argument("--arms", nargs="+", default=ARMS); ap.add_argument("--out", required=True)
    ap.add_argument("--lam", type=float, default=0.01); ap.add_argument("--clip", type=float, default=20.0)
    a = ap.parse_args(); t0 = time.time(); LAM, CLIP = a.lam, a.clip
    curves = run(a)
    flat = {}
    for arm, hist in curves.items():
        flat[f"{arm}/t"] = np.array([x[0] for x in hist])
        for k in hist[0][1]: flat[f"{arm}/{k}"] = np.stack([x[1][k] for x in hist])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); np.savez(a.out, **flat, args=str(vars(a)))
    for arm, hist in curves.items():
        print(f"{arm:14s}", " ".join(f"{x[0]}:{np.median(x[1]['kl_fwd']):.2f}/{np.median(x[1]['valid']):.2f}/{np.median(x[1]['readB']):.2f}" for x in hist))
    print(f"done in {time.time() - t0:.0f}s")
