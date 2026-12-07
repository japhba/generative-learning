"""Which deep-weight scale does each learning rule reach in a deep Boltzmann machine world? Exact enumeration, no sampling, no learner dynamics.

World: x - h1 - h2, +-1 units, no biases. First layer a tree: G groups of T tokens, one h1 unit per group, weight b1 (sets how sharply a string fixes its level-1 code).
Deep weights W2_star: Gaussian directions, squared norm s per deep unit. Learner family: first layer right, deep weights c * W2_star; every rule picks its c (c = 1 is the world).
Teacher strings only (the normalizer of a directed writer is analytic), with the code of a teacher string
  exact       : drawn from the exact posterior (maximum likelihood)
  means_opt   : factorized over both layers, level-2 reads the level-1 MEANS (best mean-field reader: the standard DBM / deterministic network reader)
  means_1pass : the same, one bottom-up pass
  chain_opt   : level-1 factorized, a SAMPLED level-1 code is passed up, level 2 exact given it (best wake-sleep type reader)
  chain_1pass : the same, level 1 from one bottom-up pass
With own samples read back through the string:
  judge_opt / judge_1pass : an energy model over strings, exp(mean-field bound) / exp(one-pass energy), fitted so that teacher strings and its own strings are read by the same reader;
                            then the writer (family p_c) is fitted to the judge on its own samples (reverse KL).
Usage: python experiments/dbm_factorized_reader.py   (a few minutes on 28 processes, numpy only; writes reports/dbm-factorized-reader.json)
"""
import json, os, pathlib
os.environ.setdefault("OMP_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from tqdm.auto import tqdm

G, T, M2, WORLDS = 4, 3, 2, 16; N = G * T; CS = np.linspace(0, 2, 81); B1S, SS = (0.5, 0.7, 1.0, 1.5), (0.25, 0.5, 1.0, 2.0)
states = lambda n: ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2 - 1
X, H1 = states(N), states(G)
lc = lambda u: np.logaddexp(u, -u)                                                                 # log 2 cosh
def lse(a, axis=None): m = a.max(axis, keepdims=True); return np.squeeze(m + np.log(np.exp(a - m).sum(axis, keepdims=True)), axis)
def ent(m): p = np.clip((1 + m) / 2, 1e-300, 1); q = np.clip((1 - m) / 2, 1e-300, 1); return -(p * np.log(p) + q * np.log(q)).sum(1)
def kl(p, logq): return float((p * (np.log(np.clip(p, 1e-300, 1)) - logq)).sum())
def exact(A, W2, c): return lse(A @ H1.T + lc(c * H1 @ W2).sum(1)[None], 1)                         # log of the unnormalized p_c(x)

def means(A, W2, c, m1, sweeps):
    """Bound with a reader factorized over both layers; coordinate ascent from m1. Returns the bound and the level-1 means."""
    for _ in range(sweeps): m2 = np.tanh(c * m1 @ W2); m1 = np.tanh(A + c * m2 @ W2.T)
    m2 = np.tanh(c * m1 @ W2); return (A * m1).sum(1) + c * ((m1 @ W2) * m2).sum(1) + ent(m1) + ent(m2), m1

def chain(A, W2, c, inits, sweeps):
    """Bound with a factorized level-1 reader whose sampled code is passed up (level 2 exact given the code); best value over damped fixed-point iterates."""
    deep = lc(c * H1 @ W2).sum(1); Q = lambda m, skip=None: np.prod([(1 + m[:, None, j] * H1[None, :, j]) / 2 for j in range(G) if j != skip], axis=0)
    val = lambda m: (A * m).sum(1) + Q(m) @ deep + ent(m); best = np.full(len(A), -np.inf)
    for m1 in inits:
        best = np.maximum(best, val(m1))
        for _ in range(sweeps): m1 = 0.5 * m1 + 0.5 * np.stack([np.tanh(A[:, j] + 0.5 * (Q(m1, j) * H1[None, :, j]) @ deep) for j in range(G)], 1); best = np.maximum(best, val(m1))
    return best

def run(b1, s, seed):
    rng = np.random.default_rng(seed); W2 = rng.normal(size=(G, M2)); W2 *= np.sqrt(s) / np.linalg.norm(W2, axis=0)
    A = b1 * X.reshape(-1, G, T).sum(2); m = np.tanh(A); lp = exact(A, W2, 1.0); lp -= lse(lp); p = np.exp(lp)
    E = np.stack([exact(A, W2, c) for c in CS]); Z = np.array([lse(e) for e in E]); logpc = E - Z[:, None]; p0 = np.exp(logpc[0])
    Cm = (m * p[:, None]).T @ m; Cm0 = (m * p0[:, None]).T @ m                                      # correlations of the level-1 means under teacher strings / under the one-layer learner's own strings
    out = dict(kappa=float(1 - np.diag(Cm).mean()), floor=kl(p, logpc[0]), curv_means=float(np.linalg.eigvalsh(Cm - np.eye(G)).max()), curv_same=float(np.linalg.eigvalsh(Cm - Cm0).max()))
    mfs = [max((means(A, W2, c, m, 200), means(A, W2, c, np.tanh(A + rng.normal(size=A.shape)), 200)), key=lambda r: r[0].mean()) for c in CS]
    B = np.stack([np.maximum(means(A, W2, c, m, 200)[0], r[0]) for c, r in zip(CS, mfs)]); B1 = np.stack([means(A, W2, c, m, 0)[0] for c in CS])
    C1 = np.stack([chain(A, W2, c, [m], 0) for c in CS]); Co = np.stack([chain(A, W2, c, [m, r[1]], 40) for c, r in zip(CS, mfs)]); F = np.stack([lc(A).sum(1) + lc(c * m @ W2).sum(1) for c in CS])
    assert (B1 <= B + 1e-8).all() and (C1 <= Co + 1e-8).all() and (Co <= E + 1e-8).all() and (B1 <= C1 + 1e-8).all(), "bounds out of order"
    for name, obj in dict(exact=E @ p - Z, means_opt=B @ p - Z, means_1pass=B1 @ p - Z, chain_opt=Co @ p - Z, chain_1pass=C1 @ p - Z).items(): i = int(obj.argmax()); out[name] = dict(c=float(CS[i]), kl=kl(p, logpc[i]))
    for name, J in dict(judge_opt=B, judge_1pass=F).items():
        ZJ = np.array([lse(j) for j in J]); i = int((J @ p - ZJ).argmax()); logq = J[i] - ZJ[i]; k = int(np.argmin([(np.exp(l) * (l - logq)).sum() for l in logpc]))
        out[name] = dict(c=float(CS[k]), kl=kl(p, logpc[k]), c_judge=float(CS[i]), kl_judge=kl(p, logq))
    return out

ARMS = ("exact", "means_opt", "means_1pass", "chain_opt", "chain_1pass", "judge_opt", "judge_1pass")
def job(args): return run(*args)

if __name__ == "__main__":
    jobs = [(b1, s, 100 + w) for b1 in B1S for s in SS for w in range(WORLDS)]; res = dict(G=G, T=T, M2=M2, worlds=WORLDS, cells={})
    with ProcessPoolExecutor(28) as ex: done = list(tqdm(ex.map(job, jobs), total=len(jobs), desc="worlds"))
    for n, (b1, s) in enumerate((b1, s) for b1 in B1S for s in SS):
        runs = done[n * WORLDS:(n + 1) * WORLDS]; row = {q: float(np.mean([r[q] for r in runs])) for q in ("kappa", "floor", "curv_means", "curv_same")}
        for a in ARMS: row[a] = {q: float(np.mean([r[a][q] for r in runs])) for q in runs[0][a]} | dict(stuck=int(sum(r[a]["c"] == 0 for r in runs)), share_left=float(np.mean([r[a]["kl"] / r["floor"] for r in runs])), share_left_max=float(np.max([r[a]["kl"] / r["floor"] for r in runs])))
        res["cells"][f"b1={b1},s={s}"] = row
        print(f"b1 {b1} s {s}: kappa {row['kappa']:.2f}, deep layer worth {row['floor']:.3f} nats, curvature at c = 0: means {row['curv_means']:+.3f}, same reader both sides {row['curv_same']:+.3f}\n   " + " | ".join(f"{a}: c {row[a]['c']:.2f}, left {row[a]['share_left']:.2f} (max {row[a]['share_left_max']:.2f}), stuck {row[a]['stuck']}/{WORLDS}" for a in ARMS), flush=True)
    path = pathlib.Path(__file__).resolve().parents[1] / "reports" / "dbm-factorized-reader.json"; path.write_text(json.dumps(res, indent=1)); print(path)
