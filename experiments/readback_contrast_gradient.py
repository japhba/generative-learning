"""Is the read-back contrast the likelihood gradient? At a Watching checkpoint of judged_wake_sleep.py, with no weight changed, compare per
level the expected update of the writer's logits under

    exact     the likelihood gradient on teacher strings (exact posterior of the writer, sum-product)
    wake      the classic wake step: teacher strings as the reader reads them
    own       the same wake step on own samples as the reader reads them
    contrast  wake - own
    wrote     the wake step on own samples at the states that wrote them (zero in expectation)

by the cosine with `exact`, the length, and the projection on `exact`. A second, independent estimate of `exact` gives the ceiling the
sampling noise leaves for a cosine.

    python readback_contrast_gradient.py --ck S Searly F4 --seeds 0 8
"""
import argparse, copy, json, os, pickle
from multiprocessing import Pool

os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
import numpy as np
from tqdm.auto import tqdm

import __main__
import judged_wake_sleep as J
import readback_contrast as R
__main__.Learner, __main__.World = J.Learner, J.World


def direction(stats, G): return [s[0] - s[1][:, :, None, None] * g for s, g in zip(stats, G)]


def mean_stats(fn, n):
    parts = [fn() for _ in range(n)]; return [(np.mean([p[l][0] for p in parts], 0), np.mean([p[l][1] for p in parts], 0)) for l in range(len(parts[0]))]


def cos(a, b): return float((a * b).sum() / np.sqrt((a ** 2).sum() * (b ** 2).sum()))


def exact_gradient(L, w, rng, nb, B):
    Le = copy.deepcopy(L); Le.homeo = 0.; V0 = [v.copy() for v in Le.V]; out = [np.zeros_like(v) for v in L.V]
    for _ in range(nb):
        Le.V = [v.copy() for v in V0]; Le.rho = L.rho.copy(); Le.exact(w.sample(rng, B)[1], 1.0)
        for l in range(L.D): out[l] += (Le.V[l] - V0[l]) / nb
    return out


def one(job):
    cfg, ck, seed = job; B = cfg['B']; nb = cfg['n'] // B
    with open(os.path.join(cfg['ckdir'], f'ckpt_{ck}_s{seed}.pkl'), 'rb') as f: L = pickle.load(f)['L']
    w = L.w; rng = np.random.default_rng([seed, 4242]); G = L.tables()
    ex, ex2 = exact_gradient(L, w, rng, nb, B), exact_gradient(L, w, rng, nb, B)
    wake = direction(mean_stats(lambda: R.read_stats(L, w.sample(rng, B)[1], rng), nb), G)
    own = direction(mean_stats(lambda: R.read_stats(L, L.write(rng, B)[1], rng), nb), G)
    wrote = direction(mean_stats(lambda: R.wrote_stats(L, *L.write(rng, B)), nb), G)
    rows = []
    for l in range(L.D):
        con = wake[l] - own[l]; n = lambda a: float(np.sqrt((a ** 2).sum()))
        rows.append(dict(ck=ck, seed=seed, level=l + 1, cos_ceiling=cos(ex[l], ex2[l]), cos_contrast=cos(con, ex[l]), cos_wake=cos(wake[l], ex[l]), cos_minus_own=cos(-own[l], ex[l]), cos_wrote=cos(wrote[l], ex[l]),
                         len_exact=n(ex[l]), len_contrast=n(con), len_wake=n(wake[l]), len_own=n(own[l]), len_wrote=n(wrote[l]), proj_contrast=float((con * ex[l]).sum() / (ex[l] ** 2).sum())))
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--ck', nargs='+', default=['S']); ap.add_argument('--seeds', type=int, nargs=2, default=[0, 8]); ap.add_argument('--n', type=int, default=262144); ap.add_argument('--B', type=int, default=8192)
    ap.add_argument('--ckdir', default='/ceph/scratch/jbauer/judged_wake_sleep'); ap.add_argument('--procs', type=int, default=24); ap.add_argument('--dir', default='/var/tmp/jbauer/readback_contrast')
    cfg = vars(ap.parse_args()); os.makedirs(cfg['dir'], exist_ok=True); jobs = [(cfg, ck, s) for ck in cfg['ck'] for s in range(*cfg['seeds'])]; out = os.path.join(cfg['dir'], 'gradient_check.jsonl')
    with Pool(min(cfg['procs'], len(jobs))) as pool, open(out, 'w') as f:
        f.write(json.dumps(dict(config=cfg)) + '\n')
        for rows in tqdm(pool.imap_unordered(one, jobs), total=len(jobs)):
            for r in rows: f.write(json.dumps(r) + '\n')
            f.flush()
    print(out)


if __name__ == '__main__': main()
