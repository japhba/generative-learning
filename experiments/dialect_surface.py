"""Are the samples of a practiced learner still like teacher strings on the surface? (README, Setting: own samples and teacher strings
are alike down to second-order statistics of the tokens.) Twenty-ninth addition of READBACK_CONTRAST_PROTOCOL.md.

For the checkpoints of dialect_positives.py (W: after Watching; M100, M300, P: after 100, 300 and 3,000 steps of practice on own passed
samples; E_<arm>: the end state of an arm run with --save_end), per seed:
  single, pair      squared distance between the frequency vectors of N own samples and N teacher strings (single tokens; all 351 pairs
                    of tokens), over the same distance between two sets of N teacher strings. 1 means: not told apart at this N.
  pair_in1/in2/out  the same for pairs inside one level-1 group, inside one level-2 group (two level-1 groups), across level-2 groups
  *_twin            a twin's samples against the learner's own, over the same teacher floor
  *_pass            the positives: passed own samples against passed teacher strings (n_pass per set)
  tv_*              total-variation distance of a pair table from the teacher's, largest and mean over the pairs (does not depend on N
                    beyond its noise floor tv_floor_*)

    python dialect_surface.py --k_top 3 --cks W M100 M300 P
    python dialect_surface.py --k_top 3 --labeled --cks E_acc_own_free E_acc_own_mix_0.75 --seeds 0 8
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
from tqdm.auto import tqdm

import judged_wake_sleep as J
import verified_positives as VP
import dialect_positives as DP

Q = J.Q
sys.modules['__main__'].Small = DP.Small        # the checkpoints were pickled by dialect_positives.py run as a script


def feats(x, chunk=50_000):
    """Frequencies of single tokens [n Q] and of every pair of tokens [pairs, Q Q]."""
    n = x.shape[1]; s = np.zeros(n * Q); p = np.zeros((n * Q, n * Q))
    for i in range(0, len(x), chunk): one = np.eye(Q, dtype=np.float32)[x[i:i + chunk]].reshape(-1, n * Q); s += one.sum(0); p += one.T @ one
    return dict(single=s / len(x), pair=(p / len(x)).reshape(n, Q, n, Q).transpose(0, 2, 1, 3)[np.triu_indices(n, 1)].reshape(-1, Q * Q))


def passed(draw, accept, n, chunk=200_000, max_draws=12_000_000):
    """The first n strings of a source that pass, and the pass rate."""
    xs, got, drawn = [], 0, 0
    while got < n and drawn < max_draws: x, q = draw(chunk); ok = accept(x, q); xs.append(x[ok]); got += int(ok.sum()); drawn += chunk
    return np.concatenate(xs)[:n], got / drawn


def compare(F, a, b, fa, fb, kinds):
    """Squared distance of the frequencies of sets a and b over that of the two teacher sets fa and fb, for singles, pairs and the three kinds of pair."""
    d = lambda u, v, k, m=slice(None): float(((F[u][k][m] - F[v][k][m]) ** 2).sum())
    out = {k: d(a, b, k) / d(fa, fb, k) for k in ('single', 'pair')}
    out.update({f'pair_{name}': d(a, b, 'pair', m) / d(fa, fb, 'pair', m) for name, m in kinds.items()}); return out


def surface(job):
    cfg, seed, which = job; L, Tw = DP.load(cfg, seed, which), DP.load(cfg, seed ^ 1, which); w, D = L.w, L.D; rng = np.random.default_rng([seed, 970]); N, lab = cfg['n'], cfg['labeled']
    own = lambda m: (lambda k, x: (x, k[-1][:, 0]))(*L.write(rng, m)); twin = lambda m: (lambda k, x: (x, k[-1][:, 0]))(*Tw.write(rng, m)); tea = lambda m: (lambda k, x: (x, J.S_OF[k[-1][:, 0]]))(*w.sample(rng, m))
    verdict = (lambda x, q: VP.passes(x, D) & (DP.shown_class(x, D) == q)) if lab else (lambda x, q: VP.passes(x, D))
    i, j = np.triu_indices(L.n[0] * 3, 1); kinds = dict(in1=i // 3 == j // 3, in2=(i // 9 == j // 9) & (i // 3 != j // 3), out=i // 9 != j // 9)
    F = {name: feats(f(N)[0]) for name, f in (('own', own), ('twin', twin), ('teaA', tea), ('teaB', tea))}
    out = dict(seed=seed, k_top=cfg['k_top'], labeled=lab, ck=which, **compare(F, 'own', 'teaA', 'teaA', 'teaB', kinds), **{f'{k}_twin': v for k, v in compare(F, 'twin', 'own', 'teaA', 'teaB', kinds).items()})
    tv = lambda a, b: 0.5 * np.abs(a - b).sum(1); ref = (F['teaA']['pair'] + F['teaB']['pair']) / 2; t, t0 = tv(F['own']['pair'], ref), tv(F['teaA']['pair'], F['teaB']['pair'])
    out.update(tv_max=float(t.max()), tv_mean=float(t.mean()), tv_floor_max=float(t0.max()), tv_floor_mean=float(t0.mean()), **{f'tv_mean_{name}': float(t[m].mean()) for name, m in kinds.items()})
    xo, ro = passed(own, verdict, cfg['n_pass']); n = len(xo); xa, ra = passed(tea, verdict, n); xb, _ = passed(tea, verdict, n); assert len(xa) == len(xb) == n, 'too few passed teacher strings'
    Fp = dict(own=feats(xo), teaA=feats(xa), teaB=feats(xb))
    out.update(n_pass=n, pass_own=ro, pass_teacher=ra, **{f'{k}_pass': v for k, v in compare(Fp, 'own', 'teaA', 'teaA', 'teaB', kinds).items()}); return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--k_top', type=int, default=3); ap.add_argument('--labeled', action='store_true'); ap.add_argument('--cks', nargs='+', default=['W', 'M100', 'M300', 'P'])
    ap.add_argument('--ckdir', default='/ceph/scratch/jbauer/dialect_positives'); ap.add_argument('--dir', default='/var/tmp/jbauer/dialect_positives'); ap.add_argument('--seeds', type=int, nargs=2, default=[0, 16])
    ap.add_argument('--n', type=int, default=200_000); ap.add_argument('--n_pass', type=int, default=50_000); ap.add_argument('--procs', type=int, default=8); ap.add_argument('--suffix', default='')
    cfg = vars(ap.parse_args()); jobs = [(cfg, s, c) for c in cfg['cks'] for s in range(*cfg['seeds'])]; path = os.path.join(cfg['dir'], f"{DP.tag(cfg)}_surface{cfg['suffix']}.jsonl")
    with Pool(min(cfg['procs'], len(jobs))) as pool, open(path, 'w') as f:
        for r in tqdm(pool.imap_unordered(surface, jobs), total=len(jobs), desc='surface'): f.write(json.dumps(r) + '\n'); f.flush()
    print(path)


if __name__ == '__main__': main()
