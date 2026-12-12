"""Passed strings as positives, scored per problem (protocol: READBACK_CONTRAST_PROTOCOL.md, twenty-third addition). A problem is a
top-level rule (the root's state, 9 of them); a solution is any string that passes every check and shows that rule. For `acc_own` and
`acc_clean` from the stall checkpoint: how often a sample written for each problem passes, and how many different solutions the
learner still writes for a problem (entropy of the forms of the three level-2 groups among passing samples, of 27 in the world).

    python verified_positives_problems.py --seeds 0 8
"""
import argparse, json, os
from multiprocessing import Pool
import numpy as np
from tqdm.auto import tqdm
import judged_wake_sleep as J
import verified_positives as VP
Q, K = J.Q, J.K


def forms(x, D):
    """From the tokens: the form index 3 a + s of every group at every level, forms[l][B, n_l] (meaningful where the group is valid)."""
    let, out = x, []
    for _ in range(D): t = let.reshape(len(x), -1, 3); out.append(t[..., 0] * Q + (t[..., 0] - t[..., 1]) % Q); let = (t[..., 0] - t[..., 1]) % Q
    return out


def measure(L, rng, n=200_000):
    k, x = L.write(rng, n); p = VP.passes(x, L.D); f = forms(x, L.D); root = k[-1][:, 0]
    per = np.array([p[root == r].mean() for r in range(K)])                                    # pass rate for every problem (root state)
    shown = np.bincount(f[-1][p, 0], minlength=K) / max(p.sum(), 1)                             # top-level rules among passing samples
    ent = []
    for r in range(K):                                                                          # different solutions per problem: forms of the three level-2 groups
        m = p & (f[-1][:, 0] == r)
        if m.sum() < 50: ent.append(np.nan); continue
        c = np.bincount((f[-2][m] * np.array([81, 9, 1])).sum(1), minlength=729) / m.sum(); ent.append(float(-(c[c > 0] * np.log(c[c > 0])).sum()))
    return dict(pass_all=float(p.mean()), pass_min=float(per.min()), pass_max=float(per.max()), rules_shown=int((shown > 0.02).sum()), rules_entropy=float(-(shown[shown > 0] * np.log(shown[shown > 0])).sum()), solutions_entropy=float(np.nanmean(ent)))


def run(job):
    cfg, seed, arm = job; L = VP.load(cfg, seed, 'S'); w, D = L.w, L.D; rng = np.random.default_rng([seed, 990 + (arm == 'acc_clean')]); clean = J.World(D, [1.] * D); n, lr = 256, 3.0
    rows = [dict(seed=seed, arm=arm, A=0, **measure(L, rng))]
    for step in range(1, cfg['steps'] + 1):
        xs, got = [], 0
        while got < n:
            x = L.write(rng, 4096)[1] if arm == 'acc_own' else clean.sample(rng, n)[1]; x = x[VP.passes(x, D)]; xs.append(x); got += len(x)
        x = np.concatenate(xs)[:n]; kh, _ = L.read(x, rng); child = [x] + kh[:-1]
        for l in range(1, D): L._writer_step(l, kh[l], child[l], np.ones(kh[l].shape), lr)
        k, xo = L.write(rng, n); L.sleep(k, xo, lr)
        if step in (100, 400, 1500, 3000): rows.append(dict(seed=seed, arm=arm, A=step * n, **measure(L, rng)))
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--seeds', type=int, nargs=2, default=[0, 8]); ap.add_argument('--steps', type=int, default=3000); ap.add_argument('--procs', type=int, default=16)
    ap.add_argument('--ckdir', default='/ceph/scratch/jbauer/judged_wake_sleep'); ap.add_argument('--dir', default='/var/tmp/jbauer/verified_positives')
    cfg = vars(ap.parse_args()); jobs = [(cfg, s, a) for a in ('acc_own', 'acc_clean') for s in range(*cfg['seeds'])]; path = os.path.join(cfg['dir'], 'S_problems.jsonl')
    with Pool(min(cfg['procs'], len(jobs))) as pool, open(path, 'w') as f:
        for rows in tqdm(pool.imap_unordered(run, jobs), total=len(jobs)):
            for r in rows: f.write(json.dumps(r) + '\n')
            f.flush()
    print(path)


if __name__ == '__main__': main()
