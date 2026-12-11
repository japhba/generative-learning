"""What a sharpened code does to the deep tables of judged_wake_sleep.py: from a checkpoint after Watching, classic wake-sleep goes on with the
reader's logits multiplied by a factor per level. Per level above the first and per time: the mass a row puts on the class its state means
(mean and spread across rows) and the share of valid triples a state writes.

    python judged_wake_sleep_rows.py --dir <checkpoints> --tag S --seeds 0 8 --n 614400 --sharp 1 2 2
"""
import argparse, itertools, json, os, pickle
from multiprocessing import Pool
import numpy as np
from tqdm.auto import tqdm
from judged_wake_sleep import K, Q, Learner, World, watch_step       # the checkpoints name Learner and World as members of __main__


def rows(L):
    """Levels 2 and up: [g, k, c] mass on the modal class of child c under state k, and the share of valid triples per state."""
    cls = L.classes(); G = L.tables(); out = {}
    for l in range(1, L.D):
        cc = cls[l - 1].reshape(L.n[l], 3, K); pc = np.stack([(G[l] * (cc[:, None] == c)).sum(-1) for c in range(Q)], -1)       # [g, k, c, class]
        valid = sum(pc[:, :, 0, t[0]] * pc[:, :, 1, t[1]] * pc[:, :, 2, t[2]] for t in itertools.product(range(Q), repeat=3) if sum(t) % Q == 0)
        out.update({f'mass{l + 1}': float(pc.max(-1).mean()), f'spread{l + 1}': float(pc.max(-1).std()), f'low{l + 1}': float(pc.max(-1).min()), f'high{l + 1}': float(pc.max(-1).max()), f'validstate{l + 1}': float(valid.mean())})
    return out


def one(job):
    cfg, seed = job
    with open(os.path.join(cfg['dir'], f"ckpt_{cfg['tag']}_s{seed}.pkl"), 'rb') as f: L = pickle.load(f)['L']
    w = L.w; rng = np.random.default_rng([seed, 77]); kt, xt = w.sample(np.random.default_rng(10 ** 6), 16384); n = cfg['n'] // 512
    out = [dict(seed=seed, T=0, **rows(L), **L.score(xt, kt, np.random.default_rng(3)))]; L.sharp = tuple(cfg['sharp'])
    for step in range(1, n + 1):
        watch_step(L, w, rng, 512, 3.0, 0.02)
        if step in (n // 12, n // 3, n): out.append(dict(seed=seed, T=step * 512, **rows(L), **L.score(xt, kt, np.random.default_rng(3))))
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--dir', default='/ceph/scratch/jbauer/judged_wake_sleep'); ap.add_argument('--tag', default='S'); ap.add_argument('--seeds', type=int, nargs=2, default=[0, 8])
    ap.add_argument('--n', type=int, default=614400); ap.add_argument('--sharp', type=float, nargs='+', default=[1., 2., 2.]); ap.add_argument('--out', default=None); cfg = vars(ap.parse_args())
    with Pool(min(16, cfg['seeds'][1] - cfg['seeds'][0])) as pool: res = sum(tqdm(pool.imap(one, [(cfg, s) for s in range(*cfg['seeds'])]), total=cfg['seeds'][1] - cfg['seeds'][0], desc='seeds'), [])
    out = cfg['out'] or os.path.join(cfg['dir'], f"{cfg['tag']}_rows.jsonl")
    with open(out, 'w') as f: f.write(json.dumps(dict(config=cfg)) + '\n'); f.writelines(json.dumps(r) + '\n' for r in res)
    for T in sorted({r['T'] for r in res}):
        r = [x for x in res if x['T'] == T]; print(f'T={T:>8d}', '  '.join(f"{k} {np.median([x[k] for x in r]):.3f}" for k in ('loss', 'mass2', 'spread2', 'validstate2', 'mass3', 'spread3', 'low3', 'high3', 'validstate3')))
    print(out)
