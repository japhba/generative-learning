"""Passed strings as positives on the noisy Z_3 tree (README validation section, 12 Dec 2026; protocol: READBACK_CONTRAST_PROTOCOL.md,
twentieth addition). World, learner and checkpoints are those of judged_wake_sleep.py.

The rule: a wake step, weight 1, on strings that pass a pass/fail verdict, credited at the states the learner's own one-pass reader
draws (tokens only, no minus phase). Two verdicts: the token verdict (a group is valid if the letters of its three children sum to
zero; the letter of a child above the tokens is the first minus the second letter of its own children; a string passes if every
group is valid) and the learner's own check (in one reading, every group's most probable state has probability above 1/2).

  eval   checkpoint only: pass rates, the own check, the best of P candidates by the reader's score, the writer with its logits
         multiplied by a factor
  train  from a checkpoint: `acc_own`, `acc_self`, `acc_twin`, `acc_clean`, `acc_teacher`, `acc_own_mix` (see the protocol)
"""
import argparse
import copy
import json
import os
import pickle
from multiprocessing import Pool

import numpy as np
from tqdm.auto import tqdm

import __main__
import judged_wake_sleep as J
__main__.Learner, __main__.World = J.Learner, J.World                              # the checkpoints were pickled by judged_wake_sleep.py run as a script
Q, K = J.Q, J.K
ARMS = ('acc_own', 'acc_self', 'acc_twin', 'acc_clean', 'acc_teacher', 'acc_own_mix', 'acc_self2')
BETAS = (1.25, 1.5, 2., 3., 4.)
PS = (1, 2, 4, 8, 16, 32, 64, 128)


def verdict(x, D):
    """ok[l][B, n_l]: is the group valid (letters of its three children sum to zero)? Tokens only."""
    let, ok = x, []
    for l in range(D):
        t = let.reshape(len(x), -1, 3); ok.append(t.sum(2) % Q == 0); let = (t[..., 0] - t[..., 1]) % Q
    return ok


def passes(x, D): return np.concatenate(verdict(x, D), 1).all(1)


def check(L, x, rng):
    """The learner's own check of strings x in one reading: the states read, sure[B], score[B]."""
    kh, q = L.read(x, rng); conf = np.concatenate([ql.max(-1) for ql in q], 1)
    return kh, conf.min(1) > 0.5, np.log(conf).sum(1)


def agree(L, x, rng):
    """Second own check: read x with the most probable state at every level; is x what the writer's most probable choices write from that
    reading (tokens at level 1, classes of the children above)?"""
    Ls = copy.copy(L); Ls.sharp = (50.,) * L.D; kh, _ = Ls.read(x, rng); cls = L.classes(); B = len(x); child = [x] + kh[:-1]; ok = []
    for l in range(L.D):
        ch = child[l].reshape(B, L.n[l], 3); m = L.V[l].argmax(-1)[L.gi[l][None], kh[l]]        # [B, g, c]: what is there, what the read state writes most often
        if l: cc = cls[l - 1].reshape(1, L.n[l], 3, K); ch, m = np.take_along_axis(cc, ch[..., None], 3)[..., 0], np.take_along_axis(cc, m[..., None], 3)[..., 0]
        ok.append((ch == m).all(2))
    return np.concatenate(ok, 1).all(1)


def tempered(L, beta):
    """A copy of L whose writer logits are multiplied by beta[l] at level l + 1."""
    Lt = copy.deepcopy(L)
    for l in range(L.D): Lt.V[l] = Lt.V[l] * beta[l]
    return Lt


def own_stats(L, rng, n_own=8192):
    """Own samples at temperature 1 under the token verdict and the own check."""
    xo = L.write(rng, n_own)[1]; ok = verdict(xo, L.D); p = np.concatenate(ok, 1).all(1); _, sure, _ = check(L, xo, rng)
    ag = agree(L, xo, rng)
    return dict(pass_own=float(p.mean()), sure_own=float(sure.mean()), prec=float((p & sure).sum() / sure.sum()), rec=float((p & sure).sum() / p.sum()), agree_own=float(ag.mean()), prec2=float((p & ag).sum() / ag.sum()),
                rec2=float((p & ag).sum() / p.sum()), **{f'tv{l + 1}': float(ok[l].mean()) for l in range(L.D)})


def load(cfg, seed, ck):
    with open(os.path.join(cfg['ckdir'], f'ckpt_{ck}_s{seed}.pkl'), 'rb') as f: return pickle.load(f)['L']


def evaluate(job):
    """Part A for one seed: one row per read-out."""
    cfg, seed = job; L, T = load(cfg, seed, cfg['ck']), load(cfg, seed ^ 1, cfg['ck']); w, D = L.w, L.D; rng = np.random.default_rng([seed, 700])
    kt, xt = w.sample(np.random.default_rng(10 ** 6), cfg['n_test']); rows = []; N, M = cfg['n_own'], cfg['trials']
    rows.append(dict(seed=seed, what='checkpoint', **L.score(xt, kt, rng), **own_stats(L, rng, N), pass_teacher=float(passes(w.sample(rng, N)[1], D).mean())))
    xtw = T.write(rng, N)[1]; p = passes(xtw, D); _, sure, _ = check(L, xtw, rng)                # the twin's samples, read by the learner
    rows.append(dict(seed=seed, what='twin_read', pass_twin=float(p.mean()), prec=float((p & sure).sum() / sure.sum()), rec=float((p & sure).sum() / p.sum())))
    for name, beta in [(f'deep_x{b:g}', (1., b, b)) for b in BETAS] + [(f'all_x{b:g}', (b, b, b)) for b in (2., 4.)]:
        Lt = tempered(L, beta); sc = Lt.score(xt, kt, rng)
        rows.append(dict(seed=seed, what=name, loss=sc['loss'], valid2=sc['valid2'], valid3=sc['valid3'], pass_own=float(passes(Lt.write(rng, N)[1], D).mean())))
    for name, x in (('agree_own', L.write(rng, N)[1]), ('agree_twin', xtw)):                    # second own check
        p, ok = passes(x, D), agree(L, x, rng); rows.append(dict(seed=seed, what=name, acc=float(ok.mean()), prec=float((p & ok).sum() / ok.sum()), rec=float((p & ok).sum() / p.sum())))
    for b2 in (1.25, 1.5, 1.75, 2.):                                                            # one factor per deep level
        for b3 in (1.5, 2., 2.5, 3., 4.): rows.append(dict(seed=seed, what=f'two_x{b2:g}_x{b3:g}', loss=tempered(L, (1., b2, b3)).score(xt, kt, rng)['loss']))
    src = dict(own=lambda n: L.write(rng, n)[1], twin=lambda n: T.write(rng, n)[1], teacher=lambda n: w.sample(rng, n)[1], random=lambda n: rng.integers(Q, size=(n, Q ** D)))
    for name, f in src.items():                                                                 # practice in context: the best of P candidates by the reader's score
        x = f(M * PS[-1]); p = passes(x, D).reshape(M, -1); sc = check(L, x, rng)[2].reshape(M, -1)
        rows.append(dict(seed=seed, what=f'best_{name}', **{f'P{P}': float(p[np.arange(M), sc[:, :P].argmax(1)].mean()) for P in PS}))
    return rows


def train(job):
    """Parts B and C: one arm from one seed's checkpoint. Rows by accepted strings (A), drawn strings (G) and fresh teacher strings of the classic step (T)."""
    cfg, seed, arm = job; L = load(cfg, seed, cfg['ck']); w, D = L.w, L.D; rng = np.random.default_rng([seed, 800 + ARMS.index(arm)]); n, lr = cfg['n_use'], cfg['lr']
    kt, xt = w.sample(np.random.default_rng(10 ** 6), cfg['n_test']); clean = J.World(D, [1.] * D); twin = load(cfg, seed ^ 1, cfg['ck']) if arm == 'acc_twin' else None
    source = dict(acc_own=lambda m: L.write(rng, m)[1], acc_self=lambda m: L.write(rng, m)[1], acc_self2=lambda m: L.write(rng, m)[1], acc_own_mix=lambda m: L.write(rng, m)[1], acc_twin=lambda m: twin.write(rng, m)[1],
                  acc_clean=lambda m: clean.sample(rng, m)[1], acc_teacher=lambda m: w.sample(rng, m)[1])[arm]
    accept = (lambda x: check(L, x, rng)[1]) if arm == 'acc_self' else (lambda x: agree(L, x, rng)) if arm == 'acc_self2' else (lambda x: passes(x, D)); chunk = n if arm == 'acc_clean' else cfg['chunk']
    A = G = T = 0; ev = J.eval_steps(cfg['steps']); row = lambda: dict(seed=seed, arm=arm, A=A, G=G, T=T, **L.score(xt, kt, rng), **own_stats(L, rng)); rows = [row()]
    for step in range(1, cfg['steps'] + 1):
        xs, got, drawn = [], 0, 0
        while got < n and drawn < chunk * cfg['max_chunks']:
            x = source(chunk); drawn += chunk; x = x[accept(x)]; xs.append(x); got += len(x)
        x = np.concatenate(xs)[:n]; A += len(x); G += drawn
        kh, _ = L.read(x, rng); child = [x] + kh[:-1]                                           # credit where the learner reads the string
        for l in range(1, D): L._writer_step(l, kh[l], child[l], np.ones(kh[l].shape), lr * len(x) / n)
        k, xo = L.write(rng, n); L.sleep(k, xo, lr)                                             # the reader follows the writer
        if arm == 'acc_own_mix': L.wake(w.sample(rng, n)[1], rng, lr); T += n
        if step in ev: rows.append(row())
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['eval', 'train'])
    ap.add_argument('--ck', default='S'); ap.add_argument('--ckdir', default='/ceph/scratch/jbauer/judged_wake_sleep'); ap.add_argument('--dir', default='/var/tmp/jbauer/verified_positives')
    ap.add_argument('--seeds', type=int, nargs=2, default=[0, 16]); ap.add_argument('--arms', nargs='+', default=list(ARMS)); ap.add_argument('--procs', type=int, default=24); ap.add_argument('--suffix', default='')
    ap.add_argument('--n_test', type=int, default=16384); ap.add_argument('--n_own', type=int, default=8192); ap.add_argument('--trials', type=int, default=512)
    ap.add_argument('--steps', type=int, default=3000); ap.add_argument('--n_use', type=int, default=256); ap.add_argument('--chunk', type=int, default=4096); ap.add_argument('--max_chunks', type=int, default=16); ap.add_argument('--lr', type=float, default=3.0)
    cfg = vars(ap.parse_args()); os.makedirs(cfg['dir'], exist_ok=True); seeds = range(*cfg['seeds'])
    jobs, fn = ([(cfg, s) for s in seeds], evaluate) if cfg['cmd'] == 'eval' else ([(cfg, s, a) for a in cfg['arms'] for s in seeds], train)
    path = os.path.join(cfg['dir'], f"{cfg['ck']}_{cfg['cmd']}{cfg['suffix']}.jsonl")
    with Pool(cfg['procs']) as pool, open(path, 'w') as f:
        for rows in tqdm(pool.imap_unordered(fn, jobs), total=len(jobs), desc=cfg['cmd']):
            for r in rows: f.write(json.dumps(r) + '\n')
            f.flush()
    print(path)


if __name__ == '__main__': main()
