"""Read-back contrast on the noisy Z_3 tree: the wake step, with a minus sign, on own samples as the reader reads them.

World and learner are those of judged_wake_sleep.py (imported): a tree of groups with 9 states, writer tables V, a one-pass reader U
that hands up one drawn state per group. One update of the writer, used in three regimes:

    dV = lr ( <wake step>_{teacher strings as read}  -  <wake step>_{own samples as read} )        wake step of a row: J - m G

J[g, k, c, h] is the mean of q(k) 1[child c shows h] and m[g, k] the mean of q(k), with q the reader's probability of state k of group g
given the three children it read (recognized latents only: the state that wrote an own sample is never used).

  watching   teacher strings only: the first term alone. Classic wake-sleep (`ws`), or the same with the reader tied to the writer (`em`).
  practice   own samples only (`contrast`): the first term is the average wake step over the stored strings of Watching, taken once
             before Practice starts (the trace: one table per group, the shape of the writer's). The reader is frozen.
  both       fresh teacher strings and own samples (`cws`): both terms live; the reader follows the writer (tied, U = log G; `cws_sleep`:
             classic Sleep on the same own samples; `cws_frozen`: the reader of the checkpoint).
Controls for where the second term comes from: a twin's samples (`contrast_twin`), samples of the learner's own writer frozen at the
checkpoint (`contrast_stale`), fresh teacher strings (`contrast_teacher`), own samples written 64 batches earlier (`contrast_lag`), and
own samples taken at the states that wrote them instead of the states that are read back (`cws_wrote`). `cws_replay` is `cws` without fresh
teacher strings: the first term re-reads the stored strings of Watching with the current reader. `contrast_ptwin` is `contrast` on the
samples of a twin that itself practices on its own samples at the same time (a foreign source of the same quality at every moment).
`cws_sym` is `cws` with a reader on weights of its own that is never set equal to the writer and never sees a state that wrote: its
table takes the same two-phase step as the writer's (`cws_hebb`: only the Hebb part of it, J_pos - J_neg), and its bias keeps every state
read equally often from own samples. In phase 2 it starts from the Sleep-trained reader of the checkpoint, from blank at U = V (a shared
start; `cws_symi`: independent starts). `cws_sym_replay` is `cws_sym` offline: the first term re-reads the stored strings of Watching.
`cws_sym_ptwin` (phase 2) and `cws_sym_twin` (blank start) are `cws_sym` with the second term read from the samples of a twin, another seed
that runs `cws_sym` on its own samples alongside (rows `...|twin`: the twin itself). `cws_sym_wfrozen` (phase 2) is `cws_sym` with the writer
frozen at the checkpoint: the reader alone takes the step, on teacher strings and on the frozen writer's samples.
Interventions on the top level before Practice (then `contrast`): the reader's table erased (`contrast_rflat`), the writer's table erased
(`contrast_wflat`), the reader's states renamed (`contrast_rperm`).

    python readback_contrast.py arms --ck S --seeds 0 32                      # phase 2 from the checkpoints of judged_wake_sleep.py
    python readback_contrast.py mix --tag B --seeds 0 16                      # blank start, by own share
"""
import argparse
import copy
import json
import os
import pickle
from collections import deque
from multiprocessing import Pool

os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
import numpy as np
from tqdm.auto import tqdm

import __main__
import judged_wake_sleep as J
__main__.Learner, __main__.World = J.Learner, J.World                              # the checkpoints were pickled by judged_wake_sleep.py run as a script

Q, K = J.Q, J.K


def read_stats(L, x, rng):
    """Read x[B] (one pass, a drawn state per group). Per level the mean wake statistics (J[g, k, c, h], m[g, k])."""
    B = len(x); kh, q = L.read(x, rng); child = [x] + kh[:-1]
    return [(np.einsum('bgk,bgch->gkch', q[l], np.eye(L.S[l])[child[l].reshape(B, L.n[l], 3)]) / B, q[l].mean(0)) for l in range(L.D)]


def wrote_stats(L, k, x):
    """The same statistics of an own sample at the states that wrote it (not at the states the reader assigns)."""
    B = len(x); child = [x] + k[:-1]
    return [(np.einsum('bgk,bgch->gkch', np.eye(K)[k[l]], np.eye(L.S[l])[child[l].reshape(B, L.n[l], 3)]) / B, np.eye(K)[k[l]].mean(0)) for l in range(L.D)]


def move(L, pos, neg, lr):
    """The writer moves by lr (pos - neg); each is a wake step in expectation form, J - m G."""
    G = L.tables()
    for l in range(L.D):
        d = np.zeros_like(L.V[l])
        for sign, s in ((1., pos), (-1., neg)):
            if s is not None: d += sign * (s[l][0] - s[l][1][:, :, None, None] * G[l])
        L.V[l] += lr * d; L.balance(l)


def follow(L, pos, neg, lr, hebb=False, eps=0.1, writer=True):
    """Writer and reader move together on separate weights: the reader's table takes the writer's two-phase step (hebb: only its Hebb part,
    J_pos - J_neg) and its bias keeps every state read equally often from own samples (homeostasis; no state that wrote, no copy of V).
    writer=False: the writer stays as it is and the reader alone takes the step."""
    G = L.tables()
    for l in range(L.D):
        dJ = pos[l][0] - neg[l][0]; dm = (pos[l][1] - neg[l][1])[:, :, None, None] * G[l]
        if writer: L.V[l] += lr * (dJ - dm); L.balance(l)
        L.U[l] += lr * (dJ if hebb else dJ - dm); L.bU[l] -= eps * np.log(K * neg[l][1])


def tie(L):
    """The reader becomes the inverse of the writer's tables (symmetric weights; no Sleep, no state that wrote)."""
    for l in range(L.D): L.U[l] = np.log(J.softmax(L.V[l])); L.bU[l][:] = 0.


def as_read(L, x, rng, cls):
    """How strongly the rule of levels 2..D shows in the classes the reader reads from x: (3 share of valid triples - 1) / 2."""
    B = len(x); kh = L.read(x, rng)[0]; out = []
    for l in range(1, L.D):
        c = cls[l - 1][L.gi[l - 1][None], kh[l - 1]].reshape(B, L.n[l], 3)
        out.append(float((3 * (c.sum(2) % Q == 0).mean() - 1) / 2))
    return out


def score(L, xt, kt, rng, agree=False):
    """Population loss, written rules and reading (judged_wake_sleep.score), plus the rules as read from teacher strings and from own samples.
    agree: also how often the state read from an own sample is the state that wrote it, per level (a read-out, never used by a learner)."""
    out = L.score(xt, kt, rng); cls = L.classes()
    for l, (t, o) in enumerate(zip(as_read(L, xt, rng, cls), as_read(L, L.write(rng, len(xt))[1], rng, cls))): out[f'tread{l + 2}'], out[f'oread{l + 2}'] = t, o
    if agree:
        k, x = L.write(rng, len(xt)); kh = L.read(x, rng)[0]
        for l in range(L.D): out[f'agree{l + 1}'] = float((kh[l] == k[l]).mean())
    return out


def tied_copy(L):
    Lt = copy.deepcopy(L); tie(Lt); return Lt


ARMS = ('contrast', 'contrast_twin', 'contrast_stale', 'contrast_teacher', 'contrast_lag', 'cws', 'cws_frozen', 'cws_sleep', 'em', 'teacher', 'cws_wrote', 'cws_replay', 'contrast_ptwin', 'contrast_rflat', 'contrast_wflat', 'contrast_rperm', 'cws_sym', 'cws_hebb', 'cws_sym_replay', 'cws_sym_ptwin', 'cws_sym_wfrozen')


def arm_step(arm, L, w, rng, B, lr, st):
    """One batch of phase 2. Returns (fresh teacher strings used, own or foreign strings used)."""
    if arm == 'teacher':                                    # classic wake-sleep goes on: fresh teacher strings, dreams for the reader
        L.wake(w.sample(rng, B)[1], rng, lr); k, xo = L.write(rng, B); L.sleep(k, xo, lr); return B, B
    if arm == 'em':                                         # teacher strings only, reader tied to the writer: the first term alone
        move(L, read_stats(L, w.sample(rng, B)[1], rng), None, lr); tie(L); return B, 0
    if arm == 'contrast_ptwin':                             # a twin that practices on its own samples; the learner practices on that twin's fresh samples
        L2 = st['src']; move(L2, st['trace2'], read_stats(L2, L2.write(rng, B)[1], rng), lr); move(L, st['trace'], read_stats(L, L2.write(rng, B)[1], rng), lr); return 0, B
    if arm.startswith('contrast'):                          # offline: the stored trace minus the wake step on a string read back by the frozen reader
        if arm == 'contrast_teacher': xo = w.sample(rng, B)[1]
        elif arm in ('contrast_twin', 'contrast_stale'): xo = st['src'].write(rng, B)[1]
        else:
            xo = L.write(rng, B)[1]
            if arm == 'contrast_lag':                       # practice on what was written 64 batches ago (fresh during the first 64 batches)
                st['buf'].append(xo.astype(np.int8)); xo = st['buf'].popleft().astype(np.int64) if len(st['buf']) > st['lag'] else xo
        move(L, st['trace'], read_stats(L, xo, rng), lr); return (B, 0) if arm == 'contrast_teacher' else (0, B)
    if arm in ('cws', 'cws_frozen', 'cws_sleep'):           # both terms live: fresh teacher strings and own samples, read by the same reader
        k, xo = L.write(rng, B); pos = read_stats(L, w.sample(rng, B)[1], rng); move(L, pos, read_stats(L, xo, rng), lr)
        if arm == 'cws': tie(L)
        if arm == 'cws_sleep': L.sleep(k, xo, lr)
        return B, B
    if arm in ('cws_sym', 'cws_hebb', 'cws_sym_wfrozen'):   # as cws, but the reader keeps weights of its own and takes the same local step as the writer (wfrozen: the reader alone moves)
        xo = L.write(rng, B)[1]; pos = read_stats(L, w.sample(rng, B)[1], rng); follow(L, pos, read_stats(L, xo, rng), lr, arm == 'cws_hebb', writer=arm != 'cws_sym_wfrozen'); return B, B
    if arm == 'cws_sym_ptwin':                              # cws_sym with the second term from a twin that itself runs cws_sym on its own samples
        L2 = st['src']; follow(L2, read_stats(L2, w.sample(rng, B)[1], rng), read_stats(L2, L2.write(rng, B)[1], rng), lr)
        follow(L, read_stats(L, w.sample(rng, B)[1], rng), read_stats(L, L2.write(rng, B)[1], rng), lr); return B, B
    if arm == 'cws_sym_replay':                             # cws_sym offline: the teacher strings are the stored ones, read again by the reader as it is now
        xo = L.write(rng, B)[1]; pos = read_stats(L, st['X'][rng.integers(len(st['X']), size=B)].astype(np.int64), rng); follow(L, pos, read_stats(L, xo, rng), lr); return 0, B
    if arm == 'cws_wrote':                                  # control: the second term at the states that wrote the own sample (its mean is zero)
        k, xo = L.write(rng, B); move(L, read_stats(L, w.sample(rng, B)[1], rng), wrote_stats(L, k, xo), lr); tie(L); return B, B
    if arm == 'cws_replay':                                 # as cws, but the teacher strings are the stored ones, read again by the current reader (no fresh teacher strings)
        k, xo = L.write(rng, B); pos = read_stats(L, st['X'][rng.integers(len(st['X']), size=B)].astype(np.int64), rng); move(L, pos, read_stats(L, xo, rng), lr); tie(L); return 0, B
    raise ValueError(arm)


def resumable(path, init):
    if os.path.exists(path):
        with open(path, 'rb') as f: return pickle.load(f)
    return init()


def save(path, state):
    with open(path + '.tmp', 'wb') as f: pickle.dump(state, f)
    os.replace(path + '.tmp', path)


def finish(path, rows):
    with open(path.replace('state_', 'done_').replace('.pkl', '.json'), 'w') as f: json.dump(rows, f)
    if os.path.exists(path): os.remove(path)
    return rows


def done_rows(path):
    p = path.replace('state_', 'done_').replace('.pkl', '.json')
    if os.path.exists(p):
        with open(p) as f: return json.load(f)


def bad(row): return not np.isfinite(row['loss']) or row['loss'] > 50


def phase2(job):
    """One arm from one seed's checkpoint (written by judged_wake_sleep.py watch). The twin of seed s is seed s ^ 1."""
    cfg, seed, arm = job; B, lr = cfg['B'], cfg['lr']; path = os.path.join(cfg['dir'], f"state_{cfg['ck']}{cfg['suffix']}_{arm}_s{seed}.pkl")
    if (rows := done_rows(path)) is not None: return rows
    ckp = lambda s: os.path.join(cfg['ckdir'], f"ckpt_{cfg['ck']}_s{s}.pkl")

    def init():
        with open(ckp(seed), 'rb') as f: ck = pickle.load(f)
        L = ck['L']; rng = np.random.default_rng([seed, 500 + ARMS.index(arm)]); st = dict(L=L, rng=rng, step=0, T=0, O=0, S=0, rows=[])
        if arm == 'contrast_rflat': L.U[-1][:] = 0.; L.bU[-1][:] = 0.                # intervention: the reader's table of the top level erased
        if arm == 'contrast_wflat': L.V[-1][:] = 0.                                   # intervention: the writer's table of the top level erased
        if arm == 'contrast_rperm': p = (np.arange(K) + 4) % K; L.U[-1] = L.U[-1][:, p].copy(); L.bU[-1] = L.bU[-1][:, p].copy()     # intervention: the reader's top-level states renamed
        if arm.startswith('contrast'):                      # the trace: the wake step averaged over the stored strings, read once more by the frozen reader
            X = ck['X'].astype(np.int64); parts = [read_stats(L, X[i:i + B], rng) for i in range(0, len(X) - B + 1, B)]; st['S'] = len(parts) * B
            st['trace'] = [(np.mean([p[l][0] for p in parts], 0), np.mean([p[l][1] for p in parts], 0)) for l in range(L.D)]
        if arm in ('contrast_twin', 'cws_sym_ptwin'):
            with open(ckp(seed ^ 1), 'rb') as f: st['src'] = pickle.load(f)['L']
        if arm == 'contrast_ptwin':
            with open(ckp(seed ^ 1), 'rb') as f: ck2 = pickle.load(f)
            L2 = ck2['L']; X2 = ck2['X'].astype(np.int64); parts = [read_stats(L2, X2[i:i + B], rng) for i in range(0, len(X2) - B + 1, B)]
            st['src'] = L2; st['trace2'] = [(np.mean([p[l][0] for p in parts], 0), np.mean([p[l][1] for p in parts], 0)) for l in range(L.D)]
        if arm == 'contrast_stale': st['src'] = copy.deepcopy(L)
        if arm == 'contrast_lag': st['buf'], st['lag'] = deque(), cfg['lag']
        if arm in ('cws_replay', 'cws_sym_replay'): st['X'], st['S'] = ck['X'], len(ck['X'])
        if arm in ('cws', 'em', 'cws_wrote', 'cws_replay'): tie(L)
        return st

    st = resumable(path, init); L, rng, w = st['L'], st['rng'], st['L'].w
    kt, xt = w.sample(np.random.default_rng(10 ** 6), cfg['n_test']); n = cfg['p2'] // B; ev = J.eval_steps(n)
    row = lambda name, M: dict(seed=seed, arm=name, T=st['T'], O=st['O'], S=st['S'], **score(M, xt, kt, rng, cfg['agree']))
    if st['step'] == 0:
        st['rows'].append(row(arm, L))
        if arm == 'contrast': st['rows'].append(row(arm + '|tied', tied_copy(L)))
    for step in range(st['step'] + 1, n + 1):
        dT, dO = arm_step(arm, L, w, rng, B, lr, st); st['T'] += dT; st['O'] += dO; st['step'] = step
        if step in ev:
            st['rows'].append(row(arm, L))
            if arm == 'cws_sym_ptwin': st['rows'].append(row(arm + '|twin', st['src']))
            if bad(st['rows'][-2 if arm == 'cws_sym_ptwin' else -1]): break                   # diverged: stop here
        if step % cfg['save_every'] == 0: save(path, st)
    if arm.startswith('contrast') or arm == 'cws_frozen': st['rows'].append(row(arm + '|tied', tied_copy(L)))      # the same learner read with the writer's tables
    return finish(path, st['rows'])


MIX_ARMS = ('ws', 'em', 'cws', 'cws_sleep', 'cws_sym', 'cws_hebb', 'cws_symi', 'cws_sym_twin', 'exact')


def mix(job):
    """Blank start, B samples per step, a share f of them own. `ws`: classic wake-sleep (f = 1/2, the own half for Sleep). `em`: teacher
    strings only, reader tied. `cws`: both terms, each a batch mean, reader tied. `cws_sleep`: both terms, reader by classic Sleep.
    `cws_sym`, `cws_hebb`: both terms, the reader on weights of its own with the writer's step, from a shared start U = V (`cws_symi`: independent starts).
    `exact`: teacher strings only, exact posterior (the likelihood gradient). `--N`: the teacher strings are a stored set of N strings, drawn
    once per seed and shared by all arms (drawn from with replacement); `--prior_sd`: a Gaussian prior of that width on every writer logit, so
    that the stored set has a posterior mode (per step the logits shrink by lr / (N sd^2); a reader on weights of its own shrinks with them)."""
    cfg, seed, arm, f = job; lr, Bt = cfg['lr'], cfg['B_mix']; path = os.path.join(cfg['dir'], f"state_{cfg['tag']}{cfg['suffix']}_{arm}_{f}_s{seed}.pkl")
    if (rows := done_rows(path)) is not None: return rows
    w = J.World(cfg['D'], cfg['a']); BO = int(round(f * Bt)); BT = Bt - BO
    X = w.sample(np.random.default_rng([seed, 99]), cfg['N'])[1] if cfg['N'] else None; shrink = lr / (cfg['N'] * cfg['prior_sd'] ** 2) if cfg['N'] and cfg['prior_sd'] else 0.

    def init():
        rng = np.random.default_rng([seed, 700 + MIX_ARMS.index(arm), int(1000 * f)]); L = J.Learner(w, rng, homeo=cfg['homeo'])
        if arm in ('em', 'cws', 'exact'): tie(L)
        if arm in ('cws_sym', 'cws_hebb', 'cws_sym_twin'): L.U = [v.copy() for v in L.V]
        st = dict(L=L, rng=rng, step=0, T=0, O=0, rows=[])
        if arm == 'cws_sym_twin': L2 = J.Learner(w, np.random.default_rng([seed, 700 + MIX_ARMS.index(arm), int(1000 * f), 1]), homeo=cfg['homeo']); L2.U = [v.copy() for v in L2.V]; st['L2'] = L2
        return st

    st = resumable(path, init); L, rng = st['L'], st['rng']; teacher = lambda B: w.sample(rng, B)[1] if X is None else X[rng.integers(len(X), size=B)]
    kt, xt = w.sample(np.random.default_rng(10 ** 6), cfg['n_test']); n = cfg['p_mix'] // Bt; ev = J.eval_steps(n, 40); pi = np.full(K, 1 / K); Xs = None if X is None else X[:4096]
    fit = lambda M: {} if X is None else dict(train=float((J.loglik(Xs, w.G, pi, w.n) - J.loglik(Xs, M.tables(), J.softmax(M.rho), M.n)).mean()))    # the same difference on the stored strings
    for step in range(st['step'] + 1, n + 1):
        if shrink:
            for l in range(L.D):
                L.V[l] *= 1 - shrink
                if arm in ('cws_sym', 'cws_hebb', 'cws_symi', 'cws_sym_twin'): L.U[l] *= 1 - shrink
        if arm == 'ws': L.wake(teacher(BT), rng, lr); k, xo = L.write(rng, BO); L.sleep(k, xo, lr)
        elif arm == 'em': move(L, read_stats(L, teacher(BT), rng), None, lr); tie(L)
        elif arm == 'exact': L.exact(teacher(BT), lr); tie(L)
        elif arm == 'cws_sym_twin':                         # the twin runs cws_sym on its own samples; the learner's second term is read from the twin's samples
            L2 = st['L2']; follow(L2, read_stats(L2, teacher(BT), rng), read_stats(L2, L2.write(rng, BO)[1], rng), lr); follow(L, read_stats(L, teacher(BT), rng), read_stats(L, L2.write(rng, BO)[1], rng), lr)
        elif arm in ('cws_sym', 'cws_hebb', 'cws_symi'): xo = L.write(rng, BO)[1]; pos = read_stats(L, teacher(BT), rng); follow(L, pos, read_stats(L, xo, rng), lr, arm == 'cws_hebb')
        else:
            k, xo = L.write(rng, BO); pos = read_stats(L, teacher(BT), rng); move(L, pos, read_stats(L, xo, rng), lr)
            if arm == 'cws': tie(L)
            else: L.sleep(k, xo, lr)
        st['T'] += BT; st['O'] += BO; st['step'] = step
        if step in ev:
            st['rows'].append(dict(seed=seed, arm=arm, f=f, T=st['T'], O=st['O'], **score(L, xt, kt, rng), **fit(L)))
            if arm == 'cws_sym_twin': st['rows'].append(dict(seed=seed, arm=arm + '|twin', f=f, T=st['T'], O=st['O'], **score(st['L2'], xt, kt, rng)))
            if bad(st['rows'][-2 if arm == 'cws_sym_twin' else -1]): break
        if step % cfg['save_every'] == 0: save(path, st)
    if cfg['N'] or arm == 'exact': np.savez(path.replace('state_', 'final_').replace('.pkl', '.npz'), rho=L.rho, **{f'V{l}': L.V[l] for l in range(L.D)})      # the writer at the end, to compare laws across arms
    return finish(path, st['rows'])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['arms', 'mix'])
    ap.add_argument('--D', type=int, default=3); ap.add_argument('--a', type=float, nargs='+', default=[0.925, 0.95, 0.95]); ap.add_argument('--homeo', type=float, default=0.5)
    ap.add_argument('--B', type=int, default=512); ap.add_argument('--B_mix', type=int, default=1024); ap.add_argument('--lr', type=float, default=3.0); ap.add_argument('--lag', type=int, default=64); ap.add_argument('--N', type=int, default=0); ap.add_argument('--prior_sd', type=float, default=0.); ap.add_argument('--agree', type=int, default=0)
    ap.add_argument('--p2', type=int, default=3_072_000); ap.add_argument('--p_mix', type=int, default=16_384_000); ap.add_argument('--n_test', type=int, default=16384); ap.add_argument('--save_every', type=int, default=2000)
    ap.add_argument('--seeds', type=int, nargs=2, default=[0, 8]); ap.add_argument('--arms', nargs='+', default=None); ap.add_argument('--fracs', type=float, nargs='+', default=[0.125, 0.25, 0.5, 0.75, 0.875])
    ap.add_argument('--ck', default='S'); ap.add_argument('--ckdir', default='/ceph/scratch/jbauer/judged_wake_sleep'); ap.add_argument('--tag', default='B'); ap.add_argument('--suffix', default='')
    ap.add_argument('--procs', type=int, default=24); ap.add_argument('--dir', default='/var/tmp/jbauer/readback_contrast')
    cfg = vars(ap.parse_args()); os.makedirs(cfg['dir'], exist_ok=True); seeds = range(*cfg['seeds'])
    if cfg['cmd'] == 'arms': jobs = [(cfg, s, a) for s in seeds for a in (cfg['arms'] or ARMS)]; fn = phase2; out = f"{cfg['ck']}_arms{cfg['suffix']}.jsonl"
    else:
        arms = cfg['arms'] or ['ws', 'em', 'cws', 'cws_sleep']; jobs = [(cfg, s, a, f) for s in seeds for a in arms for f in ([0.5] if a in ('ws', 'cws_sleep', 'cws_hebb', 'cws_symi', 'cws_sym_twin') else [0.] if a in ('em', 'exact') else cfg['fracs'])]
        fn = mix; out = f"{cfg['tag']}_mix{cfg['suffix']}.jsonl"
    out = os.path.join(cfg['dir'], out)
    with Pool(min(cfg['procs'], len(jobs))) as pool, open(out, 'w') as f:
        f.write(json.dumps(dict(config=cfg)) + '\n')
        for rows in tqdm(pool.imap_unordered(fn, jobs), total=len(jobs), desc=cfg['cmd']):
            for r in rows: f.write(json.dumps(r) + '\n')
            f.flush()
    print(out)


if __name__ == '__main__': main()
