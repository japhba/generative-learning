"""A learner whose top code is smaller than the world's set of top-level rules (README validation section, 12 Dec 2026; protocol:
READBACK_CONTRAST_PROTOCOL.md, twenty-second addition). World and learner of judged_wake_sleep.py; the root group has k_top <= 9 states,
every other group keeps 9. Passed strings as positives as in verified_positives.py: a wake step, weight 1, on strings that pass the token
verdict, credited at the states the learner's own one-pass reader draws (levels 2 and 3), then Sleep on own samples.

With `--labeled` (k_top 3) a problem comes with every string: the class of the root (3 problems), and the root has one state per
problem. The root state is then given, not read: for a teacher string it is the class of its root, for an own sample the problem it was
written for; the verdict also asks that the string shows the class of its problem.

  watch   classic wake-sleep on fresh teacher strings from a blank start; checkpoint `W`
  train   arms from a checkpoint; `acc_own` also writes checkpoints `M100`, `M300` (after that many steps) and `P` (at the end).
          Foreign sources: `acc_twin` (a twin frozen at the same checkpoint), `acc_twin_P` (a twin frozen at its `P`: it has practiced),
          `acc_clean`, `acc_teacher`, `acc_teacher_self` (teacher strings that pass the verdict and the learner's own check).
          `acc_own_mix:a` (learner with problems): of 2 n_use strings per step a share a are passed own samples, as many for every
          problem, and the rest teacher strings in a classic wake step; no homeostasis during practice
          `acc_own_mem`, `acc_own_mem2`: own samples under a verdict the learner has learned, in place of the token verdict: a string
          passes if the triple of child states of every group, as the reader reads it, is one the learner has read in teacher strings
          at the checkpoint more often than a uniform draw would give (`mem2`: at least half as often as its table's most frequent
          triple); no homeostasis during practice
          `--top_only`: passed strings are credited at the top level only (twenty-ninth addition); `--save_end`: store the end state
          of every arm as checkpoint `E_<arm>` (for dialect_surface.py). `acc_own` overwrites `M100`, `M300` and `P`: give a run with
          other settings a `--ckdir` of its own, with copies of the `W` checkpoints
  cross   a learner and its twin (seed ^ 1) at the same checkpoint: the own check and the best of P candidates on own strings, the twin's
          and the world's
"""
import argparse
import copy
import json
import os
import pickle
from multiprocessing import Pool

import numpy as np
from tqdm.auto import tqdm

import judged_wake_sleep as J
import verified_positives as VP
Q, K = J.Q, J.K
softmax = J.softmax
ARMS = ('acc_own', 'acc_twin', 'acc_clean', 'acc_teacher', 'watch', 'acc_own_free', 'acc_self2', 'acc_twin_P', 'acc_teacher_self', 'acc_own_mix', 'acc_own_mem', 'acc_own_mem2')
CODE = np.array([(a, (a - s) % Q, (a + s) % Q) for a in range(Q) for s in range(Q)])            # the 9 valid class triples, index 3 a + s


class Small(J.Learner):
    """The learner of judged_wake_sleep.py with k_top states in the root group (the others are switched off in prior and reader)."""
    def __init__(self, w, rng, k_top, sigma=0.3, homeo=0.5):
        super().__init__(w, rng, sigma, homeo); self.k_top = k_top
        self.rho[k_top:] = -np.inf; self.bU[-1][:, k_top:] = -np.inf

    def balance(self, l):
        """As in the parent class; a child's use is averaged over the root states that exist."""
        if not self.homeo: return
        P = softmax(self.V[l]); use = (P[:, :self.k_top] if l == self.D - 1 else P).mean(1)
        self.V[l] -= self.homeo * np.log(use * self.S[l])[:, None]

    def top_table(self):
        """The root's probability of every valid triple of child classes, [k_top, 9] (index 3 a + s)."""
        cls = self.classes()[-2].reshape(3, K); P = softmax(self.V[-1])[0, :self.k_top]          # [k, c, h]
        pc = np.stack([(P * (cls[None] == j)).sum(-1) for j in range(Q)], -1)                   # [k, c, class]
        return pc[:, 0, CODE[:, 0]] * pc[:, 1, CODE[:, 1]] * pc[:, 2, CODE[:, 2]]

    def top(self):
        """Read-outs of the root's table over the classes of its three children."""
        pw = self.top_table()
        share = pw.max(1) / pw.sum(1); form = pw.argmax(1); kept = np.unique(form[share > 0.6])
        return dict(top_valid=float(pw.sum(1).mean()), top_share=float(np.median(share)), top_committed=int((share > 0.6).sum()), top_forms=int(len(kept)),
                    top_classes=int(len(np.unique(kept % Q))), forms=[int(f) for f in form], shares=[float(s) for s in share])


def root_form(x, D):
    """The top-level rule a string shows, from its tokens: index 3 a + s of the classes of the root's children (-1 if they are no valid triple)."""
    let = x
    for _ in range(D - 1): t = let.reshape(len(x), -1, 3); let = (t[..., 0] - t[..., 1]) % Q
    return np.where(let.sum(1) % Q == 0, let[:, 0] * Q + (let[:, 0] - let[:, 1]) % Q, -1)


def tag(cfg): return f"k{cfg['k_top']}{'c' if cfg['labeled'] else ''}"


def ckpt(cfg, seed, which): return os.path.join(cfg['ckdir'], f"{tag(cfg)}_{which}_s{seed}.pkl")


def shown_class(x, D): return root_form(x, D) % Q                                               # the class of the root a string shows (where its top is valid)


def credit(L, x, lab, rng, lr, levels):
    """A wake step on strings x at the states the reader draws; with a problem per string (lab), the root state is the problem."""
    kh, _ = L.read(x, rng)
    if lab is not None: kh[-1] = lab[:, None]
    child = [x] + kh[:-1]
    for l in levels: L._writer_step(l, kh[l], child[l], np.ones(kh[l].shape), lr)


def agree(L, x, lab, rng):
    """The second own check of verified_positives.py (read with the most probable states: is x what the writer's most probable choices
    write from that reading?); with a problem per string the root state is the problem."""
    if lab is None: return VP.agree(L, x, rng)
    Ls = copy.copy(L); Ls.sharp = (50.,) * L.D; kh, _ = Ls.read(x, rng); kh[-1] = lab[:, None]; cls = L.classes(); B = len(x); child = [x] + kh[:-1]; ok = []
    for l in range(L.D):
        ch = child[l].reshape(B, L.n[l], 3); m = L.V[l].argmax(-1)[L.gi[l][None], kh[l]]
        if l: cc = cls[l - 1].reshape(1, L.n[l], 3, K); ch, m = np.take_along_axis(cc, ch[..., None], 3)[..., 0], np.take_along_axis(cc, m[..., None], 3)[..., 0]
        ok.append((ch == m).all(2))
    return np.concatenate(ok, 1).all(1)


def triples(L, x, rng):
    """For every group the triple of its children's states as the reader reads them with its most probable states (the three tokens at
    level 1), as one index per group: a list over levels of [B, n_l]."""
    Ls = copy.copy(L); Ls.sharp = (50.,) * L.D; kh, _ = Ls.read(x, rng); child = [x] + kh[:-1]; out = []
    for l in range(L.D):
        S = Q if l == 0 else K; t = child[l].reshape(len(x), L.n[l], 3); out.append((t[..., 0] * S + t[..., 1]) * S + t[..., 2])
    return out


def memory(L, w, rng, lab, half=False, n=200_000, chunk=8192):
    """What the learner has read in teacher strings: M[l][table, group, triple] is True if the group's triple of child states was read more
    often than a uniform draw of triples would give (half: at least half as often as the most frequent triple of its table). One table per
    level, at the root one per problem when problems are given."""
    cnt = [np.zeros((L.k_top if lab and l == L.D - 1 else 1, L.n[l], (Q if l == 0 else K) ** 3)) for l in range(L.D)]
    for _ in range(n // chunk):
        k, x = w.sample(rng, chunk); q = J.S_OF[k[-1][:, 0]]
        for l, idx in enumerate(triples(L, x, rng)):
            for j in range(len(cnt[l])):
                for g in range(L.n[l]): cnt[l][j, g] += np.bincount(idx[q == j, g] if len(cnt[l]) > 1 else idx[:, g], minlength=cnt[l].shape[-1])
    return [c >= c.max(-1, keepdims=True) / 2 if half else c / c.sum(-1, keepdims=True) > 1 / c.shape[-1] for c in cnt]


def known(L, M, x, q, rng, chunk=8192):
    """The verdict from memory: the triple of every group is one the learner has read in teacher strings (at the root: for the problem q)."""
    if len(x) > chunk: return np.concatenate([known(L, M, x[i:i + chunk], q[i:i + chunk], rng) for i in range(0, len(x), chunk)])
    ok = np.ones(len(x), bool)
    for l, idx in enumerate(triples(L, x, rng)): ok &= M[l][(q if len(M[l]) > 1 else np.zeros(len(x), int))[:, None], np.arange(L.n[l])[None], idx].all(1)
    return ok


def memory_stats(L, M, w, clean, rng, lab, n=65536):
    """The verdict from memory against the token verdict (with the class of the problem, where problems are given) on own samples, teacher
    strings and noise-free world strings; known triples per table at every level."""
    out = {f'mem_n{l + 1}': float(M[l].sum(-1).mean()) for l in range(L.D)}
    for name, (k, x) in (('own', L.write(rng, n)), ('tea', w.sample(rng, n)), ('clean', clean.sample(rng, n))):
        q = k[-1][:, 0] if name == 'own' else J.S_OF[k[-1][:, 0]]; tv = VP.passes(x, L.D) & ((shown_class(x, L.D) == q) if lab else True); mv = known(L, M, x, q, rng)
        out.update({f'mem_pass_{name}': float(mv.mean()), f'tok_pass_{name}': float(tv.mean()), f'mem_prec_{name}': float(tv[mv].mean()) if mv.any() else None, f'mem_rec_{name}': float(mv[tv].mean()) if tv.any() else None})
    return out


def solved(L, rng, n=65536):
    """Labeled learner: how often a sample written for a problem passes every check and shows the class of its problem."""
    k, x = L.write(rng, n); q = k[-1][:, 0]; ok = VP.passes(x, L.D) & (shown_class(x, L.D) == q); per = [float(ok[q == j].mean()) for j in range(L.k_top)]
    P = L.top_table(); right = [float(P[j, [3 * a + j for a in range(Q)]].sum()) for j in range(L.k_top)]      # the root's mass on triples of the problem's class
    return dict(solve=float(ok.mean()), solve_min=min(per), top_right=float(np.mean(right)))


def load(cfg, seed, which):
    with open(ckpt(cfg, seed, which), 'rb') as f: return pickle.load(f)


def save(cfg, seed, which, L):
    with open(ckpt(cfg, seed, which), 'wb') as f: pickle.dump(L, f)


def row_of(L, xt, kt, rng, labeled=False): return dict(**L.score(xt, kt, rng), **VP.own_stats(L, rng), **{k: v for k, v in L.top().items() if k not in ('forms', 'shares')}, **(solved(L, rng) if labeled else {}))


def watch(job):
    cfg, seed = job; rng = np.random.default_rng([seed, 0]); w = J.World(cfg['D'], cfg['a']); B = cfg['B']
    kt, xt = w.sample(np.random.default_rng(10 ** 6), cfg['n_test']); L = Small(w, rng, cfg['k_top'], homeo=cfg['homeo'])
    n = cfg['p1'] // B; ev = J.eval_steps(n, 30); rows = []; lab = cfg['labeled']
    for step in range(1, n + 1):
        k, x = w.sample(rng, B); credit(L, x, J.S_OF[k[-1][:, 0]] if lab else None, rng, cfg['lr'], range(L.D)); k, xo = L.write(rng, B); L.sleep(k, xo, cfg['lr'])
        if step in ev: rows.append(dict(seed=seed, k_top=cfg['k_top'], arm='watching', T=step * B, **row_of(L, xt, kt, rng, lab)))
    save(cfg, seed, 'W', L); return rows


def train(job):
    """One arm from one seed's checkpoint. Rows by accepted strings (A), drawn strings (G) and fresh teacher strings (T)."""
    cfg, seed, name = job; arm, share = (name.split(':')[0], float(name.split(':')[1])) if ':' in name else (name, None)
    L = load(cfg, seed, cfg['ck']); w, D = L.w, L.D; rng = np.random.default_rng([seed, 900 + ARMS.index(arm)] + ([int(1000 * share)] if share is not None else [])); n, lr = cfg['n_use'], cfg['lr']
    kt, xt = w.sample(np.random.default_rng(10 ** 6), cfg['n_test']); clean = J.World(D, [1.] * D); twin = load(cfg, seed ^ 1, 'P' if arm == 'acc_twin_P' else cfg['ck']) if arm in ('acc_twin', 'acc_twin_P') else None; lab = cfg['labeled']
    if arm in ('acc_own_free', 'acc_own_mix', 'acc_own_mem', 'acc_own_mem2'): L.homeo = 0.      # no homeostasis during practice
    M = memory(L, w, np.random.default_rng([seed, 990]), lab, half=arm == 'acc_own_mem2') if arm in ('acc_own_mem', 'acc_own_mem2') else None  # the learner's memory of the triples it has read in teacher strings, fixed at the checkpoint
    if arm == 'acc_own_mix': assert lab, 'the mixed arm is for the learner with problems'; n_tea = round((1 - share) * 2 * n); n_own = Q * ((2 * n - n_tea) // Q)
    own = lambda m: (lambda k, x: (x, k[-1][:, 0]))(*L.write(rng, m)); world = lambda W: lambda m: (lambda k, x: (x, J.S_OF[k[-1][:, 0]]))(*W.sample(rng, m))      # strings and their problems
    tw = lambda m: (lambda k, x: (x, k[-1][:, 0]))(*twin.write(rng, m))
    source = dict(acc_own=own, acc_own_free=own, acc_self2=own, acc_own_mix=own, acc_own_mem=own, acc_own_mem2=own, acc_twin=tw, acc_twin_P=tw, acc_clean=world(clean), acc_teacher=world(w), acc_teacher_self=world(w)).get(arm)
    verdict = (lambda x, q: VP.passes(x, D) & (shown_class(x, D) == q)) if lab else (lambda x, q: VP.passes(x, D))
    accept = (lambda x, q: known(L, M, x, q, rng)) if M is not None else (lambda x, q: VP.agree(L, x, rng)) if arm == 'acc_self2' else (lambda x, q: verdict(x, q) & agree(L, x, q if lab else None, rng)) if arm == 'acc_teacher_self' else verdict
    chunk = n if arm == 'acc_clean' else cfg['chunk']; A = T = G = 0; ev = J.eval_steps(cfg['steps'])
    row = lambda: dict(seed=seed, k_top=cfg['k_top'], ck=cfg['ck'], arm=name, A=A, T=T, G=G, **row_of(L, xt, kt, rng, lab), **(memory_stats(L, M, w, clean, rng, lab) if M is not None else {})); rows = [row()]
    for step in range(1, cfg['steps'] + 1):
        if arm == 'watch': k, x = w.sample(rng, n); credit(L, x, J.S_OF[k[-1][:, 0]] if lab else None, rng, lr, range(D)); T += n      # classic wake-sleep goes on
        elif arm == 'acc_own_mix':
            xs, qs, got, drawn = [[] for _ in range(Q)], [[] for _ in range(Q)], np.zeros(Q, int), 0
            while n_own and got.min() < n_own // Q and drawn < chunk * 16 * cfg['max_chunks']:
                x, q = source(chunk); drawn += chunk; ok = accept(x, q)
                for j in range(Q): xs[j].append(x[ok & (q == j)]); qs[j].append(q[ok & (q == j)]); got[j] += (ok & (q == j)).sum()
            if n_own:
                x, q = np.concatenate([np.concatenate(v)[:n_own // Q] for v in xs]), np.concatenate([np.concatenate(v)[:n_own // Q] for v in qs]); A += len(x); G += drawn
                if len(x): credit(L, x, q, rng, lr * len(x) / n, range(1, D))
            if n_tea: k, x = w.sample(rng, n_tea); credit(L, x, J.S_OF[k[-1][:, 0]], rng, lr * n_tea / n, range(D)); T += n_tea
        else:
            xs, qs, got, drawn = [], [], 0, 0
            while got < n and drawn < chunk * cfg['max_chunks']:
                x, q = source(chunk); drawn += chunk; ok = accept(x, q); xs.append(x[ok]); qs.append(q[ok]); got += ok.sum()
            x, q = np.concatenate(xs)[:n], np.concatenate(qs)[:n]; A += len(x); G += drawn
            if len(x): credit(L, x, q if lab else None, rng, lr * len(x) / n, [D - 1] if cfg['top_only'] else range(1, D))    # credit where the learner reads the string
        k, xo = L.write(rng, n); L.sleep(k, xo, lr)                                             # the reader follows the writer
        if step in ev: rows.append(row())
        if arm == 'acc_own' and cfg['ck'] == 'W' and step in (100, 300): save(cfg, seed, f'M{step}', L)
    if arm == 'acc_own' and cfg['ck'] == 'W': save(cfg, seed, 'P', L)
    if cfg['save_end']: save(cfg, seed, f"E_{name.replace(':', '_')}", L)                         # the end state of any arm, for dialect_surface.py
    rows[-1].update({k: v for k, v in L.top().items() if k in ('forms', 'shares')}); return rows                # which rule each root state ends on


def cross(job):
    """A learner and its twin at the same checkpoint: what the learner's own check and its score make of own strings, the twin's and the world's."""
    cfg, seed = job; L, Tw = load(cfg, seed, cfg['ck']), load(cfg, seed ^ 1, cfg['ck']); w, D = L.w, L.D; rng = np.random.default_rng([seed, 950]); N, M = cfg['n_own'], cfg['trials']
    clean = J.World(D, [1.] * D); tl, tt = L.top(), Tw.top(); mine = np.unique(np.array(tl['forms'])[np.array(tl['shares']) > 0.6]); theirs = np.unique(np.array(tt['forms'])[np.array(tt['shares']) > 0.6])
    assert not cfg['labeled'], 'cross is for the learner without problems'
    out = dict(seed=seed, k_top=cfg['k_top'], ck=cfg['ck'], forms=len(mine), forms_twin=len(theirs), shared=int(len(np.intersect1d(mine, theirs))))
    for name, x in (('own', L.write(rng, N)[1]), ('twin', Tw.write(rng, N)[1]), ('world', clean.sample(rng, N)[1]), ('teacher', w.sample(rng, N)[1])):
        p, ok = VP.passes(x, D), VP.agree(L, x, rng); inside = np.isin(root_form(x, D), mine)
        out.update({f'pass_{name}': float(p.mean()), f'acc_{name}': float(ok[p].mean()), f'in_{name}': float(inside[p].mean()), f'acc_in_{name}': float(ok[p & inside].mean()) if (p & inside).any() else None,
                    f'acc_out_{name}': float(ok[p & ~inside].mean()) if (p & ~inside).any() else None, f'prec_{name}': float(p[ok].mean()) if ok.any() else None})
    for name, f in (('own', lambda m: L.write(rng, m)[1]), ('twin', lambda m: Tw.write(rng, m)[1])):       # practice in context: the best of P candidates by the learner's score
        x = f(M * VP.PS[-1]); p = VP.passes(x, D).reshape(M, -1); sc = VP.check(L, x, rng)[2].reshape(M, -1)
        out.update({f'best_{name}_P{P}': float(p[np.arange(M), sc[:, :P].argmax(1)].mean()) for P in VP.PS})
    return [out]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['watch', 'train', 'cross'])
    ap.add_argument('--k_top', type=int, default=6); ap.add_argument('--labeled', action='store_true'); ap.add_argument('--ck', default='W'); ap.add_argument('--ckdir', default='/ceph/scratch/jbauer/dialect_positives'); ap.add_argument('--dir', default='/var/tmp/jbauer/dialect_positives')
    ap.add_argument('--D', type=int, default=3); ap.add_argument('--a', type=float, nargs='+', default=[0.925, 0.95, 0.95]); ap.add_argument('--B', type=int, default=512); ap.add_argument('--lr', type=float, default=3.0); ap.add_argument('--homeo', type=float, default=0.5)
    ap.add_argument('--p1', type=int, default=10_240_000); ap.add_argument('--seeds', type=int, nargs=2, default=[0, 16]); ap.add_argument('--arms', nargs='+', default=['acc_own', 'acc_twin', 'acc_clean', 'acc_teacher']); ap.add_argument('--procs', type=int, default=16); ap.add_argument('--suffix', default='')
    ap.add_argument('--n_test', type=int, default=16384); ap.add_argument('--n_own', type=int, default=8192); ap.add_argument('--trials', type=int, default=512)
    ap.add_argument('--steps', type=int, default=3000); ap.add_argument('--n_use', type=int, default=256); ap.add_argument('--chunk', type=int, default=4096); ap.add_argument('--max_chunks', type=int, default=16); ap.add_argument('--save_end', action='store_true'); ap.add_argument('--top_only', action='store_true')
    cfg = vars(ap.parse_args()); os.makedirs(cfg['dir'], exist_ok=True); os.makedirs(cfg['ckdir'], exist_ok=True); seeds = range(*cfg['seeds'])
    jobs, fn = dict(watch=([(cfg, s) for s in seeds], watch), train=([(cfg, s, a) for a in cfg['arms'] for s in seeds], train), cross=([(cfg, s) for s in seeds], cross))[cfg['cmd']]
    assert not cfg['labeled'] or cfg['k_top'] == Q, 'a labeled learner has one root state per problem'
    path = os.path.join(cfg['dir'], f"{tag(cfg)}_{cfg['ck']}_{cfg['cmd']}{cfg['suffix']}.jsonl")
    with Pool(min(cfg['procs'], len(jobs))) as pool, open(path, 'w') as f:
        for rows in tqdm(pool.imap_unordered(fn, jobs), total=len(jobs), desc=cfg['cmd']):
            for r in rows: f.write(json.dumps(r) + '\n')
            f.flush()
    print(path)


if __name__ == '__main__': main()
