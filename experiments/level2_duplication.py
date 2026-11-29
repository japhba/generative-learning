"""Level 2 on its own: two winner-take-all groups (3 states each) learn by Hebbian watching from level-1 states that are already bound (the
teacher's triple index per check, world m = (1, 3): two pairs of checks, each pair sharing one class, the pairs independent). Do the two groups
take different pairs? Arms: both groups read the same stream of strings (as in the network), each group its own independent stream, or pair 2 untied (its triples
drawn independently: one cause only).

    python level2_duplication.py
"""
import itertools, json
from multiprocessing import Pool
import numpy as np
from tied_binding import FLOOR, sm, hebb
from tied_binding3 import World, nmi


def lift(P):
    return np.log(P + FLOOR) - np.log(P.mean(1, keepdims=True) + FLOOR)


def practice_run(args):
    """level 2 alone with practice: half the steps watch teacher level-1 states; the other half draw both groups' states uniformly, write
    level-1 states (lift combination of both groups) and judge each pair (both checks of a pair carry the same class); the writer learns from
    samples both pair judges pass, the reader sleeps on all of them."""
    arm, seed, n = args
    rng = np.random.default_rng([seed, 11])
    w = World(3, 3, [1, 3])
    n0 = np.random.default_rng([seed, 1]).normal(size=(2, 3, 4, 9))
    R, G = sm(.1 * n0), sm(.1 * n0)
    cls = np.arange(9) // 3 - np.arange(9) % 3                                                  # class of triple index a*3+b: (a - b) mod 3
    cls %= 3
    for t in range(n // 64):
        if t % 2 == 0 or arm in ('watching', 'watching, exact posterior'):
            x = w.teacher(rng, 64)
            k1 = x[:, w.checks[:, 0]] * 3 + x[:, w.checks[:, 1]]
            if arm == 'watching, exact posterior':                                                  # the writer's posterior over both groups' states
                lg = lift(G); lp = lg[0][:, None] + lg[1][None]                                     # [3, 3, 4, 9]
                lp = lp - np.log(np.exp(lp).sum(-1, keepdims=True))
                lj = sum(lp[:, :, c, k1[:, c]] for c in range(4)).reshape(9, -1).T                 # [n, 9]
                j = (lj + rng.gumbel(size=lj.shape)).argmax(1); k2 = np.stack([j // 3, j % 3], 1)
            else:
                u = np.stack([sum(np.log(R[g] + FLOOR)[:, c, k1[:, c]] for c in range(4)).T for g in range(2)], 1)
                k2 = (u + rng.gumbel(size=u.shape)).argmax(-1)
            R, G = hebb(R, k2, k1, .003), hebb(G, k2, k1, .003)
        else:
            k2 = rng.integers(3, size=(64, 2))
            lg = lift(G); logit = lg[0, k2[:, 0]] + lg[1, k2[:, 1]]                             # [n, 4, 9]
            k1 = (logit + rng.gumbel(size=logit.shape)).argmax(-1)
            c = cls[k1]; V = (c[:, 0] == c[:, 1]) & (c[:, 2] == c[:, 3])
            if 'sleep' in arm or arm == 'practice': R = hebb(R, k2, k1, .003)
            if ('judge' in arm or arm == 'practice') and V.any(): G = hebb(G, k2[V], k1[V], .003)
    x, v = w.teacher(rng, 4000, nodes=True)
    k1 = x[:, w.checks[:, 0]] * 3 + x[:, w.checks[:, 1]]
    if arm == 'watching, exact posterior':                                                       # read with the writer's posterior (most probable joint state)
        lg = lift(G); lp = lg[0][:, None] + lg[1][None]; lp = lp - np.log(np.exp(lp).sum(-1, keepdims=True))
        j = sum(lp[:, :, c, k1[:, c]] for c in range(4)).reshape(9, -1).argmax(0); kk = [j // 3, j % 3]
    else:
        kk = [sum(np.log(R[g] + FLOOR)[:, c, k1[:, c]] for c in range(4)).argmax(0) for g in range(2)]
    M = np.array([[nmi(kk[g], v[2][:, j], 3, 3) for j in range(2)] for g in range(2)])
    best = max(M[0, 0] + M[1, 1], M[0, 1] + M[1, 0]) / 2
    return dict(arm=arm, seed=seed, M=M.tolist(), distinct=bool(best > .9))


def run(args):
    a, shared, seed, n = args[:4]
    untied2 = len(args) > 4 and args[4]                                                         # pair 2 untied: its triples drawn independently
    rng = np.random.default_rng([seed, 11])
    w = World(3, 3, [1, 3])
    R = sm(a * np.random.default_rng([seed, 1]).normal(size=(2, 3, 4, 9)))
    for t in range(n // 64):
        xs = [w.teacher(rng, 64)] * 2 if shared else [w.teacher(rng, 64) for _ in range(2)]
        for g in range(2):
            k1 = xs[g][:, w.checks[:, 0]] * 3 + xs[g][:, w.checks[:, 1]]                       # bound level 1: triple index per check
            if untied2: k1 = k1.copy(); k1[:, 2:] = rng.integers(9, size=(len(k1), 2))
            u = sum(np.log(R[g] + FLOOR)[:, c, k1[:, c]] for c in range(4)).T                   # [n, 3]
            s = (u + rng.gumbel(size=u.shape)).argmax(1)
            R[g:g + 1] = hebb(R[g:g + 1], s[:, None], k1, .003)
    x, v = w.teacher(rng, 4000, nodes=True)
    k1 = x[:, w.checks[:, 0]] * 3 + x[:, w.checks[:, 1]]
    M = np.zeros((2, 2))
    for g in range(2):
        u = sum(np.log(R[g] + FLOOR)[:, c, k1[:, c]] for c in range(4)).T
        s = u.argmax(1)
        M[g] = [nmi(s, v[2][:, j], 3, 3) for j in range(2)]
    best = max(M[0, 0] + M[1, 1], M[0, 1] + M[1, 0]) / 2
    return dict(a=a, shared=shared, untied2=untied2, seed=seed, M=M.tolist(), distinct=bool(best > .9), same=bool((M.argmax(1)[0] == M.argmax(1)[1]) and M.max(1).min() > .9))


if __name__ == '__main__':
    with Pool(30) as p: pr = p.map(practice_run, [(arm, s, 800000) for arm in ('watching', 'watching, exact posterior', 'practice', 'sleep only', 'judge only') for s in range(48)])
    json.dump(pr, open('/var/tmp/jbauer/tied_binding3/level2_practice.json', 'w'))
    for arm in ('watching', 'watching, exact posterior', 'practice', 'sleep only', 'judge only'):
        rs = [r for r in pr if r['arm'] == arm]
        print(f"level 2 alone, {arm:26s}: both pairs read by distinct groups {sum(r['distinct'] for r in rs):2d}/{len(rs)}  median best MI {np.median([max(map(max, r['M'])) for r in rs]):.2f}  median worse group {np.median([min(map(max, r['M'])) for r in rs]):.2f}")
    import sys; sys.exit()
    jobs = [(a, sh, s, 400000) for a in (.1, 1., 3.) for sh in (True, False) for s in range(48)] + [(a, True, s, 400000, True) for a in (.1, 1., 3.) for s in range(48)]
    with Pool(30) as p: res = p.map(run, jobs)
    json.dump(res, open('/var/tmp/jbauer/tied_binding3/level2_duplication.json', 'w'))
    for a in (.1, 1., 3.):
        for sh, un in ((True, False), (False, False), (True, True)):
            rs = [r for r in res if r['a'] == a and r['shared'] == sh and r['untied2'] == un]
            print(f"a {a:4.1f}  {'pair 2 untied' if un else 'same stream' if sh else 'own streams'}:  distinct pairs {sum(r['distinct'] for r in rs):2d}/{len(rs)}  "
                  f"same pair {sum(r['same'] for r in rs):2d}/{len(rs)}  median best MI {np.median([max(map(max, r['M'])) for r in rs]):.2f}")
