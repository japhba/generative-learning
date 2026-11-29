"""Summary of three-level runs: solved counts, end metrics, and when each level comes in (first eval at which level-1 binding / level-l
reading of the tree's nodes reaches a threshold), median over seeds that reach it.

    python tied_binding3_summary.py /nfs/gatsbystor/jbauer/generative-learning/results/practice_identity/three_levels/q3L3_*.json
"""
import json, sys
import numpy as np

TH = .9
res = [r for f in sys.argv[1:] for r in json.load(open(f))]
worlds = list(dict.fromkeys(r['world'] for r in res)); arms = list(dict.fromkeys(r['arm'] for r in res))


def onset(curve, key):
    for p in curve:
        if p.get(key, 0) >= TH: return p['samples']
    return None


for wl in worlds:
    print(f'\nworld m = {wl} (slow {res[0]["slow"]})')
    for arm in arms:
        rs = [r for r in res if r['arm'] == arm and r['world'] == wl]
        if not rs: continue
        e = [r['curve'][-1] for r in rs]
        med = lambda k: np.median([x[k] for x in e])
        keys = ['bind'] + [k for k in e[0] if k.startswith('deep')]
        on = []
        for k in keys:
            t = [onset(r['curve'], k) for r in rs]; t = [v for v in t if v is not None]
            on.append(f"{k} {len(t):2d}/{len(rs)} @{np.median(t) / 1e3:6.0f}k" if t else f"{k}  0/{len(rs)}        ")
        ties = ' '.join(f"{k} {med(k):.2f}" for k in e[0] if k.startswith('tie'))
        print(f"  {arm[:46]:46s} solved {sum(x['kl'] < .1 for x in e):2d}/{len(e)}  KL {med('kl'):5.2f}  valid {med('valid'):.2f}  bind {med('bind'):.2f}  {ties}  | "
              + '  '.join(on))
