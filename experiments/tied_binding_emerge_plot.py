"""Figure for the emergent-delay tests: (a) binding of level 1 at the end against the canonical correlation that the level above induces
between the two check classes (RHM-like productions, every level at the same rate), (b) median KL over samples at the strong tie for local
practice (level-1 states drawn independently) against full-stack practice and teacher-driven learners, (c) seeds solved.

    MPLBACKEND=Agg python tied_binding_emerge_plot.py --dir /var/tmp/jbauer/tied_binding --out ../tex/figures/tied_binding_emerge
"""
import argparse, json, os
import numpy as np
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(); ap.add_argument('--dir'); ap.add_argument('--out'); a = ap.parse_args()
load = lambda f: json.load(open(os.path.join(a.dir, f)))
def cc(q, m2):
    w = np.exp(2j * np.pi * np.arange(q) / q)
    return max(abs(sum(w[k] ** j for j in range(m2))) / m2 for k in range(1, q))
sweep = [(3, 1, 'local_main.json'), (3, 2, 'rhm_q3m2.json'), (5, 1, 'rhm_q5m1.json'), (5, 2, 'rhm_q5m2.json'), (5, 3, 'rhm_q5m3.json'), (5, 4, 'rhm_q5m4.json'),
         (5, 5, 'rhm_q5free.json')]
ARMS = {'practice (sleep + verdict)': ('C3', 'practice (full stack)'), 'watching, exact posterior': ('0.45', 'watching, ideal reader'),
        'classic wake-sleep': ('C0', 'classic wake-sleep'), 'watching (teacher only)': ('k', 'watching'), 'twin samples (credit by reading)': ('C1', "a twin's samples")}
fig, ax = plt.subplots(1, 3, figsize=(18, 5), layout='constrained')
for arm, (c, lab) in ARMS.items():
    for q, mk in ((3, 'o'), (5, 's')):
        pts = []
        for qq, m2, f in sweep:
            if qq != q or not os.path.exists(os.path.join(a.dir, f)): continue
            rs = [r for r in load(f) if r['arm'] == arm]
            if rs: pts.append((cc(q, m2), np.median([r['curve'][-1]['bind'] for r in rs])))
        if pts:
            x, y = zip(*sorted(pts))
            ax[0].plot(x, y, mk + '-', color=c, label=f'{lab}, q = {q}' if q == 3 else None, alpha=1 if q == 3 else .6)
ax[0].set(xlabel='canonical correlation of the two check classes (level above)', ylabel='binding of level 1 at the end (median)',
          title='(a) productions of the level above; every level at one rate')
ax[0].legend(fontsize='small'); ax[0].text(.02, .03, 'circles q = 3, squares q = 5', transform=ax[0].transAxes, fontsize='small')

lm = load('local_main.json')
STY = {'watching (teacher only)': ('k', '-'), 'watching, exact posterior': ('0.45', '-'), 'watching + inhibition (c 3)': ('0.45', '--'),
       'classic wake-sleep': ('C0', '-'), 'practice (sleep + verdict)': ('C3', '--'), 'local sleep only (level 1 drawn independently)': ('C9', '-'),
       'local practice (level 1 drawn independently)': ('C3', '-'), 'local practice on twin samples': ('C1', ':'), 'local practice, strict credit': ('C3', ':'),
       'local practice on equal-validity foreign': ('C4', ':')}
for arm, (c, ls) in STY.items():
    rs = [r for r in lm if r['arm'] == arm and r['world'] == 'tied']
    if not rs: continue
    x = np.array([p['samples'] for p in rs[0]['curve']])
    ax[1].plot(x[1:], np.median([[max(p['kl'], 1e-3) for p in r['curve']] for r in rs], 0)[1:], color=c, ls=ls,
               label=arm.replace(' (level 1 drawn independently)', '').replace(' (c 3)', '').replace('(sleep + verdict)', '(full stack)'))
ax[1].axhline(np.log(3), color='0.8', ls='--', lw=1)
ax[1].set(xscale='log', yscale='log', xlabel='samples', ylabel='median KL, nats', title='(b) strong tie, every level at one rate'); ax[1].legend(fontsize='small')

arms = [k for k in STY if any(r['arm'] == k for r in lm)]
yy = np.arange(len(arms))
for j, (world, col) in enumerate((('tied', 'C3'), ('free', '0.6'))):
    ax[2].barh(yy - .2 + .4 * j, [sum(r['curve'][-1]['kl'] < .1 for r in lm if r['arm'] == k and r['world'] == world) for k in arms], .4, color=col,
               label='level above (tied)' if world == 'tied' else 'no level above (free)')
ax[2].set_yticks(yy); ax[2].set_yticklabels([k.replace(' (level 1 drawn independently)', '').replace(' (c 3)', '').replace('(sleep + verdict)', '(full stack)') for k in arms], fontsize='small')
ax[2].invert_yaxis(); ax[2].set(xlabel=f"worlds solved of {sum(1 for r in lm if r['arm'] == arms[0] and r['world'] == 'tied')}", title='(c) strong tie, every level at one rate'); ax[2].legend(fontsize='small')
fig.savefig(a.out + '.png', dpi=150, facecolor='white'); fig.savefig(a.out + '.svg')
print(a.out + '.png')
