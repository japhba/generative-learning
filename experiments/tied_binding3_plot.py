"""Figure for the three-level runs: (a) seeds solved per arm and world, every level at one rate (plus full-stack practice with the upper levels
frozen early); (b) median KL in the free world, where the upper levels have nothing to learn; (c) level 2 on its own, with level 1 given: how
well two winner-take-all groups read the two pair classes (one cause: one tied pair only).

    MPLBACKEND=Agg python tied_binding3_plot.py --dir /nfs/gatsbystor/jbauer/generative-learning/results/practice_identity/three_levels --out ../tex/figures/tied_binding_three_levels
"""
import argparse, json, os
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

ap = argparse.ArgumentParser(); ap.add_argument('--dir'); ap.add_argument('--out'); a = ap.parse_args()
load = lambda *fs: [r for f in fs for r in json.load(open(os.path.join(a.dir, f)))]
main = load('q3L3_1_1_1_2.json', 'q3L3_2_1_2_2.json', 'q3L3_1_3_3_3.json', 'judges_1_1_3_3.json', 'judges_1_3_1_2.json', 'judges_2_2_2_1.json')
stage = load('stage_a.json', 'stage_b.json')
for r in stage: r['arm'] = r['arm'] + ' [staged]'
res = main + stage

WORLDS = [('1,1', 'all equal'), ('2,1', 'top strong'), ('1,2', 'pairs strong'), ('2,2', 'all weak'), ('1,3', 'two pairs'), ('3,3', 'free')]
ARMS = [('watching (teacher only)', 'watching'), ('watching, exact posterior', 'watching, ideal reader'), ('classic wake-sleep', 'classic wake-sleep'),
        ('practice (sleep + verdict)', 'practice, full stack'), ('practice (sleep + verdict) [staged]', 'practice, full stack, levels 2-3 frozen early'),
        ('local practice (level 1 drawn independently)', 'local practice (level 1 drawn independently)'),
        ('local sleep only (level 1 drawn independently)', 'local sleep only'),
        ('ladder practice (each level drawn independently)', 'ladder practice (each level drawn independently)'),
        ('local 1-2 practice, judges at levels 1-2', 'local practice at levels 1, 2 with pair judges'),
        ('local practice, inhibition at level 2', 'local practice, inhibition at level 2'),
        ('local practice on twin samples', "local practice on a twin's samples"),
        ('ladder practice on equal-validity foreign', 'ladder practice on equal-validity foreign'),
        ('ladder practice, strict credit', 'ladder practice, strict credit')]

fig, ax = plt.subplots(1, 3, figsize=(20, 6.5), layout='constrained', gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
S = np.full((len(ARMS), len(WORLDS)), np.nan); N = np.zeros_like(S)
for i, (arm, _) in enumerate(ARMS):
    for j, (wl, _) in enumerate(WORLDS):
        e = [r['curve'][-1]['kl'] for r in res if r['arm'] == arm and r['world'] == wl]
        if e: S[i, j], N[i, j] = sum(k < .1 for k in e), len(e)
im = ax[0].imshow(S / np.maximum(N, 1), cmap='Greens', vmin=0, vmax=1, aspect='auto')
for i in range(len(ARMS)):
    for j in range(len(WORLDS)):
        if N[i, j]: ax[0].text(j, i, f'{int(S[i, j])}', ha='center', va='center', color='white' if S[i, j] / N[i, j] > .6 else 'black')
ax[0].set_xticks(range(len(WORLDS))); ax[0].set_xticklabels([f'({w})\n{d}' for w, d in WORLDS]); ax[0].set_xlabel('productions per level, m = (m2, m3)')
ax[0].set_yticks(range(len(ARMS))); ax[0].set_yticklabels([l for _, l in ARMS])
ax[0].set_title(f'(a) seeds solved of {int(N.max())} (KL < 0.1), every level at one rate')

STY = [('practice (sleep + verdict)', 'C3', '--', 'practice, full stack'), ('practice (sleep + verdict) [staged]', 'C3', ':', 'practice, full stack, levels 2-3 frozen until $10^6$'),
       ('local practice (level 1 drawn independently)', 'C3', '-', 'local practice'), ('watching, exact posterior', '0.45', '-', 'watching, ideal reader'),
       ('classic wake-sleep', 'C0', '-', 'classic wake-sleep'), ('watching (teacher only)', 'k', '-', 'watching')]
for arm, c, ls, lab in STY:
    rs = [r for r in res if r['arm'] == arm and r['world'] == '3,3']
    x = np.array([p['samples'] for p in rs[0]['curve']])
    ax[1].plot(x[1:], np.median([[max(p['kl'], 1e-3) for p in r['curve']] for r in rs], 0)[1:], color=c, ls=ls, label=lab)
ax[1].set(xscale='log', yscale='log', xlabel='samples', ylabel='median KL, nats', title='(b) free world: nothing to learn above level 1')
ax[1].legend(fontsize='small')


def sina(axis, pos, v, color, seed):
    v = np.asarray(v, float); rng = np.random.default_rng(seed); half = .35
    if v.std() > 1e-3:
        kde = gaussian_kde(v, bw_method=lambda k: .05 / max(k.dataset.std(), 1e-6))
        grid = np.linspace(v.min() - .1, v.max() + .1, 200); d = kde(grid); dmax = d.max()
        axis.fill_betweenx(grid, pos - half * d / dmax, pos + half * d / dmax, color=color, alpha=.15, lw=0)
        width = half * kde(v) / dmax
    else:
        width = np.full(len(v), half * .3)
    axis.scatter(pos + rng.uniform(-1, 1, len(v)) * width, v, s=12, color=color, zorder=3)
    q1, med, q3 = np.percentile(v, [25, 50, 75]); bw = half * 1.1
    axis.add_patch(plt.Rectangle((pos - bw, v.min()), 2 * bw, max(v.max() - v.min(), 1e-3), fill=False, ec='k', lw=1, zorder=4))
    axis.plot([pos - bw, pos + bw], [med, med], color='k', lw=1.5, zorder=5)
    for qq in (q1, q3): axis.plot([pos - bw * .35, pos + bw * .35], [qq, qq], color='k', lw=1, zorder=5)


dup = json.load(open(os.path.join(a.dir, 'level2_duplication.json'))); prac = json.load(open(os.path.join(a.dir, 'level2_practice.json')))
two = lambda M: max(map(max, M))                                                            # the better group's reading of its better pair
cats = [('one pair\nwatching', [max(r['M'][0][0], r['M'][1][0]) for r in dup if r['untied2'] and r['a'] == .1], '0.5'),
        ('two pairs\nwatching', [two(r['M']) for r in prac if r['arm'] == 'watching'], 'k'),
        ('two pairs\nideal reader', [two(r['M']) for r in prac if r['arm'] == 'watching, exact posterior'], '0.45'),
        ('two pairs\nsleep only', [two(r['M']) for r in prac if r['arm'] == 'sleep only'], 'C9'),
        ('two pairs\npractice,\npair judges', [two(r['M']) for r in prac if r['arm'] == 'practice'], 'C3')]
for i, (lab, v, c) in enumerate(cats): sina(ax[2], i, v, c, i)
ax[2].set_xticks(range(len(cats))); ax[2].set_xticklabels([c[0] for c in cats])
ax[2].set(ylabel="better group's reading of a pair class (normalized MI)", ylim=(-.05, 1.08),
          title=f'(c) level 2 alone, level 1 given ({len(cats[1][1])} seeds each)')
fig.savefig(a.out + '.png', dpi=150, facecolor='white'); fig.savefig(a.out + '.svg')
print(os.path.abspath(a.out + '.png'))
