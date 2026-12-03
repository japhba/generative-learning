"""Layer order in the tied-binding network and in depth_channels, and the moment-fit baseline of depth_channels.

(a, b) tied-binding network, tied world, practice: medians over 32 seeds of the writer's and the reader's level 1 and level 2,
       with level 2 at a hundredth of the rate (slow_main.json) and with every level at one rate, local practice (local_main.json).
(c) depth_channels: mean |error| of the shallow writer weight, the deep writer weight and the deep reader weight against the teacher,
    over Watching (16 teacher strings) and the continuations (own Practice, fresh teacher strings).
(d) depth_channels: population KL against total strings for the two-moment fit on teacher strings only, the network on fresh teacher
    strings, and the network practising on its own strings after 16 teacher strings.

    python experiments/layer_order_moment_fit_plot.py --out reports/layer-order-moment-fit.png
"""
import argparse, json, sys
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import depth_channels as dc

TB = Path('/nfs/gatsbystor/jbauer/generative-learning/results/practice_identity')
DC = Path('/nfs/gatsbystor/jbauer/generative-learning/results/depth_channels/study.zip')
BLUE, ORANGE, AQUA, YELLOW = '#257de0', '#f47230', '#00b894', '#f2a600'


def tied_panel(ax, fname, arm, title):
    rs = [r for r in json.load(open(TB / fname)) if r['arm'] == arm and r['world'] == 'tied']
    t = np.array([c['samples'] for c in rs[0]['curve']])
    series = (('checks', 'writer, level 1 (share of checks passed)', BLUE, '-'), ('bind', 'reader, level 1 (groups bound)', ORANGE, '--'),
              ('deep', 'reader, level 2 (reads the tie)', AQUA, '-.'), ('valid', 'writer, level 2 (mass on valid strings)', YELLOW, ':'))
    for key, label, color, ls in series:
        v = np.array([[c[key] for c in r['curve']] for r in rs])
        q1, med, q3 = np.percentile(v, [25, 50, 75], axis=0)
        ax.plot(t[1:], med[1:], ls, color=color, label=label)
        ax.fill_between(t[1:], q1[1:], q3[1:], color=color, alpha=.12, lw=0)
    ax.set(xscale='log', ylim=(0, 1.02), xlabel='samples (teacher and own)', ylabel='median over 32 seeds', title=title)


def main(out):
    fig, axes = plt.subplots(2, 2, figsize=2 * np.array(plt.rcParams['figure.figsize']), layout='constrained')
    tied_panel(axes[0, 0], 'slow_main.json', 'practice (sleep + verdict)', '(a) tied network, level 2 at 1/100 of the rate')
    tied_panel(axes[0, 1], 'local_main.json', 'local practice (level 1 drawn independently)', '(b) tied network, one rate, local practice')
    axes[0, 0].legend(loc='upper left')

    with ZipFile(DC) as z:
        d = np.load(BytesIO(z.read('confirmed/association.npz')))
    T, S, marks, P = d['target'], list(d['scores']), np.array(d['marks']), int(d['watch'])
    ww, wt = d['watch_weights'], np.array(d['watch_times'])
    ax = axes[1, 0]
    for col, wcol, label, color, ls in ((0, 0, 'shallow writer $w_0$', BLUE, '-'), (1, 1, 'deep writer $w_1$', ORANGE, '-'),
                                         (3, 1, 'deep reader $r_1$', AQUA, '-')):
        name = ('writer0', 'writer1', None, 'reader1')[col]
        watch = np.abs(ww[..., col] - T[None, None, :, wcol]).mean((1, 2))
        own = np.abs(d['own'][..., S.index(name)] - T[None, None, :, wcol]).mean((1, 2))
        tea = np.abs(d['teacher'][..., S.index(name)] - T[None, None, :, wcol]).mean((1, 2))
        ax.plot(np.r_[wt, P + marks[1:]], np.r_[watch, own[1:]], ls, color=color, label=label + ', own Practice')
        ax.plot(P + marks, tea, ':', color=color, label=label + ', fresh teacher')
    ax.axvline(P, color='0.6', lw=1)
    ax.text(P, 0.95, ' fork', color='0.4', va='top', transform=ax.get_xaxis_transform())
    ax.set_xscale('symlog', linthresh=1)
    ticks = [0, 1, 2, 4, 8, 16, 32, 64, 128, 272]
    ax.set(xlim=(0, P + marks[-1]), xticks=ticks, xticklabels=[str(x) for x in ticks], ylim=(0, .9),
           xlabel='strings (16 watched, then continuation)', ylabel='mean |weight - teacher weight|', title='(c) depth_channels: error by layer')
    ax.legend(loc='lower left')

    ax = axes[1, 1]
    rng = np.random.default_rng(5)
    px = dc.joint(T).sum(1)
    kl = lambda w: dc.divergence(px, dc.joint(w).sum(1))
    cnt, seen, grid, mf = np.zeros((len(T), 2)), 0, [1, 2, 4, 8, 16, 32, 64, 144, 272], []
    for Pm in grid:
        while seen < Pm:
            u, v, _, _ = dc.sample(T, dc.randomness(rng, len(T)))
            cnt += np.c_[(u * v).mean((1, 2)) / dc.A0, u[:, 0].mean(1) * u[:, 1].mean(1) / (dc.A0 ** 2 * dc.A1)]
            seen += 1
        mf.append(kl((cnt / (Pm + 2)).clip(-dc.LIMIT, dc.LIMIT)).mean())
    watch_kl = d['watched'][..., 0].mean((1, 2))
    pk = lambda arm: d[arm][..., S.index('population_kl')].mean((1, 2))
    ax.plot(grid, mf, '-o', color=BLUE, label='two-moment fit, teacher strings only')
    ax.plot(np.r_[wt[1:], P + marks[1:]], np.r_[watch_kl[1:], pk('teacher')[1:]], '-', color=ORANGE, label='network, teacher strings only')
    ax.plot(P + marks, pk('own'), '--', color=AQUA, label='network, 16 teacher strings then own Practice')
    ax.plot([P], [d['bayes_population_kl'].mean()], 's', color=YELLOW, label='Bayesian predictive after 16 strings')
    ax.axvline(P, color='0.6', lw=1)
    ax.set(xscale='log', yscale='log', xlabel='total strings (teacher and own)', ylabel='population KL (nats / string), mean of 768 worlds',
           title='(d) depth_channels: the moment fit')
    ax.legend(loc='lower left')
    out = Path(out)
    fig.savefig(out, dpi=plt.rcParams['figure.dpi'] * 1.5, facecolor='white')
    print(out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', default=str(Path(__file__).resolve().parents[1] / 'reports' / 'layer-order-moment-fit.png'))
    main(ap.parse_args().out)
