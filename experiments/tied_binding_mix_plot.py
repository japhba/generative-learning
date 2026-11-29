"""Heatmap of the README (Strategy): population loss against the total number of samples (x) and the fraction of them that are not fresh teacher
strings (y), one run per fraction at a fixed total count, teacher and other samples interleaved from the start. Tied two-level network of
tied_binding.py; the other samples are own samples (practice = sleep + verdict), a twin's samples, equal-validity foreign samples, or own samples
used as in classic wake-sleep / sleep only. Fraction 0 is watching only (the same runs in every panel).

    python tied_binding.py --out /var/tmp/jbauer/tied_binding/mix.json --samples 2e6 --slow2 0.01 --seeds 32 --worlds tied --arms '<source> @ <fraction>|...'
    python tied_binding_mix_plot.py --json /var/tmp/jbauer/tied_binding/mix.json --out ../reports/tied-binding-mix
"""
import argparse, json
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

MARGIN = 0.1
SOURCES = {'practice (sleep + verdict)': 'own samples (practice)', 'twin samples (credit by reading)': "a twin's samples", 'equal-validity foreign (credit by reading)': 'foreign samples of equal validity',
           'classic wake-sleep': 'own samples, classic wake-sleep', 'sleep only': 'own samples, sleep only (no verdict)'}

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--json', default='/var/tmp/jbauer/tied_binding/mix.json'); ap.add_argument('--out', default='../reports/tied-binding-mix'); ap.add_argument('--xmin', type=float, default=1e4); args = ap.parse_args()
    res = [r for r in json.load(open(args.json)) if r['world'] == 'tied']; kl = {}
    for r in res:
        src, frac = (r['arm'].split(' @ ') + ['0'])[:2]; kl.setdefault((src, float(frac)), []).append([c['kl'] for c in r['curve']])
    t = np.array([c['samples'] for c in res[0]['curve']]); keep = t >= args.xmin; t = t[keep]; kl = {k: np.array(v)[:, keep] for k, v in kl.items()}; watch = kl[('watching (teacher only)', 0.)]
    srcs = [s for s in SOURCES if any(k[0] == s for k in kl)]; fracs = sorted({k[1] for k in kl if k[0] == srcs[0]}); rows = [0.] + fracs
    grid = lambda s, f: np.array([f(watch)] + [f(kl[(s, x)]) for x in fracs])                       # [fraction, time]
    med = {s: grid(s, lambda a: np.median(a, 0)) for s in srcs}; solved = {s: grid(s, lambda a: (a < .1).mean(0)) for s in srcs}
    print('total samples:', ' '.join(f'{x / 1e3:7.0f}k' for x in t[-8:]))
    for s in srcs:
        print(f'\n{SOURCES[s]}: median KL (seeds with KL < 0.1 of {len(watch)}) at the last 8 sample counts')
        for i, f in enumerate(rows): print(f'  fraction {f:5.3f}  ' + ' '.join(f'{m:5.2f} ({int(round(q * len(watch))):2d})' for m, q in zip(med[s][i, -8:], solved[s][i, -8:])))
    edges = np.sqrt(t[:-1] * t[1:]); edges = np.concatenate([[t[0] ** 2 / edges[0]], edges, [t[-1] ** 2 / edges[-1]]]); ye = np.arange(len(rows) + 1) - .5
    w, h = plt.rcParams['figure.figsize']; fig, ax = plt.subplots(2, len(srcs), figsize=(.62 * w * len(srcs), 1.5 * h), constrained_layout=True, sharex=True, sharey=True, squeeze=False)
    norm = Normalize(0, float(np.median(watch, 0).max()))                                           # linear: unbound, bound with the tie left open (log 3) and solved are then three clear steps
    for j, s in enumerate(srcs):
        a = ax[0, j].pcolormesh(edges, ye, med[s], norm=norm, cmap='viridis_r'); b = ax[1, j].pcolormesh(edges, ye, solved[s], vmin=0, vmax=1, cmap='magma')
        better = (med[s] < med[s][:1] - MARGIN).astype(float)                                        # median KL more than MARGIN below all-teacher at the same total count
        if 0 < better[1:].mean() < 1: ax[0, j].contour(t, np.arange(len(rows)), better, levels=[.5], colors='w', linewidths=1.2)
        ax[0, j].set_title(SOURCES[s]); ax[1, j].set_xlabel('total samples')
    for a_ in ax[:, 0]: a_.set_ylabel('fraction of the samples\nthat are not teacher strings'); a_.set_yticks(np.arange(len(rows))); a_.set_yticklabels([f'{f:g}' for f in rows])
    for a_ in ax.ravel(): a_.set_xscale('log')
    fig.colorbar(a, ax=ax[0], label=f'population loss: median KL (nats)\nwhite line: more than {MARGIN} nats below all-teacher'); fig.colorbar(b, ax=ax[1], label='share of seeds with KL < 0.1')
    fig.savefig(args.out + '.png', dpi=150, facecolor='white'); print(args.out + '.png')
