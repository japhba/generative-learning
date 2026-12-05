"""Figures and numbers for tex/grown_verifier.tex from the sweeps of grown_verifier.py (one .jsonl per sweep, one line per run).

    MPLBACKEND=Agg python grown_verifier_figure.py --data /nfs/gatsbystor/jbauer/generative-learning/results/grown_verifier --out ../tex/figures
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SOLVED = .2
SHORT = {'watching (teacher only)': 'watching', 'watching, ideal reader above level 1': 'watching, exact posterior above level 1',
         'classic wake-sleep': 'classic wake-sleep', 'sleep only': 'practice without verdict', 'practice (sleep + verdict)': 'practice',
         'practice, verdict at level 2 only': 'practice, verdict at level 2 only', 'practice, verdict only': 'practice, verdict only (no sleep)',
         'practice, credit by reading': 'practice, credit by reading', 'twin samples': "a twin's samples",
         'practice, reader frozen': 'practice, reader frozen', 'practice, proposals from the frozen writer': 'practice, frozen writer proposes'}
ORDER = list(SHORT)
COLOR = {a: f'C{i}' for i, a in enumerate(['practice (sleep + verdict)', 'sleep only', 'classic wake-sleep', 'watching (teacher only)', 'twin samples', 'practice, credit by reading',
                                           'watching, ideal reader above level 1', 'practice, verdict only', 'practice, verdict at level 2 only', 'practice, reader frozen'])}
COLOR['practice, proposals from the frozen writer'] = 'k'


def load(path):
    return [json.loads(line) for line in open(path)]


def by_arm(runs):
    out = {}
    for r in runs: out.setdefault(r['arm'], []).append(r)
    return {a: sorted(v, key=lambda r: r['seed']) for a, v in out.items()}


def curve(runs, key):
    return np.array([e['samples'] for e in runs[0]['curve']]), np.array([[e[key] for e in r['curve']] for r in runs])


def held_from(samples, ok):
    """first mark from which the condition holds to the end (inf if it does not hold at the end)."""
    for i in range(len(ok)):
        if ok[i:].all(): return samples[i]
    return np.inf


def time_to(runs, cond):
    """per run: the sample count from which cond(evaluation) holds to the end."""
    x = np.array([e['samples'] for e in runs[0]['curve']])
    return np.array([held_from(x, np.array([cond(e) for e in r['curve']])) for r in runs])


EXACT = {l: (lambda e, l=l: e[f'F{l}_passes_wrong'] <= .01 and e[f'F{l}_refuses_teacher'] <= .05) for l in (1, 2)}   # the memory of level l is exact (one forgotten pattern costs ~4 % of teacher strings for a moment)


def solved_at(runs, samples):
    """per run: solved at the last mark not after `samples`."""
    x = np.array([e['samples'] for e in runs[0]['curve']]); i = int(np.searchsorted(x, samples, side='right')) - 1
    return np.array([r['curve'][i]['loss'] < SOLVED for r in runs])
SOLVE = lambda e: e['loss'] < SOLVED


def sina(ax, pos, vals, color, rng, bw, width=.35):
    """dots jittered inside the density envelope (fixed kernel), faint outline, box from min to max with the median and quartile ticks."""
    vals = np.asarray(vals, float)
    grid = np.linspace(vals.min() - 3 * bw, vals.max() + 3 * bw, 200)
    dens = lambda y: np.exp(-.5 * ((np.atleast_1d(y)[:, None] - vals[None, :]) / bw) ** 2).sum(1)
    top = dens(grid).max()
    ax.fill_betweenx(grid, pos - width * dens(grid) / top, pos + width * dens(grid) / top, color=color, alpha=.15, lw=0)
    ax.scatter(pos + (rng.random(len(vals)) * 2 - 1) * width * dens(vals) / top, vals, color=color, zorder=3)
    lo, hi, q1, med, q3 = vals.min(), vals.max(), *np.quantile(vals, [.25, .5, .75])
    ax.add_patch(plt.Rectangle((pos - width, lo), 2 * width, hi - lo, fill=False, edgecolor=color))
    ax.plot([pos - width, pos + width], [med, med], color=color)
    for qv in (q1, q3): ax.plot([pos - width / 3, pos + width / 3], [qv, qv], color=color)


def save(fig, out, name):
    for ext in ('png', 'svg'): fig.savefig(out / f'{name}.{ext}', transparent=ext == 'svg')
    plt.close(fig)


def ladder(ax):
    for lv, name in ((3 * np.log(3), 'level 1 right'), (np.log(3), 'levels 1, 2 right')):
        ax.axhline(lv, color='gray', ls=':'); ax.annotate(name, (0, lv), xycoords=('axes fraction', 'data'), xytext=(3, 3), textcoords='offset points', color='gray')


def fig_main(full, out):
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8), constrained_layout=True)
    show = [a for a in ('practice (sleep + verdict)', 'sleep only', 'classic wake-sleep', 'watching (teacher only)', 'twin samples', 'practice, credit by reading') if a in full]
    for a in show:
        x, y = curve(full[a], 'loss')
        ax[0].plot(x[1:], np.median(y, 0)[1:], color=COLOR[a], label=SHORT[a])
        ax[0].fill_between(x[1:], np.quantile(y, .25, 0)[1:], np.quantile(y, .75, 0)[1:], color=COLOR[a], alpha=.15, lw=0)
        ax[1].plot(x[1:], (y < SOLVED).mean(0)[1:], color=COLOR[a], label=SHORT[a])
    ladder(ax[0])
    ax[0].set(xscale='log', xlabel='samples (teacher strings + own samples)', ylabel='population loss (nats)', title='(a) loss: median and quartiles over seeds')
    ax[1].set(xscale='log', xlabel='samples (teacher strings + own samples)', ylabel='share of seeds with all three levels right', title='(b) seeds solved', ylim=(-.03, 1.03))
    ax[1].legend()
    pr = full['practice (sleep + verdict)']
    events = [(EXACT[1], 'memory\n1', 'C4'), (lambda e: e['read1'] >= .99, 'read\n1', 'C0'), (lambda e: e['local1_valid1'] >= .99, 'written\n1', 'C3'),
              (EXACT[2], 'memory\n2', 'C4'), (lambda e: e['read2'] >= .99, 'read\n2', 'C0'), (lambda e: e['local2_valid2'] >= .99, 'written\n2', 'C3'),
              (lambda e: e['read3'] >= .99, 'read\n3', 'C0'), (lambda e: e['valid3'] >= .98, 'written\n3', 'C3')]
    rng = np.random.default_rng(0)
    T = [np.log10(t[np.isfinite(t) & (t > 0)]) for t in (time_to(pr, ev[0]) for ev in events)]
    lo, hi = min(t.min() for t in T if len(t)), max(t.max() for t in T if len(t))
    for i, (t, ev) in enumerate(zip(T, events)):
        if len(t): sina(ax[2], i, t, ev[2], rng, bw=.05 * (hi - lo))
        ax[2].annotate(f'{len(t)}/{len(pr)}', (i, 1), xycoords=('data', 'axes fraction'), ha='center', va='top', xytext=(0, -2), textcoords='offset points')
    ax[2].set_xticks(range(len(events)), [e[1] for e in events])
    ax[2].set(ylabel='log10 samples from which it holds', title='(c) practice: when each part arrives', ylim=(lo - .3, hi + .6))
    save(fig, out, 'grown_verifier_main')


def fig_level2(g1, mix, rep, repmix, out):
    fig, ax = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    show = [a for a in ('practice (sleep + verdict)', 'sleep only', 'classic wake-sleep', 'watching (teacher only)', 'watching, ideal reader above level 1', 'twin samples', 'practice, credit by reading', 'practice, verdict only') if a in g1]
    for a in show:
        x, y = curve(g1[a], 'loss'); ax[0, 0].plot(x[1:], (y < SOLVED).mean(0)[1:], color=COLOR[a], label=SHORT[a])
        if a in rep: x, y = curve(rep[a], 'loss'); ax[0, 1].plot(x[1:], (y < SOLVED).mean(0)[1:], color=COLOR[a], label=SHORT[a])
    ax[0, 0].set(xscale='log', xlabel='samples', ylabel='share of seeds solved', title='(a) level 1 given: seeds solved, first set of seeds', ylim=(-.03, 1.03)); ax[0, 0].legend()
    ax[0, 1].set(xscale='log', xlabel='samples', ylabel='share of seeds solved', title='(b) the same on a second, larger set of seeds, run longer', ylim=(-.03, 1.03)); ax[0, 1].legend()
    rows = {}
    for base in ('practice (sleep + verdict)', 'sleep only'):
        rows[base] = {0.: g1['watching (teacher only)'], .5: g1[base], **{float(a.split(' @ ')[1]): rs for a, rs in mix.items() if a.startswith(base + ' @ ')}}
    fr = sorted(rows['sleep only'])
    x, _ = curve(g1['sleep only'], 'loss')
    Z = np.array([curve(rows['practice (sleep + verdict)'][f], 'loss')[1].mean(0) for f in fr])[:, 1:]
    im = ax[1, 0].pcolormesh(np.arange(Z.shape[1] + 1), np.arange(len(fr) + 1), Z, cmap='viridis_r', vmin=0)
    ticks = [i for i in range(Z.shape[1]) if i % 10 == 9]
    ax[1, 0].set_xticks([i + .5 for i in ticks], [f'{x[1:][i]:.0e}' for i in ticks]); ax[1, 0].set_yticks(np.arange(len(fr)) + .5, [f'{f:g}' for f in fr])
    ax[1, 0].set(xlabel='total samples', ylabel='share of own samples', title='(c) practice: population loss (nats), mean over seeds')
    fig.colorbar(im, ax=ax[1, 0])
    n0 = g1['sleep only'][0]['options']['samples']
    more = {base: {.5: rep[base], **{float(a.split(' @ ')[1]): rs for a, rs in repmix.items() if a.startswith(base + ' @ ')}} for base in rows}
    for base in rows:
        pooled = [np.concatenate([solved_at(rows[base][f], n0)] + ([solved_at(more[base][f], n0)] if f in more[base] else [])).mean() for f in fr]
        ax[1, 1].plot(fr, pooled, marker='o', color=COLOR[base], label=SHORT[base] + ', at the sample count of (a)')
        fl = sorted(more[base]); ax[1, 1].plot(fl, [solved_at(more[base][f], np.inf).mean() for f in fl], marker='s', ls='--', color=COLOR[base], label=SHORT[base] + ', second set, at its end')
    ax[1, 1].set(xlabel='share of own samples', ylabel='share of seeds solved', title='(d) seeds solved against the share of own samples (both sets)', ylim=(-.03, 1.03)); ax[1, 1].legend()
    save(fig, out, 'grown_verifier_level2')


def fig_controls(g1, free, off, rep, out):
    fig, ax = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    names = ['watching (teacher only)', 'watching, ideal reader above level 1', 'classic wake-sleep', 'sleep only', 'practice (sleep + verdict)']
    n0 = g1['sleep only'][0]['options']['samples']
    tied = [np.concatenate([solved_at(g1[a], n0)] + ([solved_at(rep[a], n0)] if a in rep else [])).mean() for a in names]   # both seed sets where the arm was run twice
    for j, (share, lab) in enumerate(((tied, 'level 3 ties the nodes'), ([solved_at(free[a], n0).mean() for a in names], 'no level 3'))):
        ax[0, 0].bar(np.arange(len(names)) + (j - .5) * .38, share, .38, label=lab)
    ax[0, 0].set_xticks(range(len(names)), ['watching', 'watching,\nexact posterior', 'classic\nwake-sleep', 'practice\nwithout verdict', 'practice'])
    ax[0, 0].set(ylabel='share of seeds solved', title='(a) with and without the level above (level 1 given)', ylim=(0, 1.03)); ax[0, 0].legend()
    for a in ('practice (sleep + verdict)', 'practice, reader frozen', 'practice, proposals from the frozen writer'):
        x, y = curve(g1[a], 'kl_nodes'); ax[0, 1].plot(x[1:], np.median(y, 0)[1:], color=COLOR[a], label=SHORT[a] + ': writer, loss on levels 1-2')
        x, y = curve(g1[a], 'read2'); ax[0, 1].plot(x[1:], np.log(9) * (1 - np.median(y, 0)[1:]), color=COLOR[a], ls='--', label=SHORT[a] + ': reader, level 2 left unread')
    ax[0, 1].axvline(g1['practice, reader frozen'][0]['options']['freeze_at'], color='gray', ls=':')
    ax[0, 1].set(xscale='log', xlabel='samples', ylabel='nats', title='(b) one side frozen at the dotted line'); ax[0, 1].legend(loc='lower left')
    rng = np.random.default_rng(0)
    names = [a for a in ('watching (teacher only)', 'watching, ideal reader above level 1', 'twin samples', 'classic wake-sleep', 'sleep only', 'practice (sleep + verdict)') if a in g1]
    for i, a in enumerate(names):
        pur = []
        for r in g1[a]:
            wb = np.array(r['curve'][-1]['wbind2']).reshape(2, 2, 3).mean(2)                    # [group, node]
            pur.append(max(wb[0, 0] + wb[1, 1], wb[0, 1] + wb[1, 0]) / 2)
        sina(ax[1, 0], i, pur, COLOR[a], rng, bw=.05)
    ax[1, 0].set_xticks(range(len(names)), ['watching', 'watching,\nexact posterior', "twin's\nsamples", 'classic\nwake-sleep', 'practice\nwithout verdict', 'practice'])
    ax[1, 0].set(ylabel="share of a node's classes set by its own group", title='(c) one level-2 group per node?')
    for a, d, lab in (('practice (sleep + verdict)', g1, 'practice, half own samples'), ('practice (sleep + verdict) @ 1', off, 'own samples only, after a phase of teacher strings')):
        _, v = curve(d[a], 'local2_valid2'); _, l = curve(d[a], 'loss')
        ax[1, 1].plot(np.median(v, 0), np.median(l, 0), marker='.', label=lab)
        ax[1, 1].annotate('', (np.median(v, 0)[-1], np.median(l, 0)[-1]), (np.median(v, 0)[-2], np.median(l, 0)[-2]), arrowprops=dict(arrowstyle='->'))
    ax[1, 1].set(xlabel='validity of level 2 in own samples', ylabel='population loss (nats)', title='(d) own samples only: validity up, loss up (medians over time)'); ax[1, 1].legend()
    save(fig, out, 'grown_verifier_controls')


def numbers(full, g1, mix, free, off, rep):
    def line(d, a):
        e = [r['curve'][-1] for r in d[a]]; med = lambda k: np.median([x[k] for x in e]); t = time_to(d[a], SOLVE); ok = np.isfinite(t)
        return (f"  {a:44s} solved {int(sum(x['loss'] < SOLVED for x in e)):2d}/{len(e)}  held {int(ok.sum()):2d}  median time {np.median(t[ok]) if ok.any() else np.nan:8.2e}  loss {med('loss'):5.2f}"
                f"  valid {med('valid1'):.2f}/{med('valid2'):.2f}/{med('valid3'):.2f}  read {med('read1'):.2f}/{med('read2'):.2f}/{med('read3'):.2f}  level 1 right {int(sum(x['valid1'] > .99 for x in e)):2d}  pairs {med('pairs'):.3f}")
    for name, d in (('full stack', full), ('level 1 given', g1), ('level 1 given, second set of seeds, three times longer', rep), ('own share (level 1 given)', mix), ('free world (level 1 given)', free), ('own samples only after 1e5 teacher strings', off)):
        print(name)
        for a in d: print(line(d, a))
    for name, d, a in (('full stack', full, 'practice (sleep + verdict)'), ('level 1 given', g1, 'practice (sleep + verdict)')):
        f2, w2, r1 = time_to(d[a], EXACT[2]), time_to(d[a], lambda e: e['local2_valid2'] >= .99), time_to(d[a], lambda e: e['read1'] >= .99)
        ok = np.isfinite(w2) & np.isfinite(f2)
        print(f'{name}: memory 2 exact in {int(np.isfinite(f2).sum())}/{len(f2)} seeds, at median {np.median(f2[np.isfinite(f2)]):.2e} samples (level 1 read at {np.median(r1[np.isfinite(r1)]):.2e}); level 2 written from {np.median(w2[ok]):.2e}'
              f' (seeds {int(ok.sum())}); ratio of times median {np.median(w2[ok] / f2[ok]):.1f}, min {np.min(w2[ok] / f2[ok]):.1f}, max {np.max(w2[ok] / f2[ok]):.1f}; samples in between, median {np.median(w2[ok] - f2[ok]):.2e}')
    for d, name in ((g1, 'level 1 given'), (rep, 'level 1 given, second set'), (full, 'full stack')):
        tp, ts = time_to(d['practice (sleep + verdict)'], SOLVE), time_to(d['sleep only'], SOLVE)
        x = np.array([e['samples'] for e in d['sleep only'][0]['curve']])
        print(f'{name}: median time to solve, practice {np.median(tp[np.isfinite(tp)]):.2e} vs without verdict {np.median(ts[np.isfinite(ts)]):.2e}; solved at each mark (practice / without / classic):')
        both = np.isfinite(tp) & np.isfinite(ts)
        print(f'    solved by both {int(both.sum())}, practice only {int((np.isfinite(tp) & ~np.isfinite(ts)).sum())}, without verdict only {int((~np.isfinite(tp) & np.isfinite(ts)).sum())}; among both: practice earlier {int((tp[both] < ts[both]).sum())}, later {int((tp[both] > ts[both]).sum())}, median ratio {np.median(ts[both] / tp[both]):.2f}')
        for i in range(len(x) // 2, len(x), 3):
            print(f"    {x[i]:9.2e}  " + ' / '.join(f"{int((curve(d[a], 'loss')[1][:, i] < SOLVED).sum()):2d}" for a in ('practice (sleep + verdict)', 'sleep only', 'classic wake-sleep')))
    a = 'practice (sleep + verdict) @ 1'
    _, v = curve(off[a], 'local2_valid2'); x, l = curve(off[a], 'loss'); i = int(np.searchsorted(x, off[a][0]['options']['watch']))
    print(f'own samples only: level-2 validity {np.median(v[:, i]):.2f} -> {np.median(v[:, -1]):.2f}, loss {np.median(l[:, i]):.2f} -> {np.median(l[:, -1]):.2f}')
    for a in ('practice (sleep + verdict)', 'sleep only', 'watching (teacher only)', 'twin samples'):
        _, r2 = curve(g1[a], 'read2'); print(f'level 1 given, reading of level 2 on teacher strings at the end, {a}: median {np.median(r2[:, -1]):.2f}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='/nfs/gatsbystor/jbauer/generative-learning/results/grown_verifier'); ap.add_argument('--out', default='../tex/figures')
    args = ap.parse_args()
    data, out = Path(args.data), Path(args.out)
    full0, g1, mix, free, off = (by_arm(load(data / f'main_{n}.jsonl')) for n in ('full', 'g1', 'g1_mix', 'free', 'off'))
    full = by_arm(load(data / 'conf_full_need.jsonl'))                                           # own samples allotted to the levels by their failure rates
    rep, repmix = by_arm(load(data / 'rep_g1.jsonl')), by_arm(load(data / 'rep_g1_mix_0.75.jsonl') + load(data / 'rep_g1_mix_0.875.jsonl'))
    print('full stack, locked configuration (levels practised equally often)')
    for a in full0: print(f"  {a:44s} solved {int(solved_at(full0[a], np.inf).sum()):2d}/{len(full0[a])}  level 1 right {sum(r['curve'][-1]['valid1'] > .99 for r in full0[a]):2d}")
    numbers(full, g1, mix, free, off, rep)
    n0 = g1['sleep only'][0]['options']['samples']
    for a in rep: print(f'level 1 given, {a}: both sets at {n0:.0e} samples {int(solved_at(g1[a], n0).sum() + solved_at(rep[a], n0).sum())}/{len(g1[a]) + len(rep[a])}; second set at its end {int(solved_at(rep[a], np.inf).sum())}/{len(rep[a])}')
    for a in sorted(repmix): print(f"second set, {a}: solved at {g1['sleep only'][0]['options']['samples']:.0e} samples {int(solved_at(repmix[a], g1['sleep only'][0]['options']['samples']).sum())}/{len(repmix[a])}, at the end {int(solved_at(repmix[a], np.inf).sum())}/{len(repmix[a])}")
    fig_main(full, out); fig_level2(g1, mix, rep, repmix, out); fig_controls(g1, free, off, rep, out)
    for name in ('main', 'level2', 'controls'): print(out.resolve() / f'grown_verifier_{name}.png')
