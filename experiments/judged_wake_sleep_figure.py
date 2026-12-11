"""Figures and the numbers for tex/judged_wake_sleep.tex from the JSONL files of judged_wake_sleep.py.

    python judged_wake_sleep_figure.py [results directory]
"""
import collections, json, sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from judged_wake_sleep import theory

RES = Path(sys.argv[1] if len(sys.argv) > 1 else '/nfs/gatsbystor/jbauer/generative-learning/results/judged_wake_sleep'); FIG = Path(__file__).resolve().parent.parent / 'tex' / 'figures'
COL = dict(teacher='#257de0', practice='#f47230', flywheel='#00b894', readcredit='#f2a600', twin='#ee7fac', exact='#008a17', twin_live='#6a4ce2', twin_shadow='#ec4647', sleep='0.55', twin_iw='0.35', own_iw='0.35')
NAME = dict(teacher='fresh teacher strings, classic wake-sleep goes on', sleep='own samples, Sleep only (no verdict)', practice='Practice: own samples, verdict, credit where written',
            flywheel='Practice with Sleep and the stored strings re-read', readcredit='own samples, verdict, credit where read', exact='fresh teacher strings, exact posterior',
            twin="a frozen twin's strings", twin_live="strings of a twin that practices", twin_shadow="strings of a twin that practices by the same rule",
            twin_iw="a twin's strings as stand-ins for teacher strings", own_iw='own samples as stand-ins for teacher strings')
LEVEL = ['#84b9f3', '#257de0', '#0e3d7e']                                          # one hue, light to dark: levels 1, 2, 3


def load(name):
    rows = [json.loads(l) for l in open(RES / f'{name}.jsonl')]; return rows[0]['config'], rows[1:]


def curves(rows, arm, key, x=lambda r: r['T'] + r['O'], sel=lambda r: True):
    """x on the grid common to all seeds, and the values [seed, x]. arm may be a tuple of arms that follow each other."""
    arms = arm if isinstance(arm, tuple) else (arm,); by = collections.defaultdict(dict)
    for r in rows:
        if r['arm'] in arms and sel(r): by[r['seed']][x(r)] = key(r) if callable(key) else r[key]
    xs = sorted(set.intersection(*[set(d) for d in by.values()])); return np.array(xs), np.array([[by[s][v] for v in xs] for s in sorted(by)])


def band(ax, x, y, color, label=None, ls='-', seeds=False, **kw):
    pos = x > 0; x, y = x[pos], y[:, pos]
    if seeds: ax.plot(x, y.T, color=color, lw=0.5, alpha=0.25)
    else: ax.fill_between(x, np.quantile(y, 0.25, 0), np.quantile(y, 0.75, 0), color=color, alpha=0.2, lw=0)
    ax.plot(x, np.median(y, 0), color=color, lw=2, ls=ls, label=label, **kw)


def strength(l, a): return lambda r: ((3 * r[f'valid{l}'] - 1) / 2) / a[l - 1] ** 3


def save(fig, name):
    fig.canvas.draw(); r = fig.canvas.get_renderer(); W, H = fig.canvas.get_width_height()
    boxes = [(t.get_text()[:30], t.get_window_extent(r)) for ax in fig.axes for t in ax.texts + [ax.title, ax.xaxis.label, ax.yaxis.label] + [lab for v, lab in zip(ax.get_xticks(), ax.get_xticklabels()) if min(ax.get_xlim()) <= v <= max(ax.get_xlim())] if t.get_text()] + [(f'legend {i}', ax.get_legend().get_window_extent(r)) for i, ax in enumerate(fig.axes) if ax.get_legend()] + [(f'figure legend {i}', lg.get_window_extent(r)) for i, lg in enumerate(fig.legends)]
    print(f'  {name}: overlapping labels:', [(a, b) for i, (a, A) in enumerate(boxes) for b, B in boxes[i + 1:] if A.overlaps(B)], '; outside the figure:', [a for a, A in boxes if A.x0 < 0 or A.y0 < 0 or A.x1 > W or A.y1 > H])
    hit = []
    for i, ax in enumerate(fig.axes):                                              # does a legend sit on a curve?
        if not ax.get_legend(): continue
        bb = ax.get_legend().get_window_extent(r)
        for ln in ax.lines:
            xy = np.column_stack([np.asarray(v, float) for v in ln.get_data()])
            if len(xy) < 2: continue
            data = ln.get_transform() == ax.transData                              # reference lines (axhline, axvline) have a blended transform
            if data: xy = xy[np.isfinite(xy).all(1) & (xy[:, 0] > 0 if ax.get_xscale() == 'log' else True) & (xy[:, 1] > 0 if ax.get_yscale() == 'log' else True)]
            xy = ln.get_transform().transform(xy)
            dense = np.concatenate([np.linspace(a, b, 30) for a, b in zip(xy[:-1], xy[1:])]) if len(xy) > 1 else xy
            if len(dense) and ((dense[:, 0] > bb.x0) & (dense[:, 0] < bb.x1) & (dense[:, 1] > bb.y0) & (dense[:, 1] < bb.y1)).any(): hit.append((i, ln.get_label()[:40]))
    print(f'  {name}: curves under a legend:', hit)
    for ext in ('png', 'svg'): fig.savefig(FIG / f'{name}.{ext}', transparent=ext == 'svg')
    print(FIG / f'{name}.png'); plt.close(fig)


def plain(ax, ticks):
    """Round numbers on a log axis."""
    ax.set_yticks(ticks); ax.set_yticklabels([str(t) for t in ticks]); ax.minorticks_off()


def fig_watching():
    cfg, rows = load('Sr_watch' if (RES / 'Sr_watch.jsonl').exists() else 'S_watch'); a = cfg['a']; th = theory(cfg['D'], a); kl = json.load(open(RES / 'theory.json'))
    fig, ax = plt.subplots(2, 2, figsize=(11.5, 8.6), constrained_layout=True); X = lambda r: r['T']; A, B, C, E = ax.ravel()
    x, y = curves(rows, 'watch', 'loss', X); band(A, x, y, COL['teacher'], 'classic wake-sleep, median and every seed', seeds=True)
    if 'fix1' in rows[0]: xf, yf = curves(rows, 'watch', 'fix1', X); k = xf >= 3e5; band(A, xf[k], yf[:, k], '0.3', "the same writer with the world's token rows", ls=':')
    for v, lab in zip(kl['loss_flat_above'] + [kl['loss_ws']], ('predicted: only level 1 written', 'predicted: levels 1 and 2', 'predicted: fixed point')):
        A.axhline(v, color='k', lw=1, ls='--'); A.annotate(lab, (x[x > 0][0], v), xytext=(2, 3 if v > 0.6 else -3), textcoords='offset points', va='bottom' if v > 0.6 else 'top')
    A.set_xscale('log'); A.set_yscale('log'); A.set_ylim(0.3, 40); plain(A, [0.5, 1, 2, 5, 10]); A.set_xlabel('teacher strings seen (as many own samples for Sleep)'); A.set_ylabel('population loss, nats'); A.set_title('(a) Loss during Watching'); A.legend(loc='upper right')
    for l in (1, 2, 3):
        x, y = curves(rows, 'watch', strength(l, a), X); band(B, x, y, LEVEL[l - 1], f'level {l}'); B.axhline((th['b'][l - 1] / a[l - 1]) ** 3, color=LEVEL[l - 1], lw=1, ls='--')
        x, y = curves(rows, 'watch', f'read{l}', X); band(C, x, y, LEVEL[l - 1], f'level {l}'); C.axhline(th['lam'][l - 1], color=LEVEL[l - 1], lw=1, ls='--')
    for P, t, yl in ((B, '(b) What the writer writes of every rule', "strength of the rule written / the world's"), (C, '(c) What the reader reads of every level', 'fidelity of the class read from a teacher string')):
        P.plot([], [], color='k', lw=1, ls='--', label='predicted fixed point'); P.set_xscale('log'); P.set_xlabel('teacher strings seen'); P.set_ylabel(yl); P.set_title(t); P.set_ylim(top=1.5 * P.get_ylim()[1]); P.legend(loc='upper left')
    if 'rowsd1' in rows[0]:
        x, y = curves(rows, 'watch', lambda r: 1e3 * r['rowsd1'] ** 2, X); k = x >= 1e6; band(E, x[k] / 1e6, y[:, k], COL['teacher'], 'classic wake-sleep, median and quartiles'); E.legend(loc='upper left')
    E.set_xlabel('teacher strings seen (millions)'); E.set_ylabel('variance of the fidelity across token rows (x 1000)'); E.set_title('(d) Token rows drift where no single group shows it'); E.set_ylim(0)
    save(fig, 'judged_ws_watching')


def fig_practice():
    cfg, rows = load('S_arms_r'); kl = json.load(open(RES / 'theory.json')); _, probes = load('S_arms_probe')
    fig, ax = plt.subplots(2, 2, figsize=(12.5, 9.6), constrained_layout=True); A, B, C, E = ax.ravel()
    for arm in ('teacher', 'sleep', 'practice', 'flywheel', 'exact'): x, y = curves(rows, arm, 'loss'); band(A, x, y, COL[arm], NAME[arm])
    x, y = curves(load('S_arms_scalar')[1], 'scalar', 'loss'); band(A, x, y, COL['practice'], 'Practice with one verdict per sample', ls='--')
    x, y = curves(rows, 'practice', 'fix1'); band(A, x, y, COL['practice'], "Practice, writer with the world's token rows", ls=':')
    A.set_xscale('log'); A.set_yscale('log'); A.set_ylim(0.007, 30); plain(A, [0.01, 0.03, 0.1, 0.3, 1]); A.set_xlabel('samples used after Watching (teacher and own counted alike)'); A.set_ylabel('population loss, nats'); A.set_title('(a) After Watching: which samples still help'); A.legend(loc='upper right')
    for arm in ('practice', 'twin', 'twin_live'): x, y = curves(rows, arm, 'loss'); band(B, x, y, COL[arm], NAME[arm] + ('' if arm == 'practice' else ', weight r - 1'))
    for arm, ls in (('twin_iw', ':'), ('own_iw', '--')): x, y = curves(rows, arm, 'loss'); band(B, x, y, COL[arm], NAME[arm] + ', weight r', ls=ls)
    B.set_xscale('log'); B.set_yscale('log'); B.set_ylim(0.15, 400); plain(B, [0.2, 0.5, 1, 3, 10, 30]); B.set_xlabel('samples used after Watching'); B.set_ylabel('population loss, nats'); B.set_title('(b) Foreign strings judged by their own shares'); B.legend(loc='upper left')
    x, y = curves(rows, 'readcredit', 'loss'); band(C, x, y, COL['readcredit'], 'own samples')
    for arm, c, lab in (('twin_probe', COL['twin'], "a frozen twin's strings"), ('teacher_probe', COL['teacher'], 'fresh teacher strings'), ('rand_probe', '0.45', 'random tokens')):
        x, y = curves(probes, arm, 'loss', x=(lambda r: r['T']) if arm == 'teacher_probe' else (lambda r: r['O'] // 2)); band(C, x, y, c, lab)
    C.set_xscale('log'); C.set_yscale('log'); plain(C, [0.2, 0.3, 0.5, 1]); C.set_xlabel('strings read as probes after Watching'); C.set_ylabel('population loss, nats'); C.set_title('(c) Any string as a probe, judged against own shares'); C.legend(loc='upper left')
    x, y = curves(rows, 'relapse', 'loss'); sw = max(r['O'] for r in rows if r['arm'] == 'relapse' and r['T'] == 0)
    E.fill_between(x / 1e6, np.quantile(y, 0.25, 0), np.quantile(y, 0.75, 0), color='0.5', alpha=0.2, lw=0); E.plot(x[x <= sw] / 1e6, np.median(y, 0)[x <= sw], color=COL['flywheel'], lw=2, label='Practice with Sleep, own samples only')
    E.plot(x[x >= sw] / 1e6, np.median(y, 0)[x >= sw], color=COL['teacher'], lw=2, label='then Watching again, fresh teacher strings'); E.axvline(sw / 1e6, color='0.5', lw=1, ls=':')
    E.axhline(kl['loss_ws'], color='k', lw=1, ls='--', label='predicted fixed point of Watching'); E.set_ylim(0); E.set_xlabel('samples used after Watching (millions)'); E.set_ylabel('population loss, nats'); E.set_title('(d) Watching again undoes it'); E.legend(loc='lower right')
    save(fig, 'judged_ws_practice')


def fig_reading():
    cfg, rows = load('S_arms_r'); a = cfg['a']; pred = json.load(open(RES / 'theory.json'))
    fig, ax = plt.subplots(2, 2, figsize=(12.5, 9.2), constrained_layout=True); A = ax[0, 0]
    for l in (2, 3):
        for arm, ls in (('practice', '-'), ('teacher', '--')): x, y = curves(rows, arm, strength(l, a)); band(A, x, y, LEVEL[l - 1], f'level {l}, ' + ('Practice' if arm == 'practice' else 'fresh teacher strings'), ls=ls)
    A.axhline(1, color='k', lw=1, ls=':'); A.set_xscale('log'); A.set_xlabel('samples used after Watching'); A.set_ylabel("strength of the rule written / the world's"); A.set_title('(a) The writer: deep rules at nearly full strength'); A.set_ylim(top=1.5); A.legend(loc='upper left')
    arms = (('teacher', 'teacher'), ('flywheel', 'flywheel'), (('practice', 'practice+sleep'), 'practice')); lab = dict(teacher='fresh teacher strings, classic wake-sleep', flywheel='Practice with Sleep', practice='Practice with the reader frozen, then Sleep alone')
    for P, key, t, yl in zip(ax.ravel()[1:], ('read3', 'mi3', 'll3'), ('(b) The reader: level 3 read right more often', '(c) ... with more information', '(d) ... and too sure of itself'),
                             ('fidelity of the level-3 class read from a teacher string', 'information of the read state on the true class, nats', 'log probability the reader gives the true class')):
        for arm, c in arms: x, y = curves(rows, arm, key); band(P, x, y, COL[c], lab[c])
        P.set_xscale('log'); P.set_xlabel('samples used after Watching'); P.set_ylabel(yl); P.set_title(t)
    for P, k in ((ax[0, 1], 'read'), (ax[1, 1], 'll')):
        P.axhline(pred[f'{k}_before'][2], color='k', lw=1, ls='--', label='predicted: calibrated reader of classic wake-sleep'); P.axhline(pred[f'{k}_after'][2], color='k', lw=1, ls='-.', label="predicted: reader that has taken over the world's rules")
    ax[0, 1].set_ylim(top=0.53); ax[0, 1].legend(loc='upper left'); ax[1, 1].set_ylim(top=-0.6); ax[1, 1].legend(loc='upper left')
    save(fig, 'judged_ws_reading')


def fig_frontier():
    cfg, rows = load('S_arms_early'); a = cfg['a']; _, probes = load('S_arms_early_probe')
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 5.2), constrained_layout=True); arms = (('teacher', 'teacher'), (('practice', 'practice+sleep'), 'practice'), ('flywheel', 'flywheel'), ('readcredit', 'readcredit'), ('exact', 'exact'))
    lab = dict(NAME, practice='Practice with the reader frozen, then Sleep alone')
    for arm, c in arms:
        for A, key in zip(ax, ('loss', strength(3, a), 'read3')): x, y = curves(rows, arm, key); band(A, x, y, COL[c], lab[c])
    for A, key in zip(ax, ('loss', strength(3, a), 'read3')): x, y = curves(probes, 'teacher_probe', key); band(A, x, y, COL['teacher'], 'fresh teacher strings as probes, judged against own shares', ls='--')
    for A, key in zip(ax, ('loss', strength(3, a), 'read3')): x, y = curves(load('S_arms_early_scalar')[1], 'scalar', key); band(A, x, y, COL['practice'], 'Practice with one verdict per sample, reader frozen', ls='--')
    for A, t, yl in zip(ax, ('(a) Loss', '(b) The rule nobody writes yet', '(c) ... and how it comes to be read'), ('population loss, nats', "strength of the level-3 rule written / the world's", 'fidelity of the level-3 class read from a teacher string')):
        A.set_xscale('log'); A.set_xlabel('samples used after the early checkpoint'); A.set_ylabel(yl); A.set_title(t)
    ax[0].set_yscale('log'); ax[0].set_ylim(0.008, 4); plain(ax[0], [0.01, 0.03, 0.1, 0.3, 1, 3]); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc='outside lower center', ncols=2)
    save(fig, 'judged_ws_frontier')


def sina(ax, pos, v, color, h, rng):
    """Dots of every seed spread within the density of the values (kernel width h in axis units), the outline behind, and a box from the
    smallest to the largest value with the median across it and ticks at the quartiles."""
    v = np.asarray(v); kde = lambda y: np.exp(-0.5 * ((np.asarray(y)[:, None] - v[None]) / h) ** 2).mean(1); grid = np.linspace(v.min() - 3 * h, v.max() + 3 * h, 200)
    top = max(kde(grid).max(), 1e-12); half = lambda y: 0.36 * kde(y) / top
    ax.fill_betweenx(grid, pos - half(grid), pos + half(grid), color=color, alpha=0.15, lw=0)
    ax.scatter(pos + rng.uniform(-1, 1, len(v)) * half(v), v, color=color, alpha=0.8, zorder=3)
    ax.add_patch(plt.Rectangle((pos - 0.4, v.min()), 0.8, v.max() - v.min(), fill=False, edgecolor='0.3')); ax.plot([pos - 0.4, pos + 0.4], [np.median(v)] * 2, color='0.3')
    for q in np.quantile(v, [0.25, 0.75]): ax.plot([pos - 0.4, pos - 0.3], [q, q], color='0.3'); ax.plot([pos + 0.3, pos + 0.4], [q, q], color='0.3')


def fig_sharp():
    """The control: a factor on the reader's logits (a sharper code handed up) in place of Practice."""
    cfg, rows = load('S_arms_r'); _, sh = load('S_arms_sharp'); _, hard = load('S_arms_hard'); kl = json.load(open(RES / 'theory.json')); _, w0 = load('S_watch'); _, w1 = load('H_watch'); _, tp = load('S_temper')
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 5.6), constrained_layout=True, width_ratios=[1, 1, 1.15]); A, B, C = ax
    for src, arm, c, ls, lab in ((rows, 'teacher', 'teacher', '-', 'fresh teacher strings, classic code'), (sh, 'teacher', 'teacher', '--', 'fresh teacher strings, logits x 2 above level 1'), (hard, 'teacher', 'teacher', ':', 'fresh teacher strings, logits x 16 at every level'),
                                 (rows, 'practice', 'practice', '-', 'Practice, classic code'), (sh, 'practice', 'practice', '--', 'Practice, logits x 2 above level 1')):
        x, y = curves(src, arm, 'loss'); band(A, x, y, COL[c], lab, ls=ls)
    A.axhline(kl['sharp']['2 above level 1']['loss'], color='k', lw=1, ls='-.', label='predicted for logits x 2 if every state kept its share of each error')
    A.set_xscale('log'); A.set_yscale('log'); A.set_ylim(0.15, 4); plain(A, [0.2, 0.3, 0.5, 1]); A.set_xlabel('samples used after Watching (teacher and own counted alike)'); A.set_ylabel('population loss, nats'); A.set_title('(a) After Watching: a sharper code instead of Practice'); A.legend(loc='upper left')
    X = lambda r: r['T']
    for src, ls, lab in ((w0, '-', 'classic code'), (w1, '--', 'logits x 2 above level 1')): x, y = curves(src, 'watch', 'loss', X); band(B, x, y, COL['teacher'], lab, ls=ls)
    for v in kl['loss_flat_above'] + [kl['loss_ws']]: B.axhline(v, color='k', lw=1, ls='--')
    B.plot([], [], color='k', lw=1, ls='--', label='predicted plateaus of the classic code'); B.set_xscale('log'); B.set_yscale('log'); B.set_ylim(0.3, 40); plain(B, [0.5, 1, 2, 5, 10]); B.set_xlabel('teacher strings seen'); B.set_ylabel('population loss, nats'); B.set_title('(b) Watching from a blank start'); B.legend(loc='upper right')
    end = lambda arm: curves(rows, arm, 'read3')[1][:, -1]; rng = np.random.default_rng(0); pred = kl
    groups = (('Watching', [r['read3'] for r in tp if r['arm'] == 'calibrated'], COL['teacher']), ('Watching,\nlogits x\nfactor', [r['read3'] for r in tp if r['arm'] == 'matched'], COL['teacher']),
              ('Watching,\nmost\nprobable\nstate', [r['read3'] for r in tp if r['arm'] == 'most probable'], COL['teacher']), ('Practice,\nthen\nSleep', end('practice+sleep'), COL['practice']), ('Practice\nwith\nSleep', end('flywheel'), COL['flywheel']))
    for i, (lab, v, c) in enumerate(groups): sina(C, i, v, c, 0.05 * 0.3, rng)
    C.axhline(pred['read_before'][2], color='k', lw=1, ls='--', label='predicted: calibrated reader'); C.axhline(pred['read_after'][2], color='k', lw=1, ls='-.', label="predicted: reader that assumes the world's fidelity")
    C.set_xticks(range(len(groups))); C.set_xticklabels([g[0] for g in groups]); C.set_ylim(0.15, 0.5); C.set_ylabel('fidelity of the level-3 class read from a teacher string'); C.set_title('(c) How level 3 is read from teacher strings'); C.legend(loc='upper left')
    save(fig, 'judged_ws_sharp')


def fig_reweighted():
    """The cure from the literature: several weighted readings of every teacher string (reweighted wake-sleep), next to Practice and before it."""
    cfg, rows = load('S_arms_r'); _, rw = load('S_arms_rws'); _, stored = load('S_arms_rwsst'); _, early = load('S_arms_early'); _, erw = load('S_arms_early_rws'); a = cfg['a']
    fig, ax = plt.subplots(2, 3, figsize=(16.5, 11), constrained_layout=True); (A, B, C), (E, F, G) = ax; RAMP = {4: '#b9a9f3', 16: '#6a4ce2', 64: '#2f1a8a'}
    reads = lambda P, src='T': (lambda r: P * r[src] + r['O'])                     # every reading of a teacher string (T fresh, S stored), and every own sample once
    for P_, key, X in ((A, 'loss', None), (B, strength(3, a), None), (C, strength(3, a), 'reads')):
        x, y = curves(rows, 'teacher', key); band(P_, x, y, COL['teacher'], 'one reading (classic wake-sleep)')
        for P in (4, 16, 64): x, y = curves(rw, f'rws{P}', key, **(dict(x=reads(P)) if X else {})); band(P_, x, y, RAMP[P], f'{P} weighted readings')
        x, y = curves(rw, 'rwsww16', key, **(dict(x=reads(16)) if X else {})); band(P_, x, y, RAMP[16], '16, the reader learns from them too (no own sample)', ls='--')
        if X: x, y = curves(stored, 'rwsstww16', key, x=reads(16, 'S')); band(P_, x, y, RAMP[16], '16, stored strings only (no fresh string, no own sample)', ls=':')
        x, y = curves(rows, 'practice', key); band(P_, x, y, COL['practice'], 'Practice (own samples, one reading each)')
        if not X: x, y = curves(rows, 'exact', key); band(P_, x, y, COL['exact'], 'exact posterior')
        P_.set_xscale('log')
    A.set_yscale('log'); A.set_ylim(0.007, 60); plain(A, [0.01, 0.03, 0.1, 0.3, 1]); A.set_ylabel('population loss, nats'); A.legend(loc='upper right')
    for P_ in (B, C): P_.set_ylim(0, 2.1); P_.set_ylabel("strength of the level-3 rule written / the world's"); P_.legend(loc='upper left')
    A.set_xlabel('samples used after Watching (teacher and own counted alike)'); A.set_title('(a) Loss, against samples'); B.set_xlabel('samples used after Watching'); B.set_title('(b) The deepest rule, against samples')
    C.set_xlabel('strings read after Watching'); C.set_title('(c) The deepest rule, against strings read')
    for src, arm, c, lab in ((early, 'teacher', COL['teacher'], 'one reading (classic wake-sleep)'), (erw, 'rws16', RAMP[16], '16 weighted readings'), (early, 'practice', COL['practice'], 'Practice, reader frozen'), (early, 'flywheel', COL['flywheel'], 'Practice with Sleep')):
        x, y = curves(src, arm, strength(3, a)); band(E, x, y, c, lab)
    E.set_xscale('log'); E.set_ylim(top=1.45); E.set_xlabel('samples used after the early checkpoint'); E.set_ylabel("strength of the level-3 rule written / the world's"); E.set_title('(d) At a level that is not written yet'); E.legend(loc='upper left')
    for P_, key in ((F, 'loss'), (G, strength(3, a))):                             # Practice after Watching with 1, 4 and 16 readings; thin lines: where that Watching ends if it goes on
        x, y = curves(rows, 'practice', key); band(P_, x, y, COL['practice'], 'Practice after Watching with one reading')
        for P, ls in ((4, '--'), (16, ':')):
            _, two = load(f'S_arms_rws{P}prac'); switch = max(r['T'] for r in two)
            x, y = curves(two, f'rws{P}_practice', key, x=lambda r: r['O'] - r['T'], sel=lambda r: r['T'] == switch); band(P_, x, y, COL['practice'], f'Practice after Watching with {P} weighted readings', ls=ls)
        for src, arm, c, lab in ((rows, 'teacher', COL['teacher'], 'one reading goes on'), (rw, 'rws4', RAMP[4], '4 readings go on'), (rw, 'rws16', RAMP[16], '16 readings go on')):
            x, y = curves(src, arm, key); P_.axhline(np.median(y[:, -1]), color=c, lw=1.2, label=lab)
        P_.set_xscale('log'); P_.set_xlabel('own samples of Practice')
    F.set_yscale('log'); F.set_ylim(0.007, 60); plain(F, [0.01, 0.03, 0.1, 0.3, 1]); F.set_ylabel('population loss, nats'); F.set_title('(e) Practice after Watching with several readings'); F.legend(loc='upper right')
    G.set_ylim(0, 2.1); G.set_ylabel("strength of the level-3 rule written / the world's"); G.set_title('(f) The deepest rule in the same runs'); G.legend(loc='upper left')
    save(fig, 'judged_ws_reweighted')


def fig_depth4():
    """A tree of four levels (40 groups), learners placed at the fixed point of classic wake-sleep: several readings against Practice."""
    cfg, rows = load('F4_arms'); rows = rows + load('F4_arms_rws64')[1]; a = cfg['a']; RAMP = {4: '#b9a9f3', 16: '#6a4ce2', 64: '#2f1a8a'}     # the arm with 64 readings ran as a job of its own
    fig, ax = plt.subplots(1, 4, figsize=(20.5, 6), constrained_layout=True)
    arms = [('teacher', COL['teacher'], 'one reading (classic wake-sleep)')] + [(f'rws{P}', RAMP[P], f'{P} weighted readings') for P in (4, 16, 64)] + [('practice', COL['practice'], 'Practice, reader frozen'), ('flywheel', COL['flywheel'], 'Practice with Sleep'), ('exact', COL['exact'], 'exact posterior')]
    for P_, key, title in zip(ax, ('loss', strength(2, a), strength(3, a), strength(4, a)), ('(a) Loss', '(b) Rule of level 2', '(c) Rule of level 3', '(d) Rule of level 4')):
        for arm, c, lab in arms: x, y = curves(rows, arm, key); band(P_, x, y, c, lab)
        P_.set_xscale('log'); P_.set_xlabel('samples used after Watching'); P_.set_title(title)
        if key == 'loss': P_.set_yscale('log'); plain(P_, [0.03, 0.1, 0.3, 1, 2]); P_.set_ylabel('population loss, nats')
        else: P_.set_ylim(-0.05, 1.1); P_.set_ylabel("strength of the rule written / the world's")
    fig.legend(*ax[0].get_legend_handles_labels(), loc='outside lower center', ncols=7)                                                  # one legend for the four panels
    save(fig, 'judged_ws_depth4')


def fig_mix():
    cfg, rows = load('M_mix'); fs = sorted({r['f'] for r in rows}); grid = np.geomspace(1e5, cfg['p_mix'], 15)
    def table(j):
        Z = np.full((len(fs), len(grid)), np.nan)
        for i, f in enumerate(fs):
            x, y = curves(rows, 'mix', 'loss', sel=lambda r: r['f'] == f and r['judged'] == j); Z[i] = np.interp(np.log(grid), np.log(x), np.median(y, 0))
        return Z
    Z0, Z1 = table(0), table(1); fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.0), constrained_layout=True); lo, hi = np.log10(min(Z0.min(), Z1.min())), np.log10(max(Z0.max(), Z1.max()))
    for A, Z, t in ((ax[0], Z0, '(a) Classic wake-sleep'), (ax[1], Z1, '(b) With the verdict on every own sample')):
        im = A.pcolormesh(np.arange(len(grid) + 1), np.arange(len(fs) + 1), np.log10(Z), cmap='Blues', vmin=lo, vmax=hi); A.set_title(t)
    cb = fig.colorbar(im, ax=ax[:2]); cb.set_label('population loss, nats'); tk = [v for v in (0.3, 0.5, 1, 2, 5) if lo <= np.log10(v) <= hi]; cb.set_ticks(np.log10(tk)); cb.set_ticklabels([str(v) for v in tk])
    d = np.log2(Z1 / Z0); m = np.abs(d).max(); cmap = matplotlib.colors.LinearSegmentedColormap.from_list('div', ['#257de0', '#efefef', '#ec4647'])
    im = ax[2].pcolormesh(np.arange(len(grid) + 1), np.arange(len(fs) + 1), d, cmap=cmap, vmin=-m, vmax=m); ax[2].set_title('(c) Ratio of the two'); cb = fig.colorbar(im, ax=ax[2]); cb.set_label('log2 of loss with the verdict / without')
    frac = {0.125: '1/8', 0.25: '1/4', 0.5: '1/2', 0.75: '3/4', 0.875: '7/8'}
    for A in ax:
        A.set_xticks(np.arange(len(grid))[::2] + 0.5); A.set_xticklabels([f'{g / 1e6:.2g}' for g in grid[::2]]); A.set_yticks(np.arange(len(fs)) + 0.5); A.set_yticklabels([frac[f] for f in fs])
        A.set_xlabel('samples in total (millions)'); A.set_ylabel('share of own samples')
    save(fig, 'judged_ws_mix'); return fs, grid, Z0, Z1


def numbers():
    """Medians and ranges over seeds: at the start, where the median loss is lowest, and at the end of every arm."""
    keys = ('valid2', 'valid3', 'valid4', 'read2', 'read3', 'read4', 'mi2', 'mi3', 'll2', 'll3', 'fix1', 'fix2', 'fix3', 'rowsd1')
    for name in ('F_arms', 'S_arms_r', 'S_arms_probe', 'S_arms_early', 'S_arms_early_probe', 'S_arms_sharp', 'S_arms_hard', 'H_arms', 'S_temper', 'S_temper_early', 'S_arms_scalar', 'S_arms_early_scalar', 'S_arms_argmax', 'S_arms_early_thin', 'S_arms_rws', 'S_arms_early_rws', 'S_arms_rwsst', 'S_arms_rws4prac', 'S_arms_rws16prac', 'F4_arms', 'F4_arms_rws64', 'S_surface'):
        if not (RES / f'{name}.jsonl').exists(): continue
        cfg, rows = load(name); print(f'== {name}')
        if name == 'S_surface':
            for k in ('single', 'pair', 'classes1', 'classes2'): v = np.array([r[k] for r in rows]); print(f'  {k}: median {np.median(v):.2f}, range {v.min():.2f} to {v.max():.2f}')
            continue
        count = (lambda r: r['T'] + r['O'] + r['S']) if 'S' in rows[0] else (lambda r: r['T'] + r['O'])      # files written after 11 Dec, 07:45 also count stored strings read again
        for arm in dict.fromkeys(r['arm'] for r in rows):
            x, y = curves(rows, arm, 'loss', x=count); m = np.median(y, 0); i = int(m.argmin())
            for j, tag in ((0, 'start'), (i, 'lowest'), (len(x) - 1, 'end')):
                out = f'  {arm:15s} {tag:6s} n={y.shape[0]:2d} samples {x[j]:>9d}  loss {m[j]:.3f} [{y[:, j].min():.3f}, {y[:, j].max():.3f}]'
                for k in keys:
                    if k in rows[1]: out += f'  {k} {np.median(curves(rows, arm, k, x=count)[1][:, j]):.3f}'
                print(out)


if __name__ == '__main__':
    numbers()
    for f in (fig_watching, fig_practice, fig_reading, fig_frontier, fig_mix, fig_sharp, fig_reweighted, fig_depth4): f()
