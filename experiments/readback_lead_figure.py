"""Is the reader ahead of the writer, and do the levels come in together? Time courses per level, for tex/readback_contrast.tex.

Tree learner, four levels, from a blank start (readback_contrast.py mix: B4_mix_sym, B4_mix), and the network at three levels (readback_net.py: P3l, P3d).
Half time of a curve: the last sample count at which it is below half of its own end value, per seed, interpolated in the log of the sample count.

    python readback_lead_figure.py     # tex/figures/readback_lead{,_net}.{png,svg}, results/readback_contrast/lead_numbers.json
"""
import json
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from readback_contrast_figure import load, curves, checked, RES, ORANGE, AQUA, LEVEL
from readback_net_figure import netload

QUANT = (('gap', ORANGE, '-', 'the rule as the reader finds it in teacher strings, beyond what it finds in own samples'), ('rule', 'k', '-', 'the writer writes the rule'),
         ('read', AQUA, '-', "the reader reads the level's class from teacher strings"))
SPAN = 'the rule shows in teacher strings as read, the writer does not write it yet (between the half times)'


def key(q, l): return (lambda r: (3 * r[f'valid{l}'] - 1) / 2) if q == 'rule' else f'{q}{l}'


def ends(y): return y[:, -3:].mean(1)


def t_half(x, y):
    """Per seed: the last sample count at which the curve is below half of its own end value, interpolated in log x."""
    out = []
    for row in y:
        thr = 0.5 * row[-3:].mean(); j = np.flatnonzero(row < thr)[-1]; out.append(float(np.exp(np.log(x[j]) + (thr - row[j]) / (row[j + 1] - row[j]) * np.log(x[j + 1] / x[j]))))
    return np.array(out)


def draw(ax, x, y, ref, color, ls):
    ax.fill_between(x, np.quantile(y, 0.25, 0) / ref, np.quantile(y, 0.75, 0) / ref, color=color, alpha=0.2, lw=0); ax.plot(x, np.median(y, 0) / ref, color=color, ls=ls)


def quart(v): return [float(np.median(v)), float(np.quantile(v, 0.25)), float(np.quantile(v, 0.75))]


def fig_lead():
    """Tree learner, four levels: per level, what the writer writes and what the reader reads, with own samples read back and under classic wake-sleep.
    The two reader-side rule strengths (teacher strings, own samples) share their read-out noise, so their difference is drawn."""
    runs = (('practice', load('B4_mix_sym')[1], 'cws_sym', '(a) Half own samples, read back: level 1'), ('classic', load('B4_mix')[1], 'ws', '(b) Classic wake-sleep: level 1')); D = 4; sel = lambda r: r['f'] == 0.5
    fig, ax = plt.subplots(2, D, figsize=(15, 7.4), constrained_layout=True, sharex=True, sharey=True); num = {}
    get = lambda rows, arm, q, l: curves(rows, arm, key(q, l), sel=sel); ref = {(q, l): float(np.median(ends(get(runs[0][1], 'cws_sym', q, l)[1]))) for q in ('rule', 'read', 'tread', 'oread') for l in range(1, D + 1) if l > 1 or q in ('rule', 'read')}
    for i, (name, rows, arm, title) in enumerate(runs):
        for l in range(1, D + 1):
            P = ax[i, l - 1]; Y = {q: get(rows, arm, q, l) for q in ('rule', 'read') + (('tread', 'oread') if l > 1 else ())}; x = Y['rule'][0]; E = {q: ends(y) for q, (_, y) in Y.items()}
            T = {q: t_half(x, y) for q, (_, y) in Y.items() if np.median(E[q]) > 0.1 * ref[q, l]}                      # a level that never comes in has no half time
            if l > 1: draw(P, x, Y['tread'][1] - Y['oread'][1], ref['tread', l], ORANGE, '-'); E['gap'] = E['tread'] - E['oread']
            draw(P, x, Y['rule'][1], ref['rule', l], 'k', '-'); draw(P, x, Y['read'][1], ref['read', l], AQUA, '-')
            num[f'{name}{l}'] = dict(end={q: quart(v) for q, v in E.items()}, half={q: quart(v) for q, v in T.items()}, **{f'{a}/{b}': quart(T[a] / T[b]) for a, b in (('rule', 'read'), ('rule', 'tread'), ('oread', 'rule')) if a in T and b in T})
            if 'tread' in T and 'rule' in T:
                a, b = np.median(T['tread']), np.median(T['rule']); P.axvspan(a, b, color='0.5', alpha=0.15, lw=0); P.annotate(f'×{np.median(T["rule"] / T["tread"]):.1f}', (np.sqrt(a * b), 1.22), ha='center', va='center')
            P.axhline(1, color='0.7'); P.set_xscale('log'); P.set_title(title if l == 1 else f'level {l}')
            if i == 1: P.set_xlabel('total samples (teacher and own)')
            if l == 1: P.set_ylabel('relative to the end value in (a)')
    ax[0, 0].set_xlim(x[x > 2e4][0], x[-1] * 1.1); ax[0, 0].set_ylim(-0.2, 1.35)
    fig.legend(handles=[Line2D([], [], color=c, ls=ls, label=lab) for _, c, ls, lab in QUANT] + [Patch(color='0.5', alpha=0.15, lw=0, label=SPAN)], loc='outside lower center', ncols=2); checked(fig, 'readback_lead'); return num


def fig_lead_net():
    """Network, three levels: written rule and reading per level; the top level with a wired and with a dense top group."""
    Lc, Dn = netload('P3l'), netload('P3d'); fig, ax = plt.subplots(1, 3, figsize=(15, 5.2), constrained_layout=True, sharey=True); P, Q, R = ax; num = {}
    ref = {(q, l): float(np.median(ends(curves(Lc, 'cws_sym', f'{q}{l}')[1]))) for q in ('rule', 'info') for l in (1, 2, 3)}
    for panel, name, arm, title in ((P, 'practice', 'cws_sym', '(a) Network, half own samples, read back'), (Q, 'classic', 'ws', '(b) Network, classic wake-sleep')):
        for l in (1, 2, 3):
            T, E = {}, {}
            for q, ls in (('rule', '-'), ('info', '--')):
                x, y = curves(Lc, arm, f'{q}{l}'); draw(panel, x, y, ref[q, l], LEVEL[l - 1], ls); E[q] = ends(y)
                if np.median(E[q]) > 0.1 * ref[q, l]: T[q] = t_half(x, y)
            num[f'{name}{l}'] = dict(end={q: quart(v) for q, v in E.items()}, half={q: quart(v) for q, v in T.items()}, **({'rule/info': quart(T['rule'] / T['info'])} if len(T) == 2 else {}))
        panel.axhline(1, color='0.7'); panel.set_xscale('log'); panel.set_xlim(1e5, x[-1] * 1.1); panel.set_xlabel('total samples (teacher and own)'); panel.set_title(title)
    for name, rows, c in (('wired', Lc, LEVEL[2]), ('dense', Dn, ORANGE)):
        for q, ls in (('rule', '-'), ('info', '--')): x, y = curves(rows, 'cws_sym', f'{q}3'); draw(R, x, y, ref[q, 3], c, ls); num[f'top_{name}_{q}'] = dict(peak=quart(y.max(1)), last=quart(y[:, -1]))
    R.axhline(1, color='0.7'); R.set_xscale('log'); R.set_xlim(1e6, x[-1] * 1.1); R.set_xlabel('total samples (teacher and own)'); R.set_title('(c) Level 3, half own samples, read back'); P.set_ylabel('relative to the end value in (a)'); P.set_ylim(-0.2, 1.35)
    fig.legend(handles=[Line2D([], [], color=LEVEL[l - 1], label=f'level {l}') for l in (1, 2, 3)] + [Line2D([], [], color=LEVEL[2], label='(c) top group wired to its three children, as in (a) and (b)'), Line2D([], [], color=ORANGE, label='(c) top group dense on all groups below'),
                        Line2D([], [], color='k', label='the writer writes the rule'), Line2D([], [], color='k', ls='--', label="the reader's unit tells the world's state (information, teacher strings)")], loc='outside lower center', ncols=3)
    checked(fig, 'readback_lead_net'); return num


if __name__ == '__main__':
    num = dict(tree=fig_lead(), net=fig_lead_net()); json.dump(num, open(RES / 'lead_numbers.json', 'w'), indent=1); print(RES / 'lead_numbers.json')
