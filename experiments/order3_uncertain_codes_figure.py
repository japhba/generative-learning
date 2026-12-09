"""Figures for tex/order3_uncertain_codes.tex from the results of order3_uncertain_codes.py and order3_uncertain_codes_sampled.py."""
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

RES = Path('/nfs/gatsbystor/jbauer/generative-learning/results/order3_uncertain_codes'); FIG = Path(__file__).resolve().parent.parent / 'tex' / 'figures'
COL = dict(means='#257de0', sampled='#f47230', sleepstring='#00b894', wake='#00b894', pracN='#6a4ce2', pracR='#ec4647', exact='#444444', twinread='#999999', pracN0='#999999', mixWR='#999999')
NAME = dict(means='Watching, mean code', sampled='Watching, sampled code, reader from Sleep on the writing state', sleepstring='Watching, sampled code, reader from Sleep on own strings', wake='Watching, sampled code, reader from Sleep on own strings',
            exact='Watching, exact posterior', pracN='Practice N: own strings as negatives', pracR='Practice R: verdict, credit at the writing state', twinread="rule R on a twin's strings, credit where they are read",
            pracN0='rule N with rule-free negatives', mixWR='half teacher strings read, half Practice R')
SHORT = dict(means='mean code', sampled='sampled code, reader from Sleep on the writing state', sleepstring='sampled code, reader from Sleep on own strings')
MARK = dict(means='o', sampled='s', sleepstring='^', wake='^', exact='D', pracN='v', pracR='P', twinread='x', pracN0='x', mixWR='+')
def check(fig, name):
    fig.canvas.draw(); r = fig.canvas.get_renderer(); W, H = fig.canvas.get_width_height()
    for ax in fig.axes:
        leg = ax.get_legend(); title = ax.get_title()[:3]
        if leg is not None:
            bb = leg.get_window_extent(r); n = 0
            for ln in ax.lines:
                xy = ax.transData.transform(np.column_stack([np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)])) if len(ln.get_xdata()) else np.zeros((0, 2)); xy = xy[np.isfinite(xy).all(1)]
                if len(xy) > 1: xy = np.concatenate([np.linspace(a, b, 20) for a, b in zip(xy[:-1], xy[1:])])
                n += int(((xy[:, 0] > bb.x0) & (xy[:, 0] < bb.x1) & (xy[:, 1] > bb.y0) & (xy[:, 1] < bb.y1)).sum())
            print(f'  {name} {title}: line points under the legend: {n}; legend inside axes: {ax.get_window_extent(r).contains(bb.x0, bb.y0) and ax.get_window_extent(r).contains(bb.x1, bb.y1)}')
        for t in ax.texts:
            b = t.get_window_extent(r); inside = b.x0 >= 0 and b.y0 >= 0 and b.x1 <= W and b.y1 <= H; ab = ax.get_window_extent(r)
            print(f'  {name} {title}: text "{t.get_text()[:30]}" inside figure: {inside}; inside axes: {ab.x0 <= b.x0 and b.x1 <= ab.x1 and ab.y0 <= b.y0 and b.y1 <= ab.y1}' + ('' if leg is None else f'; overlaps legend: {leg.get_window_extent(r).overlaps(b)}'))
def save(fig, name):
    check(fig, name); r = fig.canvas.get_renderer(); boxes = [(t.get_text()[:25], t.get_window_extent(r)) for ax in fig.axes for t in ax.texts + [ax.title, ax.xaxis.label, ax.yaxis.label]] + [(f'legend {i}', l.get_window_extent(r)) for i, l in enumerate([ax.get_legend() for ax in fig.axes if ax.get_legend()] + fig.legends)]
    W, H = fig.canvas.get_width_height(); print(f'  {name}: overlapping labels:', [(a, b) for i, (a, A) in enumerate(boxes) for b, B in boxes[i + 1:] if A.overlaps(B)], '; outside the figure:', [a for a, A in boxes if A.x0 < 0 or A.y0 < 0 or A.x1 > W or A.y1 > H])
    for ext in ('png', 'svg'): fig.savefig(FIG / f'{name}.{ext}', transparent=ext == 'svg')
    print(FIG / f'{name}.png')

def main_figure():
    scan = [r for r in json.load(open(RES / 'scan.json')) if r['a'] == 1.0]; kap = np.array([r['kappa'] for r in scan]); dep = json.load(open(RES / 'depth.json'))
    fig, ax = plt.subplots(2, 2, figsize=(13, 9.5), constrained_layout=True)
    # (a) the trap
    A = ax[0, 0]
    for arm in ['means', 'sleepstring', 'sampled']:
        te = np.array([r[arm]['t_end'] for r in scan]); ts = np.array([np.nan if r[arm]['t_star'] is None else r[arm]['t_star'] for r in scan]); has = te > 0
        A.plot(kap[has], te[has], color=COL[arm], lw=2, label=SHORT[arm])
        if arm != 'sampled':
            A.plot(kap[has], ts[has], color=COL[arm], lw=2, ls='--'); kc = kap[has].max(); A.plot([kc, kc], [ts[has][-1], te[has][-1]], color=COL[arm], lw=2); A.plot(kap[~has], 0 * kap[~has], color=COL[arm], lw=2)
    A.plot(kap[kap < 0.2], np.tanh(kap / (1 - kap)**3)[kap < 0.2], color='0.5', lw=1, ls=':', label=r'$s^*=\kappa/(1-\kappa)^3a^3$')
    A.axhline(1, color=COL['exact'], lw=2, label='exact posterior, Practice N and R')
    A.plot([], [], color='0.3', lw=2, ls='--', label='edge of the trap: below it, back to zero')
    A.set_xlim(0, 0.4); A.set_ylim(-0.02, 1.04); A.set_xlabel(r"doubt of the code below, $\kappa$"); A.set_ylabel(r'written correlation of a child with its state, $t$'); A.set_title('(a) One-pass Watching: where the deep amplitude ends')
    # (b) time to the rule
    B = ax[0, 1]
    for arm in ['exact', 'pracN', 'pracR']:
        t = np.array([np.nan if r[arm]['t90'] is None else r[arm]['t90'] for r in scan]); B.plot(kap, t, color=COL[arm], lw=2, label=NAME[arm])
    t0 = scan[0]['pracR']['t90']
    for n, ls in [(3, ':'), (6, '-.')]: B.plot(kap, t0 * (1 - kap)**-n, color='0.5', lw=1, ls=ls, label=rf'$\propto(1-\kappa)^{{-{n}}}$')
    for arm in ['means', 'sleepstring']: kc = max(r['kappa'] for r in scan if r[arm]['t_end'] > 0); B.axvline(kc, color=COL[arm], lw=1, ls='--')
    B.set_yscale('log'); B.set_xlim(0, 0.8); B.set_xlabel(r"doubt of the code below, $\kappa$"); B.set_ylabel('time from $s=0.1$ to 90 % of the rule'); B.set_title('(b) Time to learn the level')
    # (c) certainty along the hierarchy
    C = ax[1, 0]; km = dep['kappa_map']; sel = [m for m in km if round(m['phi'], 2) in (0.6, 0.7, 0.75, 0.77, 0.8, 0.85, 0.9, 0.95)]; blues = plt.get_cmap('Blues')(np.linspace(0.35, 1, len(sel)))
    for m, col in zip(sel, blues):
        C.plot(1 + np.arange(len(m['sampled'])), m['sampled'], color=col, lw=2); C.plot(1 + np.arange(len(m['kappa'])), m['kappa'], 'o', color=col)
    C.axhline(0.2, color='0.5', lw=1, ls='--')
    C.set_xlabel('level of the code'); C.set_ylabel(r'doubt of the one-pass code, $\kappa_l$'); C.set_title('(c) Depth: doubt of the code in the three-letter hierarchy')
    # (d) per level: who learns it, and how fast Practice R is
    D = ax[1, 1]; phis = [0.6, 0.7, 0.8, 0.85, 0.9]; cols = plt.get_cmap('Blues')(np.linspace(0.35, 1, len(phis)))
    for phi, col in zip(phis, cols):
        rows = [r for r in dep['depth'] if r['phi'] == phi and 'arms' in r]; lev = np.array([r['child_level'] + 1 for r in rows]); t = np.array([np.nan if r['arms']['pracR']['t90'] is None else r['arms']['pracR']['t90'] for r in rows]); ok = np.array([r['arms']['means']['s_end'] > 0 for r in rows])
        D.plot(lev, t, color=col, lw=2); D.plot(lev[ok], t[ok], 'o', color=col); D.annotate(rf"$\kappa_1$ = {rows[0]['kappa']:.2f}", (lev[-1], t[-1]), xytext=(8, 0), textcoords='offset points', va='center', color='0.2'); D.plot(lev[~ok], t[~ok], 'o', color=col, mfc='white', mew=2)
    D.plot([], [], 'o', color='0.3', label='mean-code Watching has a learned state'); D.plot([], [], 'o', color='0.3', mfc='white', mew=2, label='it has none')
    D.set_yscale('log'); D.set_xticks(sorted({r['child_level'] + 1 for r in dep['depth'] if 'arms' in r})); D.set_xlabel('level of the group being learned'); D.set_ylabel('Practice R: time from $s=0.1$ to 90 % of the rule'); D.set_xlim(1.8, 6.1); D.set_title('(d) Depth: the trap and the rate of Practice')
    fig.legend([plt.Line2D([], [], color=COL[arm], lw=2) for arm in ['means', 'sleepstring', 'sampled', 'exact', 'pracN', 'pracR']], [NAME[arm] for arm in ['means', 'sleepstring', 'sampled', 'exact', 'pracN', 'pracR']], loc='outside lower center', ncols=2)
    save(fig, 'order3_uncertain_codes')

def flow_figure():
    fl = json.load(open(RES / 'flows.json')); sm = json.load(open(RES / 'sampled.json')); fig, ax = plt.subplots(1, 3, figsize=(18, 5.6), constrained_layout=True)
    def band(A, x, Y, arm, **kw): Y = np.array(Y); A.plot(x, np.median(Y, 0), color=COL[arm], lw=2, marker=MARK[arm], markevery=(0.015 * list(MARK).index(arm), 0.12), label=NAME[arm], **kw); A.fill_between(x, np.quantile(Y, 0.25, 0), np.quantile(Y, 0.75, 0), color=COL[arm], alpha=0.15, lw=0)
    for A, start, title in [(ax[0], 'small', '(a) Exact expected updates, weak random start'), (ax[1], 'mixture', '(b) Exact expected updates, sharp states: every triple, right and wrong')]:
        for arm in ['means', 'sampled', 'sleepstring', 'exact', 'pracN', 'pracR']:
            runs = [r for r in fl if r['kappa'] == 0.3 and r['start'] == start and r['arm'] == arm]; x = np.array([c['step'] for c in runs[0]['curve']]) * runs[0]['lr']; band(A, np.maximum(x, 0.25), [[c['kl'] / r['ref'] for c in r['curve']] for r in runs], arm)
        A.set_xscale('log'); A.set_yscale('log'); A.set_ylim(1e-4, 30); A.set_xlabel('time (updates x rate)'); A.set_ylabel('KL to the teacher / KL of a writer without the level'); A.set_title(title)
    for arm in ['means', 'sampled', 'wake', 'exact', 'pracN', 'pracR', 'twinread']:
        r = [r for r in sm if r['kappa'] == 0.3 and r['a'] == 1.0 and r['arm'] == arm][0]; band(ax[2], np.array([c['strings'] for c in r['curve']]), np.array([c['kl'] for c in r['curve']]).T, arm)
    ax[2].set_xscale('log'); ax[2].set_yscale('log'); ax[2].set_ylim(1e-4, 30); ax[2].set_xlabel('strings (teacher + own)'); ax[2].set_ylabel('KL to the teacher / KL of a writer without the level'); ax[2].set_title('(c) Sampled strings, weak random start'); h, l = ax[2].get_legend_handles_labels(); fig.legend(h, l, loc='outside lower center', ncols=2)
    save(fig, 'order3_uncertain_codes_flows')

if __name__ == '__main__': main_figure(); flow_figure()
