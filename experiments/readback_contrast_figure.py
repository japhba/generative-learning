"""Figures and the numbers for tex/readback_contrast.tex, from the JSONL files of readback_contrast.py, readback_contrast_gradient.py
and the stored arms of judged_wake_sleep.py (same checkpoints).

    python readback_contrast_figure.py
"""
import collections, json
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from judged_wake_sleep import theory
from judged_wake_sleep_figure import save, plain                                     # layout checks and plain log ticks of the earlier figures

RES = Path('/nfs/gatsbystor/jbauer/generative-learning/results/readback_contrast'); OLD = RES.parent / 'judged_wake_sleep'
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED, GRAY = '#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647', '0.45'
LEVEL = ['#84b9f3', '#4a97ea', '#1c62b8', '#0a2f63']                                  # one hue, light to dark: levels 1 to 4
A = [0.925, 0.95, 0.95, 0.95]; TOTAL = lambda r: r['T'] + r['O']; OWN = lambda r: r['O']


def load(name, root=RES):
    rows = [json.loads(l) for l in open(root / f'{name}.jsonl')]; return rows[0]['config'], rows[1:]


def curves(rows, arm, key, x=TOTAL, sel=lambda r: True):
    """x on the grid common to all seeds and the values [seed, x]."""
    by = collections.defaultdict(dict)
    for r in rows:
        if r['arm'] == arm and sel(r): by[r['seed']][x(r)] = key(r) if callable(key) else r[key]
    xs = sorted(set.intersection(*[set(d) for d in by.values()])); return np.array(xs), np.array([[by[s][v] for v in xs] for s in sorted(by)])


def band(ax, x, y, color, label=None, ls='-'):
    """Median over seeds and the band between the quartiles."""
    pos = x > 0; x, y = x[pos], y[:, pos]
    ax.fill_between(x, np.quantile(y, 0.25, 0), np.quantile(y, 0.75, 0), color=color, alpha=0.2, lw=0); ax.plot(x, np.median(y, 0), color=color, ls=ls, label=label)


def strength(l): return lambda r: ((3 * r[f'valid{l}'] - 1) / 2) / A[l - 1] ** 3


def checked(fig, name):
    """Further layout checks before saving: data cut off by the axis limits, bands and dots under a legend."""
    fig.canvas.draw(); r = fig.canvas.get_renderer(); cut, hit = [], []
    for i, ax in enumerate(fig.axes):
        (x0, x1), (y0, y1) = sorted(ax.get_xlim()), sorted(ax.get_ylim()); bb = ax.get_legend().get_window_extent(r) if ax.get_legend() else None
        for ln in ax.lines:
            if ln.get_transform() != ax.transData: continue
            x, y = [np.asarray(v, float) for v in ln.get_data()]; out = ((x < x0) | (x > x1) | (y < y0) | (y > y1)).mean()
            if out > 0: cut.append((i, ln.get_label()[:30], round(float(out), 2)))
        for col in ax.collections:
            if type(col).__name__ not in ('PolyCollection', 'PathCollection', 'FillBetweenPolyCollection'): continue          # bands and dots only (not the heat map or the color bar)
            pts = np.concatenate([pth.vertices for pth in col.get_paths()]) if len(col.get_offsets()) <= 1 else np.asarray(col.get_offsets()); pts = pts[np.isfinite(pts).all(1)]
            if not len(pts): continue
            out = ((pts[:, 1] < y0) | (pts[:, 1] > y1)).mean()
            if out > 0: cut.append((i, 'band or dots', round(float(out), 2)))
            if bb is not None:
                px = ax.transData.transform(pts[(pts[:, 0] > 0) if ax.get_xscale() == 'log' else slice(None)])
                if ((px[:, 0] > bb.x0) & (px[:, 0] < bb.x1) & (px[:, 1] > bb.y0) & (px[:, 1] < bb.y1)).any(): hit.append((i, 'band or dots'))
    spill = [i for i, ax in enumerate(fig.axes) if ax.get_legend() and not (lambda a, b: a.x0 >= b.x0 and a.x1 <= b.x1 and a.y0 >= b.y0 and a.y1 <= b.y1)(ax.get_legend().get_window_extent(r), ax.get_window_extent(r))]
    print(f'  {name}: data outside the axis limits:', cut, '; bands or dots under a legend:', hit, '; legends wider or taller than their panel:', spill); save(fig, name)


def D_gate(b): return 2 * b * (1 + b + b * b) / (1 + 2 * b ** 3) - b * (2 + b) / (1 + b + b * b)


def fig_mechanism():
    """What the loop computes: the direction of the update, the two readings it compares, the rate law, and whose trace decides."""
    grad = [json.loads(l) for l in open(RES / 'gradient_check.jsonl')][1:]; _, C = load('S_arms'); _, T = load('S_arms_trace')
    fig, ax = plt.subplots(2, 2, figsize=(12.5, 9.4), constrained_layout=True); P, Q, R, S = ax.ravel(); rng = np.random.default_rng(0)
    kinds = (('cos_wake', BLUE, 'wake step on teacher strings (classic)'), ('cos_minus_own', MAGENTA, 'minus the wake step on own samples read back'), ('cos_contrast', ORANGE, 'their difference (the update used here)'))
    for l in (1, 2, 3):
        rows = [r for r in grad if r['ck'] == 'S' and r['level'] == l]
        for j, (k, c, lab) in enumerate(kinds):
            v = np.array([r[k] for r in rows]); x0 = l + 0.22 * (j - 1)
            P.scatter(x0 + 0.05 * (rng.random(len(v)) - 0.5), v, color=c, alpha=0.6, label=lab if l == 1 else None); P.plot([x0 - 0.08, x0 + 0.08], [np.median(v)] * 2, color='k')
        P.plot([l - 0.4, l + 0.4], [np.mean([r['cos_ceiling'] for r in rows])] * 2, color='k', ls=':', label='two estimates of the exact gradient (limit set by sampling)' if l == 1 else None)
    P.axhline(0, color='0.7'); P.set_xticks([1, 2, 3]); P.set_xticklabels(['level 1 (tokens)', 'level 2', 'level 3']); P.set_ylim(-0.25, 1.45); P.set_yticks([0, 0.5, 1])
    P.set_ylabel('cosine with the likelihood gradient (exact posterior)'); P.set_title('(a) The difference points along the likelihood gradient'); P.legend(loc='upper left')
    for l in (2, 3):
        x, y = curves(C, 'contrast', f'tread{l}', OWN); band(Q, x, y, LEVEL[l - 1], f'level {l}, in teacher strings', ls='--')
        x, y = curves(C, 'contrast', f'oread{l}', OWN); band(Q, x, y, LEVEL[l - 1], f'level {l}, in own samples')
    Q.set_xscale('log'); Q.set_ylim(0, 0.8); Q.set_xlabel('own samples used in Practice'); Q.set_ylabel('strength of the rule among the classes the reader reads'); Q.set_title('(b) Practice ends when own samples read like teacher strings'); Q.legend(loc='upper left')
    th = theory(3, A[:3]); theta = lambda v: np.log((1 + 2 * v) / (1 - v)); fid = lambda t: (np.exp(t) - 1) / (np.exp(t) + 2)
    for l in (2, 3):
        x, y = curves(C, 'contrast', strength(l), OWN); band(R, x, y, LEVEL[l - 1], f'level {l}, measured')
        drive = curves(C, 'contrast', f'tread{l}', OWN)[1].mean(0) - curves(C, 'contrast', f'oread{l}', OWN)[1].mean(0); v0 = A[l - 1] * y.mean(0)[0] ** (1 / 3)
        rate = 3.0 * drive * D_gate(th['b'][l - 1]) / 81; tp = theta(v0) + np.concatenate([[0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(x / 512))])
        R.plot(x[x > 0], ((fid(tp) / A[l - 1]) ** 3)[x > 0], color='k', ls=':', label='rate law, from the two readings in (b)' if l == 2 else None)
    R.axhline(1, color='0.7'); R.set_xscale('log'); R.set_ylim(0, 1.3); R.set_xlabel('own samples used in Practice'); R.set_ylabel("strength of the rule written / the world's"); R.set_title('(c) The rule grows at the rate the two readings differ'); R.legend(loc='upper left')
    for arm, c, ls, lab in (('contrast', ORANGE, '-', 'checkpoint as it is'), ('contrast_rflat', RED, '-', "reader's level-3 table erased"), ('contrast_wflat', GREEN, '-', "writer's level-3 table erased"), ('contrast_rperm', VIOLET, '-', "reader's level-3 states renamed")):
        x, y = curves(T, arm, strength(3), OWN); x = np.where(x == 0, 2048, x); band(S, x, y, c, lab, ls)
    S.axhline(1, color='0.7'); S.set_xscale('log'); S.set_ylim(-0.1, 1.7); S.set_xlabel('own samples used in Practice (start drawn at the left edge)'); S.set_ylabel("strength of the level-3 rule written / the world's"); S.set_title("(d) The reader's trace decides what is written"); S.legend(loc='upper left')
    checked(fig, 'readback_mechanism')


def fig_sources():
    """Which strings and which states the second term needs (late checkpoint)."""
    _, C = load('S_arms'); _, old = load('S_arms_r', OLD); _, rws = load('S_arms_rws', OLD); _, pt = load('S_arms_ptwin'); _, l16 = load('S_arms_lag16')
    fig, ax = plt.subplots(1, 2, figsize=(13.5, 6.2), constrained_layout=True); P, Q = ax
    for rows, arm, c, ls, lab in ((C, 'teacher', BLUE, '-', 'fresh teacher strings, classic wake-sleep goes on'), (C, 'em', BLUE, '--', 'fresh teacher strings, reader tied, no own samples'), (C, 'cws_wrote', RED, '--', 'own samples at the states that wrote them'),
                                  (C, 'contrast', ORANGE, '-', 'own samples read back (reader frozen, no teacher strings)'), (old, 'readcredit', YELLOW, '-', 'the same as a verdict from counters (earlier study)'), (old, 'practice', VIOLET, '-', 'verdict credited where written (earlier study)'),
                                  (rws, 'rws16', GRAY, ':', 'teacher strings, 16 weighted readings each (stronger baseline)'), (old, 'exact', GREEN, ':', 'teacher strings, exact posterior (stronger baseline)')):
        x, y = curves(rows, arm, 'loss'); band(P, x, y, c, lab, ls)
    P.set_xscale('log'); P.set_yscale('log'); P.set_ylim(0.008, 60); plain(P, [0.01, 0.03, 0.1, 0.3, 1]); P.set_xlabel('samples used after Watching (teacher and own counted alike)'); P.set_ylabel('population loss, nats'); P.set_title('(a) Own samples help only as they are read back'); P.legend(loc='upper left')
    for rows, arm, c, ls, lab in ((C, 'contrast', ORANGE, '-', 'own samples, just written'), (l16, 'contrast_lag', ORANGE, '--', 'own samples written 16 batches earlier'), (C, 'contrast_lag', ORANGE, ':', 'own samples written 64 batches earlier'),
                                  (C, 'contrast_stale', RED, '-', 'samples of the own writer as it was at the checkpoint'), (C, 'contrast_twin', MAGENTA, '-', "a frozen twin's samples"), (pt, 'contrast_ptwin', MAGENTA, '--', 'samples of a twin that practices alongside'),
                                  (C, 'contrast_teacher', BLUE, '-', 'fresh teacher strings in place of own samples')):
        x, y = curves(rows, arm, 'loss'); band(Q, x, y, c, lab, ls)
    Q.set_xscale('log'); Q.set_yscale('log'); Q.set_ylim(0.15, 3000); plain(Q, [0.2, 0.5, 1, 3, 10, 30]); Q.set_xlabel('strings used in the second term after Watching'); Q.set_ylabel('population loss, nats'); Q.set_title("(b) They must be the learner's own, and recent"); Q.legend(loc='upper left')
    checked(fig, 'readback_sources')


def fig_flywheel():
    """A level nobody writes yet: early checkpoint at depth 3 (top) and the top level at depth 4 (bottom)."""
    _, E = load('Searly_arms_E'); _, Eold = load('S_arms_early', OLD); _, Erws = load('S_arms_early_rws', OLD); _, D4 = load('F4_arms'); _, Dold = load('F4_arms', OLD); _, Drws = load('F4_arms_rws64', OLD); _, Es = load('Searly_arms_E_sym'); _, D4s = load('F4_arms_sym')
    fig, ax = plt.subplots(2, 3, figsize=(15.5, 9.8), constrained_layout=True)
    top = ((Eold, 'teacher', BLUE, '-', 'fresh teacher strings, classic wake-sleep'), (E, 'contrast', ORANGE, '-', 'own samples read back, reader frozen, stored average'), (E, 'cws', AQUA, '-', 'own samples read back, reader tied to the writer, fresh teacher strings'), (Es, 'cws_sym', MAGENTA, '--', "the same with the reader on weights of its own, taking the writer's step"),
           (E, 'cws_replay', YELLOW, '-', 'the same with the stored strings re-read (no new teacher string)'), (Erws, 'rws16', GRAY, ':', 'teacher strings, 16 weighted readings (stronger baseline)'), (Eold, 'exact', GREEN, ':', 'teacher strings, exact posterior (stronger baseline)'))
    for rows, arm, c, ls, lab in top:
        for P, key in zip(ax[0], ('loss', strength(3), 'read3')): x, y = curves(rows, arm, key); band(P, x, y, c, lab, ls)
    bot = ((D4, 'teacher', BLUE, '-', None), (D4, 'contrast', ORANGE, '-', None), (D4, 'cws_frozen', ORANGE, '--', 'reader frozen, fresh teacher strings'), (D4, 'cws', AQUA, '-', None), (D4s, 'cws_sym', MAGENTA, '--', None), (D4, 'cws_sleep', VIOLET, '-', 'reader by Sleep on the own samples, fresh teacher strings'),
           (D4, 'cws_replay', YELLOW, '-', None), (Dold, 'rws16', GRAY, ':', None), (Drws, 'rws64', GRAY, '-.', 'teacher strings, 64 weighted readings (stronger baseline)'), (Dold, 'exact', GREEN, ':', None))
    for rows, arm, c, ls, lab in bot:
        for P, key in zip(ax[1][:2], ('loss', strength(4))): x, y = curves(rows, arm, key); band(P, x, y, c, lab, ls)
    P = ax[1][2]
    for arm, c, lab in (('cws', AQUA, 'reader tied'), ('cws_frozen', ORANGE, 'reader frozen')):
        x, y = curves(D4, arm, 'tread4'); band(P, x, y, c, f'in teacher strings, {lab}', '--'); x, y = curves(D4, arm, 'oread4'); band(P, x, y, c, f'in own samples, {lab}')
    for P, t, yl in zip(ax[0], ('(a) Depth 3, early checkpoint: loss', '(b) ... the level-3 rule, not written at the start', '(c) ... and how well level 3 is read'), ('population loss, nats', "strength of the level-3 rule written / the world's", 'fidelity of the level-3 class read from a teacher string')):
        P.set_xscale('log'); P.set_xlabel('samples used after the checkpoint'); P.set_ylabel(yl); P.set_title(t)
    for P, t, yl in zip(ax[1], ('(d) Depth 4: loss', '(e) ... the level-4 rule', '(f) ... and what the top level gets to see'), ('population loss, nats', "strength of the level-4 rule written / the world's", 'strength of the level-4 rule among the classes read')):
        P.set_xscale('log'); P.set_xlabel('samples used after Watching'); P.set_ylabel(yl); P.set_title(t)
    ax[0][0].set_yscale('log'); plain(ax[0][0], [0.01, 0.03, 0.1, 0.3, 1]); ax[1][0].set_yscale('log'); plain(ax[1][0], [0.03, 0.1, 0.3, 1, 3]); ax[1][2].set_ylim(-0.012, 0.095); ax[1][2].legend(loc='upper left')
    h, l = ax[0][0].get_legend_handles_labels(); h2, l2 = ax[1][0].get_legend_handles_labels(); fig.legend(h + h2, l + l2, loc='outside lower center', ncols=2)
    checked(fig, 'readback_flywheel')


def fig_mix():
    """Blank start: population loss by total samples and own share (depth 3), and the levels one by one (depth 3 and 4)."""
    _, B = load('B_mix'); _, B4 = load('B4_mix'); fig, ax = plt.subplots(2, 2, figsize=(13, 9.6), constrained_layout=True); P, Q, R, S = ax.ravel()
    cells = [('em', 0.0)] + [('cws', f) for f in (0.125, 0.25, 0.5, 0.75, 0.875)]; grid = []
    for arm, f in cells: x, y = curves(B, arm, 'loss', sel=lambda r, f=f: r['f'] == f); grid.append(np.median(y, 0))
    grid = np.array(grid); edges = np.sqrt(x[:-1] * x[1:]); edges = np.concatenate([[x[0] ** 2 / edges[0]], edges, [x[-1] ** 2 / edges[-1]]])
    im = P.pcolormesh(edges, np.arange(len(cells) + 1), grid, norm=LogNorm(0.03, 8), cmap='Blues', shading='flat'); P.set_xscale('log'); P.set_yticks(np.arange(len(cells)) + 0.5); P.set_yticklabels(['0', '1/8', '1/4', '1/2', '3/4', '7/8'])
    P.set_xlabel('total samples (teacher and own)'); P.set_ylabel('share of own samples'); P.set_title('(a) Depth 3 from a blank start: population loss'); fig.colorbar(im, ax=P, label='population loss, nats (median of the seeds)')
    for l in (1, 2, 3):
        x, y = curves(B, 'cws', strength(l), sel=lambda r: r['f'] == 0.5); band(Q, x, y, LEVEL[l - 1])
        x, y = curves(B, 'em', strength(l)); band(Q, x, y, LEVEL[l - 1], ls='--')
    key = lambda n, solid, dashed: [Line2D([], [], color=LEVEL[l - 1], label=f'level {l}') for l in range(1, n + 1)] + [Line2D([], [], color='k', label=solid), Line2D([], [], color='k', ls='--', label=dashed)]
    Q.axhline(1, color='0.7'); Q.set_xscale('log'); Q.set_ylim(-0.05, 1.6); Q.set_xlabel('total samples'); Q.set_ylabel("strength of the rule written / the world's"); Q.set_title('(b) Depth 3: every level is completed instead of stalling'); Q.legend(handles=key(3, 'half own samples, read back', 'teacher strings only'), loc='upper left', ncols=2)
    x, y = curves(B4, 'ws', 'loss'); band(R, x, y, BLUE, 'classic wake-sleep'); x, y = curves(B4, 'cws', 'loss'); band(R, x, y, AQUA, 'half own samples, read back')
    R.set_xscale('log'); R.set_yscale('log'); plain(R, [0.1, 0.3, 1, 3, 10]); R.set_ylim(0.08, 150); R.set_xlabel('total samples'); R.set_ylabel('population loss, nats'); R.set_title('(c) Depth 4 from a blank start: loss'); R.legend(loc='upper right')
    for l in (1, 2, 3, 4):
        x, y = curves(B4, 'cws', strength(l)); band(S, x, y, LEVEL[l - 1])
        x, y = curves(B4, 'ws', strength(l)); band(S, x, y, LEVEL[l - 1], ls='--')
    S.axhline(1, color='0.7'); S.set_xscale('log'); S.set_ylim(-0.05, 1.6); S.set_xlabel('total samples'); S.set_ylabel("strength of the rule written / the world's"); S.set_title('(d) Depth 4: the top level is written only with the read-back'); S.legend(handles=key(4, 'half own samples, read back', 'classic wake-sleep'), loc='upper left', ncols=2)
    checked(fig, 'readback_mix')


def fig_depth():
    """Does the gain need depth? Blank start with one and two levels (runs N1, N2), and the loss at the end with one to four levels."""
    _, N1 = load('B1_mix'); _, N2 = load('B2_mix'); _, B = load('B_mix'); _, YB = load('B_mix_sym'); _, B4 = load('B4_mix'); _, Y4 = load('B4_mix_sym')
    fig, ax = plt.subplots(2, 2, figsize=(12.5, 9.4), constrained_layout=True); P, Q, R, S = ax.ravel()
    arms = (('ws', 0.5, BLUE, '-', 'classic wake-sleep'), ('em', 0., BLUE, '--', 'teacher strings only, reader tied'), ('cws', 0.5, AQUA, '-', 'half own samples, read back; reader tied'), ('cws_sym', 0.5, MAGENTA, '--', 'the same with the reader on weights of its own'))
    for arm, fr, c, ls, lab in arms:
        sel = lambda r, fr=fr: r['f'] == fr
        x, y = curves(N1, arm, 'loss', sel=sel); band(P, x, y, c, lab, ls)
        x, y = curves(N2, arm, 'loss', sel=sel); band(Q, x, y, c, ls=ls)
        x, y = curves(N2, arm, strength(2), sel=sel); band(R, x, y, c, ls=ls)
    P.set_xscale('log'); P.set_yscale('symlog', linthresh=1e-3); P.set_yticks([0, 0.001, 0.01, 0.1, 1]); P.set_yticklabels(['0', '0.001', '0.01', '0.1', '1']); P.minorticks_off(); P.set_ylim(-0.0003, 1.2)
    P.set_xlabel('total samples (teacher and own)'); P.set_ylabel('population loss, nats (linear below 0.001)'); P.set_title('(a) One level: own samples add noise and nothing else')
    Q.set_xscale('log'); Q.set_yscale('log'); plain(Q, [0.01, 0.03, 0.1, 0.3, 1, 3]); Q.set_xlabel('total samples (teacher and own)'); Q.set_ylabel('population loss, nats'); Q.set_title('(b) Two levels: teacher strings alone stall')
    law = (theory(2, A[:2])['b'][1] / A[1]) ** 3; R.axhline(1, color='0.7'); R.axhline(law, color='k', ls=':'); R.annotate('fixed point of classic wake-sleep (stall law)', (x[0], law), xytext=(2, 3), textcoords='offset points', va='bottom')
    R.set_xscale('log'); R.set_ylim(-0.05, 1.15); R.set_xlabel('total samples (teacher and own)'); R.set_ylabel("strength of the level-2 rule written / the world's"); R.set_title('(c) Two levels: the top rule')
    src = {'ws': (N1, N2, B, B4), 'em': (N1, N2, B, None), 'cws': (N1, N2, B, B4), 'cws_sym': (N1, N2, YB, Y4)}
    for j, (arm, fr, c, ls, lab) in enumerate(arms):
        d = [(k + 1, curves(rows, arm, 'loss', sel=lambda r, fr=fr: r['f'] == fr)[1][:, -1]) for k, rows in enumerate(src[arm]) if rows is not None]
        xs = np.array([k for k, _ in d]) + 0.05 * (j - 1.5); q = np.array([np.quantile(v, (0.25, 0.5, 0.75)) for _, v in d]); S.errorbar(xs, q[:, 1], yerr=[q[:, 1] - q[:, 0], q[:, 2] - q[:, 1]], color=c, ls=ls, marker='o')
    S.set_yscale('log'); plain(S, [0.0001, 0.001, 0.01, 0.1, 1]); S.set_ylim(2e-5, 6); S.set_xticks([1, 2, 3, 4]); S.set_xlabel('levels of the tree'); S.set_ylabel('population loss at the end, nats'); S.set_title('(d) The gain opens with depth')
    h, l = P.get_legend_handles_labels(); fig.legend(h, l, loc='outside lower center', ncols=2)
    checked(fig, 'readback_depth')


def numbers():
    """The numbers quoted in the note and in READBACK_CONTRAST_RESULTS.md (means over seeds unless said otherwise)."""
    out = {}; m = lambda rows, arm, key, x=TOTAL, **kw: (lambda xy: (xy[0], xy[1].mean(0), xy[1]))(curves(rows, arm, key, x, **kw))
    def arm_summary(rows, arm, D, x=TOTAL, **kw):
        xs_, L, full = m(rows, arm, 'loss', x, **kw); i = int(L.argmin()); d = dict(start=L[0], lowest=L[i], lowest_at=int(xs_[i]), end=L[-1], end_at=int(xs_[-1]), end_median=float(np.median(full[:, -1])), end_max=float(full[:, -1].max()))
        for l in range(2, D + 1): r = m(rows, arm, strength(l), x, **kw); d[f'rule{l}_start'], d[f'rule{l}_end'], d[f'rule{l}_share_above_half'] = r[1][0], r[1][-1], float((r[2][:, -1] > 0.5).mean())
        for l in range(2, D + 1): d[f'read{l}_start'], d[f'read{l}_end'] = (lambda r: (r[1][0], r[1][-1]))(m(rows, arm, f'read{l}', x, **kw))
        return {k: (round(float(v), 4) if not isinstance(v, int) else v) for k, v in d.items()}
    _, C = load('S_arms'); out['C'] = {a: arm_summary(C, a, 3) for a in sorted(set(r['arm'] for r in C)) if '|' not in a}
    out['C_tied_after'] = {k: round(float(np.mean([r[k] for r in C if r['arm'] == 'contrast|tied' and r['O'] > 0])), 4) for k in ('read2', 'read3', 'mi3', 'll3')}; out['C_tied_before'] = {k: round(float(np.mean([r[k] for r in C if r['arm'] == 'contrast|tied' and r['O'] == 0])), 4) for k in ('read2', 'read3', 'mi3', 'll3')}
    out['C_as_read'] = {k: [round(float(v), 4) for v in (m(C, 'contrast', k)[1][0], m(C, 'contrast', k)[1][-1])] for k in ('tread2', 'oread2', 'tread3', 'oread3')}
    for name, key in (('S_arms_ptwin', 'C2'), ('S_arms_trace', 'T'), ('Searly_arms_E', 'E'), ('F4_arms', 'D')):
        _, rows = load(name); out[key] = {a: arm_summary(rows, a, 4 if key == 'D' else 3) for a in sorted(set(r['arm'] for r in rows)) if '|' not in a}
    _, T = load('S_arms_trace'); out['T_agree3'] = {a: [round(float(v), 4) for v in (m(T, a, 'agree3')[1][0], m(T, a, 'agree3')[1][-1])] for a in out['T']}; out['T_rule3_lowest'] = {a: round(float(m(T, a, strength(3))[1].min()), 4) for a in out['T']}
    _, D4 = load('F4_arms'); out['D_as_read4'] = {a: {k: [round(float(v), 4) for v in (m(D4, a, k)[1][0], m(D4, a, k)[1][-1])] for k in ('tread4', 'oread4', 'read3', 'read4', 'mi4')} for a in ('cws', 'cws_frozen')}
    for n in (4, 8, 16, 32): out[f'lag{n}'] = arm_summary(load(f'S_arms_lag{n}')[1], 'contrast_lag', 3)
    out['lr03'] = arm_summary(load('S_arms_lr03')[1], 'contrast', 3)
    for n in (64, 256, 1024): out[f'lr03_lag{n}'] = arm_summary(load(f'S_arms_lr03_lag{n}')[1], 'contrast_lag', 3)
    _, B = load('B_mix'); out['B'] = {f'{a}|{f}': arm_summary(B, a, 3, sel=lambda r, f=f: r['f'] == f) for a, f in sorted(set((r['arm'], r['f']) for r in B))}
    _, B4 = load('B4_mix'); out['B4'] = {a: arm_summary(B4, a, 4) for a in ('ws', 'cws')}
    for name, key in (('S_arms_sym', 'Y1'), ('Searly_arms_E_sym', 'Y2'), ('F4_arms_sym', 'Y3')):               # the reader on weights of its own
        _, rows = load(name); out[key] = {a: arm_summary(rows, a, 4 if key == 'Y3' else 3) for a in sorted(set(r['arm'] for r in rows))}
    _, YB = load('B_mix_sym'); out['Y4'] = {f'{a}|{f}': arm_summary(YB, a, 3, sel=lambda r, f=f: r['f'] == f) for a, f in sorted(set((r['arm'], r['f']) for r in YB))}
    _, YB4 = load('B4_mix_sym'); out['Y5'] = {'cws_sym': arm_summary(YB4, 'cws_sym', 4)}
    for name, key in (('S_arms_symr', 'Z1'), ('Searly_arms_E_symr', 'Z2'), ('F4_arms_symr', 'Z3')): out[key] = {'cws_sym_replay': arm_summary(load(name)[1], 'cws_sym_replay', 4 if key == 'Z3' else 3)}
    FR = (0.125, 0.25, 0.5, 0.75, 0.875); E = lambda rows, arm, fr, key='loss': round(float(np.median(curves(rows, arm, key, sel=lambda r: r['f'] == fr)[1][:, -1])), 5)                # depth 1 and 2 (tenth addition), medians at the end
    for name, key, D in (('B1_mix', 'N1', 1), ('B2_mix', 'N2', 2)):
        _, rows = load(name); out[key] = dict(em=E(rows, 'em', 0.), ws=E(rows, 'ws', 0.5), cws={str(fr): E(rows, 'cws', fr) for fr in FR}, cws_sym={str(fr): E(rows, 'cws_sym', fr) for fr in FR})
        if D == 2: out[key]['rule2'] = dict(em=E(rows, 'em', 0., strength(2)), ws=E(rows, 'ws', 0.5, strength(2)), cws=E(rows, 'cws', 0.5, strength(2)), cws_sym=E(rows, 'cws_sym', 0.5, strength(2)))
    out['N_gain_by_depth'] = [round(out['N1']['em'] - out['N1']['cws']['0.5'], 5), round(out['N2']['em'] - out['N2']['cws']['0.5'], 5), round(E(B, 'em', 0.) - E(B, 'cws', 0.5), 5), round(E(B4, 'ws', 0.5) - E(B4, 'cws', 0.5), 5)]
    grad = [json.loads(l) for l in open(RES / 'gradient_check.jsonl')][1:]
    out['gradient'] = {f"{ck}_level{l}": {k: round(float(np.mean([r[k] for r in grad if r['ck'] == ck and r['level'] == l])), 3) for k in ('cos_ceiling', 'cos_contrast', 'cos_wake', 'cos_minus_own', 'proj_contrast', 'len_exact', 'len_own', 'len_wrote')} for ck in ('S', 'Searly', 'F4') for l in range(1, 5 if ck == 'F4' else 4)}
    for name, key in (('S_arms_r', 'old_S'), ('S_arms_rws', 'old_S_rws'), ('F4_arms', 'old_F4'), ('F4_arms_rws64', 'old_F4_rws64'), ('S_arms_early', 'old_Searly'), ('S_arms_early_rws', 'old_Searly_rws')):
        _, rows = load(name, OLD); out[key] = {a: arm_summary(rows, a, 4 if 'F4' in name else 3) for a in sorted(set(r['arm'] for r in rows)) if a in ('teacher', 'sleep', 'practice', 'readcredit', 'flywheel', 'exact', 'rws4', 'rws16', 'rws64', 'twin')}
    json.dump(out, open(RES / 'numbers.json', 'w'), indent=1); print(RES / 'numbers.json')
    return out


if __name__ == '__main__':
    numbers()
    for f in (fig_mechanism, fig_sources, fig_flywheel, fig_mix, fig_depth): f()
