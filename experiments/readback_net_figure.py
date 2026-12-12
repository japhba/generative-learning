"""Figures, numbers and the marks of the registered predictions for the eleventh to seventeenth additions of READBACK_CONTRAST_PROTOCOL.md:
the learner as a network (readback_net.py) and stored teacher sets (readback_contrast.py mix --N).

    python readback_net_figure.py            # tex/figures/readback_{stored,local,depth3}.{png,svg}
    python readback_net_figure.py verdicts   # predictions S, J, K and Q: held or failed, with the numbers (results/readback_net/{verdicts,numbers}.json)
The marks of E, G, W, X and H were read off the per-seed tables and are in the protocol's thirteenth to fifteenth additions.
"""
import collections, io, json, sys, tarfile
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from judged_wake_sleep import World, loglik as tree_loglik, theory
from judged_wake_sleep_figure import plain, sina
from readback_contrast_figure import load, curves, band, strength, checked, RES, A, BLUE, ORANGE, AQUA, MAGENTA, GREEN, RED, GRAY, LEVEL, TOTAL

NET = RES.parent / 'readback_net'; SETS = (256, 1024, 4096, 16384, 65536); D_FREE = 486 + 648 + 216     # free table entries of the depth-3 tree learner
ARM = dict(wake=(BLUE, '--', 'teacher strings only, reader on the writer\'s weights'), em=(BLUE, '--', 'teacher strings only, reader tied'), ws=(BLUE, '-', 'classic wake-sleep'),
           cws_sym=(MAGENTA, '-', 'half own samples, read back'), exact=(GREEN, ':', 'teacher strings only, exact posterior'), cws_sym_twin=(RED, '-', "a practicing twin's samples, read back"),
           cws_sleep=(ORANGE, '-', 'half own samples, read back; reader learns from the units that wrote'),
           rws16=(GREEN, '-', 'teacher strings only, 16 weighted readings of each'), rws4=(GREEN, '--', 'teacher strings only, 4 weighted readings of each'))
OUT = []


def say(tag, ok, text): OUT.append(dict(tag=tag, held=bool(ok), text=text)); print(f"{tag:7s} {'held  ' if ok else 'FAILED'} {text}")


def f3(v): return f'{float(v):.3f}'


def end(rows, arm, key='loss', fr=None):
    """Value at the end of every seed's run, by seed."""
    last = {}
    for r in rows:
        if r['arm'] == arm and (fr is None or r['f'] == fr) and (r['seed'] not in last or TOTAL(r) > TOTAL(last[r['seed']])): last[r['seed']] = r
    return np.array([(key(last[s]) if callable(key) else last[s][key]) for s in sorted(last)], float)


def med_curve(rows, arm, key='loss', fr=None): x, y = curves(rows, arm, key, sel=lambda r: fr is None or r['f'] == fr); return x, np.median(y, 0), y


# ------------------------------------------------------------------------------------------------------------------ stored teacher sets
def stored():
    S = {N: load(f'S{N}_mix')[1] for N in SETS}; laws = json.load(open(RES / 'stored_laws.json')); fresh = dict(em=end(load('B_mix')[1], 'em'), ws=end(load('B_mix')[1], 'ws', fr=0.5), cws_sym=end(load('B_mix_sym')[1], 'cws_sym', fr=0.5), exact=end(load('S0_mix')[1], 'exact'))
    return S, laws, fresh


def fig_stored():
    """A stored teacher set of N strings in place of fresh ones (tree learner, depth 3, blank start)."""
    S, laws, fresh = stored(); fig, ax = plt.subplots(2, 2, figsize=(12.5, 9.4), constrained_layout=True); P, Q, R, T = ax.ravel(); xs = np.array(SETS, float); xf = SETS[-1] * 6
    for arm in ('em', 'ws', 'cws_sym', 'exact'):
        c, ls, lab = ARM[arm]; q = np.array([np.quantile(end(S[N], arm), (0.25, 0.5, 0.75)) for N in SETS]); qf = np.quantile(fresh[arm], (0.25, 0.5, 0.75))
        P.fill_between(xs, q[:, 0], q[:, 2], color=c, alpha=0.2, lw=0); P.plot(xs, q[:, 1], color=c, ls=ls, marker='o', label=lab); P.errorbar([xf], [qf[1]], yerr=[[qf[1] - qf[0]], [qf[2] - qf[1]]], color=c, marker='o')
    low = [med_curve(S[N], 'cws_sym')[1].min() for N in SETS]; P.plot(xs, low, color=MAGENTA, ls=':', marker='o', mfc='none', label='half own samples, read back: lowest value along the run')
    P.plot(xs[2:], D_FREE / (2 * xs[2:]), color='0.4'); P.annotate('free parameters / 2N', (xs[3], D_FREE / (2 * xs[3])), xytext=(-4, -4), textcoords='offset points', ha='right', va='top')
    P.set_xscale('log'); P.set_yscale('log'); P.set_xticks(list(SETS) + [xf]); P.set_xticklabels([f'{N:,}' for N in SETS] + ['fresh']); P.minorticks_off(); plain(P, [0.003, 0.01, 0.03, 0.1, 0.3, 1, 3])
    P.set_xlabel('stored teacher strings N'); P.set_ylabel('population loss at the end, nats'); P.set_title('(a) Loss after 16.4M presentations')
    for arm in ('em', 'ws', 'cws_sym', 'exact'): c, ls, _ = ARM[arm]; x, _, y = med_curve(S[65536], arm); band(Q, x, y, c, ls=ls)
    x, m, _ = med_curve(load('B_mix_sym')[1], 'cws_sym', fr=0.5); Q.plot(x, m, color=MAGENTA, ls='-.', label='half own samples, fresh teacher strings')
    Q.set_xscale('log'); Q.set_yscale('log'); plain(Q, [0.01, 0.03, 0.1, 0.3, 1, 3, 10]); Q.set_xlabel('presentations (stored strings re-read, and own samples)'); Q.set_ylabel('population loss, nats'); Q.set_title('(b) Learning curves with 65,536 stored strings'); Q.legend(loc='lower left')
    L = lambda k: np.array([np.median([o[k] for o in laws if o['N'] == N]) for N in SETS])
    R.plot(xs, L('exact_cws'), color=MAGENTA, marker='o', label='from the mode to the practiced learner'); R.plot(xs, L('world_cws'), color=MAGENTA, ls='--', marker='o', mfc='none', label='from the world to the practiced learner')
    R.plot(xs, L('world_exact'), color=GREEN, ls=':', marker='o', label='from the world to the mode'); R.plot(xs, L('exact_em'), color=BLUE, ls='--', marker='o', label='from the mode to the teacher-only learner')
    R.set_xscale('log'); R.set_yscale('log'); R.set_xticks(list(SETS)); R.set_xticklabels([f'{N:,}' for N in SETS]); R.minorticks_off(); plain(R, [0.03, 0.1, 0.3, 1, 3]); R.set_xlabel('stored teacher strings N'); R.set_ylabel('KL between the laws at the end, nats'); R.set_title('(c) Where Practice ends: neither the mode nor the world'); R.legend()
    for arm in ('em', 'cws_sym', 'exact'):
        c = ARM[arm][0]
        for l, ls in ((2, '-'), (3, '--')): T.plot(xs, [np.median(end(S[N], arm, strength(l))) for N in SETS], color=c, ls=ls, marker='o', mfc=c if l == 2 else 'none')
    T.axhline(1, color='0.7'); T.set_xscale('log'); T.set_xticks(list(SETS)); T.set_xticklabels([f'{N:,}' for N in SETS]); T.minorticks_off(); T.set_ylim(-0.05, 1.3); T.set_xlabel('stored teacher strings N'); T.set_ylabel("strength of the rule written / the world's")
    T.set_title('(d) Rules at the end'); T.legend(handles=[Line2D([], [], color='k', ls='-', marker='o', label='level 2'), Line2D([], [], color='k', ls='--', marker='o', mfc='none', label='level 3')], loc='upper left')
    h, l = P.get_legend_handles_labels(); fig.legend(h, l, loc='outside lower center', ncols=2); checked(fig, 'readback_stored')


def verdicts_stored():
    S, laws, fresh = stored(); E = {arm: {N: float(np.median(end(S[N], arm))) for N in SETS} for arm in ('em', 'ws', 'cws_sym', 'exact')}; r2 = lambda arm, N: float(np.median(end(S[N], arm, strength(2))))
    rng = {65536: (0.015, 0.05), 16384: (0.04, 0.09), 4096: (0.15, 0.35)}; fx = float(np.median(fresh['exact']))
    say('S1', all(a <= E['exact'][N] <= b for N, (a, b) in rng.items()) and E['exact'][1024] > 0.6 and E['exact'][256] > 1.5 and fx < 0.03, 'exact (mode): ' + ', '.join(f'{f3(E["exact"][N])} at N = {N:,}' for N in SETS[::-1]) + f'; fresh strings {f3(fx)}')
    rng = {65536: (0.045, 0.10), 16384: (0.07, 0.20), 4096: (0.2, 0.7)}
    say('S2', all(a <= E['cws_sym'][N] <= b for N, (a, b) in rng.items()) and all(E['exact'][N] <= E['cws_sym'][N] <= 3 * E['exact'][N] + 0.05 for N in SETS), 'cws_sym: ' + ', '.join(f'{f3(E["cws_sym"][N])} at N = {N:,}' for N in SETS[::-1]) + '; below exact at N = ' + ', '.join(f'{N:,}' for N in SETS if E['cws_sym'][N] < E['exact'][N]) + '; above three times exact plus 0.05 at N = ' + ', '.join(f'{N:,}' for N in SETS if E['cws_sym'][N] > 3 * E['exact'][N] + 0.05))
    say('S3', all(0.5 <= E[a][N] <= 0.7 and 0.55 <= r2(a, N) <= 0.68 for a in ('em', 'ws') for N in (65536, 16384)) and all(E[a][4096] > 0.6 for a in ('em', 'ws')), '; '.join(f'{a}: ' + ', '.join(f'{f3(E[a][N])} (level-2 rule {r2(a, N):.2f}) at N = {N:,}' for N in (65536, 16384, 4096)) for a in ('em', 'ws')))
    fe = float(np.median(fresh['em'])); say('S4', all(E['cws_sym'][N] < min(E['em'][N], E['ws'][N]) for N in (4096, 16384, 65536)) and all(E['cws_sym'][N] < fe for N in (16384, 65536)), 'cws_sym against em, ws on the same set: ' + ', '.join(f'{f3(E["cws_sym"][N])} against {f3(E["em"][N])}, {f3(E["ws"][N])} at N = {N:,}' for N in (4096, 16384, 65536)) + f'; em with fresh strings {f3(fe)}')
    say('S5', E['cws_sym'][256] >= 0.9 * E['em'][256], f"N = 256: cws_sym {f3(E['cws_sym'][256])}, em {f3(E['em'][256])}, ws {f3(E['ws'][256])}, exact {f3(E['exact'][256])}")
    L = lambda k, N: float(np.median([o[k] for o in laws if o['N'] == N])); share = lambda N: float(np.mean([o['exact_cws'] < o['world_cws'] for o in laws if o['N'] == N]))
    say('S6', L('exact_cws', 4096) < 0.6 * L('world_cws', 4096), f"N = 4,096: KL(mode || cws_sym) {f3(L('exact_cws', 4096))}, KL(world || cws_sym) {f3(L('world_cws', 4096))}, KL(world || mode) {f3(L('world_exact', 4096))}; nearer to the mode than to the world in " + ', '.join(f'{share(N):.0%} of seeds at {N:,}' for N in SETS))
    tr = {a: {N: float(np.median(end(S[N], a, 'train'))) for N in SETS} for a in ('exact', 'cws_sym', 'em')}
    say('S7', all(tr[a][N] < 0 for a in ('exact', 'cws_sym') for N in (256, 1024, 4096)) and all(tr[a][256] < tr[a][1024] < tr[a][4096] for a in ('exact', 'cws_sym')), 'loss on the stored strings minus the world\'s: ' + '; '.join(f'{a} ' + ', '.join(f'{tr[a][N]:+.3f}' for N in SETS) for a in tr) + ' (N = 256 to 65,536)')
    say('kill S', E['cws_sym'][16384] <= E['em'][16384], f"N = 16,384: cws_sym {f3(E['cws_sym'][16384])}, em {f3(E['em'][16384])} (kill if above)")
    low = {N: (lambda x, m: (float(m.min()), int(x[m.argmin()])))(*med_curve(S[N], 'cws_sym')[:2]) for N in SETS}
    return dict(end=E, level2={a: {N: r2(a, N) for N in SETS} for a in E}, level3={a: {N: float(np.median(end(S[N], a, strength(3)))) for N in SETS} for a in E}, train=tr, cws_lowest=low, fresh={a: float(np.median(v)) for a, v in fresh.items()},
                laws={k: {N: L(k, N) for N in SETS} for k in ('exact_cws', 'world_cws', 'world_exact', 'exact_em', 'world_em')}, nearer_mode={N: share(N) for N in SETS}, excess_over_fresh_in_parameters={N: 2 * N * (E['cws_sym'][N] - float(np.median(fresh['cws_sym']))) for N in SETS})


# ------------------------------------------------------------------------------------------------------------------ the learner as a network
netload = lambda tag: load(f'{tag}_mix', NET)[1]; SHARES = (0.125, 0.25, 0.5, 0.75, 0.875); SHARE_LAB = ['1/8', '1/4', '1/2', '3/4', '7/8']; BIAS2 = 3 ** 9 / (2 * 2097152)      # bias of the counted loss at the world, depth 2


def refs(D):
    """Tree code, for reference: the loss with every rule but the root's, and the loss and the rule strengths at the stall law of classic wake-sleep."""
    a = A[:D]; w = World(D, a); th = theory(D, a); x = w.sample(np.random.default_rng(0), 400000)[1]; pi = np.full(9, 1 / 9); m = 3 ** (D - 1); full = tree_loglik(x, w.G, pi, w.n)
    parts = sum(tree_loglik(x[:, i * m:(i + 1) * m], w.G[:D - 1], pi, w.n[1:]) for i in range(3))
    return dict(noroot=float((full - parts).mean()), stall=float((full - tree_loglik(x, th['G'], pi, w.n)).mean()), rules=[float((b / al) ** 3) for b, al in zip(th['b'], a)])


def first(x, m, ok): i = np.flatnonzero(ok(m)); return float(x[i[0]]) if len(i) else float('nan')


def kept(tag, arm, f, seed):
    """Weights at the end of a run (archive finals_<tag>.tar.gz of the files written with --keep)."""
    with tarfile.open(NET / f'finals_{tag}.tar.gz') as t: return np.load(io.BytesIO(t.extractfile(f'final_{tag}_{arm}_{f}_s{seed}.npz').read()))


def energy(V):
    """Weight energy of every bundle [group, group below]: weights centered over the units on either side."""
    v = V - V.mean(3, keepdims=True); v = v - v.mean(1, keepdims=True); return (v ** 2).sum((1, 3))


def fig_local():
    """Two levels, a group at every offset of three adjacent tokens (the world's triples are a third of these windows), top group dense."""
    P2, M5, RW = netload('P2'), netload('M5'), netload('R2'); R2 = refs(2); rng = np.random.default_rng(0); fig, ax = plt.subplots(2, 2, figsize=(13, 9.6), constrained_layout=True); P, Q, R, S = ax.ravel()
    arms = ((P2, 'cws_sym', 0.5, MAGENTA, '-', 'half own samples, read back'), (P2, 'ws', 0.5, BLUE, '-', 'classic wake-sleep'), (P2, 'wake', 0.0, BLUE, '--', "teacher strings only, reader on the writer's weights"), (M5, 'wake', 0.0, BLUE, ':', "teacher strings only, reader on the writer's weights, top group wired to its children"),
            (RW, 'rws16', 0.5, GREEN, '-', ARM['rws16'][2]), (RW, 'rws4', 0.5, GREEN, '--', ARM['rws4'][2]))
    for rows, arm, f, c, ls, lab in arms:
        x, y = curves(rows, arm, 'loss_h', sel=lambda r, f=f: r['f'] == f); band(P, x, y, c, lab, ls); x, y = curves(rows, arm, 'rule2', sel=lambda r, f=f: r['f'] == f); band(Q, x, y, c, ls=ls)
    for v, t in ((R2['noroot'] + BIAS2, 'no rule at the top level'), (R2['stall'] + BIAS2, 'stall law'), (BIAS2, 'the world')): P.axhline(v, color='0.6'); P.annotate(t, (x[0], v), xytext=(2, 2), textcoords='offset points', color='0.35')
    P.set_xscale('log'); P.set_yscale('log'); plain(P, [0.003, 0.01, 0.03, 0.1, 0.3, 1, 3]); P.set_xlabel('total samples (teacher and own)'); P.set_ylabel('population loss, nats'); P.set_title('(a) Two levels, local receptive fields: loss')
    for v, t in ((1, 'the world'), (R2['rules'][1], 'stall law')): Q.axhline(v, color='0.6'); Q.annotate(t, (x[0], v), xytext=(2, 2), textcoords='offset points', color='0.35')
    Q.set_xscale('log'); Q.set_ylim(-0.2, 1.2); Q.set_xlabel('total samples (teacher and own)'); Q.set_ylabel("strength of the top rule written / the world's"); Q.set_title('(b) The rule of the top level')
    grid = []
    for f in SHARES: x, y = curves(P2, 'cws_sym', 'loss_h', sel=lambda r, f=f: r['f'] == f); grid.append(np.median(y, 0))
    grid = np.array(grid); edges = np.sqrt(x[:-1] * x[1:]); edges = np.concatenate([[x[0] ** 2 / edges[0]], edges, [x[-1] ** 2 / edges[-1]]]); ws_end = float(np.median(end(P2, 'ws', 'loss_h')))
    im = R.pcolormesh(edges, np.arange(len(SHARES) + 1), grid, norm=LogNorm(0.01, 2.5), cmap='Blues', shading='flat'); R.plot([first(x, g, lambda m: m < ws_end) for g in grid], np.arange(len(SHARES)) + 0.5, ls='', marker='o', color='k', mfc='w')
    R.set_xscale('log'); R.set_xlim(1e5, edges[-1]); R.set_yticks(np.arange(len(SHARES)) + 0.5); R.set_yticklabels(SHARE_LAB); R.set_xlabel('total samples (teacher and own)'); R.set_ylabel('share of own samples'); R.set_title('(c) Loss by own share'); fig.colorbar(im, ax=R, label='population loss, nats (median of the seeds)')
    groups = (('own\nsamples', end(P2, 'cws_sym', 'loss_h', 0.5), MAGENTA), ('reader\nstarts on\nits own', end(P2, 'cws_symi', 'loss_h'), MAGENTA), ("a twin's\nsamples", end(P2, 'cws_sym_twin', 'loss_h'), RED), ('the twin\nitself', end(P2, 'cws_sym_twin|twin', 'loss_h'), GRAY),
              ('classic\nwake-sleep', end(P2, 'ws', 'loss_h'), BLUE), ('teacher\nonly', end(P2, 'wake', 'loss_h'), BLUE), ('16\nweighted\nreadings', end(RW, 'rws16', 'loss_h'), GREEN))
    a, b = np.log10(min(g[1].min() for g in groups)), np.log10(max(g[1].max() for g in groups)); lo, hi = a - 0.15 * (b - a) / 0.7, b + 0.15 * (b - a) / 0.7     # room for three kernel widths beyond the extreme seeds
    ticks = [t for t in (0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10) if lo <= np.log10(t) <= hi]
    for i, (lab, v, c) in enumerate(groups): sina(S, i, np.log10(v), c, 0.05 * (hi - lo), rng)
    S.set_yticks(np.log10(ticks)); S.set_yticklabels([str(t) for t in ticks]); S.set_ylim(lo, hi); S.set_xticks(range(len(groups))); S.set_xticklabels([g[0] for g in groups]); S.set_ylabel('population loss at the end, nats'); S.set_title('(d) Every seed at the end')
    h, l = P.get_legend_handles_labels(); fig.legend(h, l, loc='outside lower center', ncols=2); checked(fig, 'readback_local')


def fig_depth3():
    """Three levels, a group at every offset in both hidden layers: rule strengths level by level, loss, and which groups carry weight at the end."""
    Lc, Dn, RW, R16 = netload('P3l'), netload('P3d'), netload('R3l'), netload('R3l16'); R3 = refs(3); seeds = sorted({r['seed'] for r in Lc})
    fig, ax = plt.subplot_mosaic([['a', 'b'], ['c', 'd1'], ['c', 'd2']], figsize=(13, 9.8), constrained_layout=True); P, Q, R, S1, S2 = ax['a'], ax['b'], ax['c'], ax['d1'], ax['d2']
    for panel, arm, title in ((P, 'cws_sym', '(a) Half own samples, read back: every level is completed'), (Q, 'ws', '(b) Classic wake-sleep: the stall compounds with depth')):
        for l in (1, 2, 3):
            x, y = curves(Lc, arm, f'rule{l}'); band(panel, x, y, LEVEL[l - 1]); x, y = curves(Dn, arm, f'rule{l}'); panel.plot(x, np.median(y, 0), color=LEVEL[l - 1], ls='--')
            if l > 1: panel.axhline(R3['rules'][l - 1], color=LEVEL[l - 1], ls=':')
        panel.axhline(1, color='0.7'); panel.set_xscale('log'); panel.set_xlim(1e5, x[-1] * 1.1); panel.set_ylim(-0.25, 1.65); panel.set_xlabel('total samples (teacher and own)'); panel.set_ylabel("strength of the rule written / the world's"); panel.set_title(title)
    P.legend(handles=[Line2D([], [], color=LEVEL[l - 1], label=f'level {l}') for l in (1, 2, 3)] + [Line2D([], [], color='k', label='top group wired to its three children'), Line2D([], [], color='k', ls='--', label='top group dense on all groups below'), Line2D([], [], color='k', ls=':', label='stall law')], loc='upper left', ncols=2)
    for arm in ('cws_sym', 'ws', 'wake'):
        c, ls, lab = ARM[arm]; x, y = curves(Lc, arm, 'loss'); band(R, x, y, c, lab, ls)
    x, y = curves(R16, 'rws16', 'loss'); band(R, x, y, GREEN, ARM['rws16'][2], '-'); x, y = curves(RW, 'rws4', 'loss'); band(R, x, y, GREEN, ARM['rws4'][2], '--')
    for v, t in ((R3['noroot'], "no rule at the top level"), (R3['stall'], 'stall law')): R.axhline(v, color='0.6'); R.annotate(t, (1e5, v), xytext=(2, 2), textcoords='offset points', color='0.35')
    R.set_xscale('log'); R.set_yscale('log'); plain(R, [0.01, 0.03, 0.1, 0.3, 1, 3, 10]); R.set_xlim(1e5, x[-1] * 1.1); R.set_xlabel('total samples (teacher and own)'); R.set_ylabel('population loss (sampled readings), nats'); R.set_title('(c) Loss, top group wired to its three children'); R.set_ylim(bottom=0.006); R.legend(loc='lower left')
    E = [np.median([energy(kept('P3l', 'cws_sym', 0.5, s)[f'V{l}']).sum(1) / energy(kept('P3l', 'cws_sym', 0.5, s)[f'V{l}']).sum() for s in seeds], 0) for l in (0, 1)]
    top = np.median([(lambda e: e[0] / e.sum())(energy(kept('P3d', 'cws_sym', 0.5, s)['V2'])) for s in seeds], 0)
    for axd, e, step, title in ((S1, E[0], 3, '(d) Weight at the end, by the offset of a group: first hidden layer'), (S2, E[1], 9, 'second hidden layer')):
        off = np.arange(len(e)); on = off % step == 0; axd.bar(off[on], e[on], color=MAGENTA, label="a group of the world's tree"); axd.bar(off[~on], e[~on], color=GRAY, label='straddles two groups'); axd.set_ylim(0, 1.55 * e.max()); axd.xaxis.set_major_locator(MaxNLocator(integer=True)); axd.set_ylabel("share of the layer's weight"); axd.set_title(title)
    S2.plot(np.arange(len(top)), top, ls='', marker='D', color='k', mfc='none', label="share of the dense top group's weight"); S2.set_xlabel('offset of the group, tokens'); S1.legend(loc='upper center', ncols=2); S2.legend(loc='upper center')
    checked(fig, 'readback_depth3')


def verdicts_net():
    """Predictions J (diagnosis round, runs M0 to M6), K (follow-up runs P2, P3l, P3d) and Q (weighted readings, runs R2, R3l, R3l16) of the fifteenth to eighteenth additions."""
    M = {t: netload(t) for t in ('M0', 'M1', 'M2', 'M3', 'M4', 'M5', 'M6')}; P2, Lc, Dn = netload('P2'), netload('P3l'), netload('P3d'); med = lambda v: float(np.median(v)); num = {}
    e = lambda rows, arm, key, fr=None: end(rows, arm, key, fr); cw = lambda t, key: e(M[t], 'cws_sym', key, 0.5)
    num['M'] = {t: {arm: dict(loss_h=med(e(M[t], arm, 'loss_h')), loss_is=med(e(M[t], arm, 'loss')), rule2=med(e(M[t], arm, 'rule2')), junk1=med(e(M[t], arm, 'junk1')), junk2=med(e(M[t], arm, 'junk2'))) for arm in ('cws_sym', 'ws', 'wake')} for t in M}
    say('J1', med(cw('M0', 'loss_h')) > 0.5 and med(cw('M0', 'loss')) / med(cw('M0', 'loss_h')) < 1.5 and med(cw('M0', 'junk2')) > 1 and med(cw('M0', 'junk1')) > 0.3, f"M0 cws_sym: counted {f3(med(cw('M0', 'loss_h')))}, importance-sampled {f3(med(cw('M0', 'loss')))}; junk2 {med(cw('M0', 'junk2')):.2f}, junk1 {med(cw('M0', 'junk1')):.2f}")
    say('J2', med(cw('M1', 'junk1')) < 0.5 * med(cw('M0', 'junk1')) and 1 / 1.5 < med(cw('M1', 'junk2')) / med(cw('M0', 'junk2')) < 1.5 and (cw('M1', 'loss_h') > 0.3).sum() >= 12, f"M1 cws_sym: junk1 {med(cw('M1', 'junk1')):.2f} (M0 {med(cw('M0', 'junk1')):.2f}), junk2 {med(cw('M1', 'junk2')):.2f} (M0 {med(cw('M0', 'junk2')):.2f}); counted loss {f3(med(cw('M1', 'loss_h')))}, above 0.3 in {(cw('M1', 'loss_h') > 0.3).sum()} of 16")
    say('J3', (cw('M5', 'rule2') > 0.9).sum() >= 14 and med(cw('M5', 'loss_h')) <= 0.06 and med(e(M['M5'], 'ws', 'loss_h')) - med(cw('M5', 'loss_h')) >= 0.03 and med(cw('M5', 'junk1')) < 0.2, f"M5 cws_sym: level-2 rule above 0.9 in {(cw('M5', 'rule2') > 0.9).sum()} of 16; counted loss {f3(med(cw('M5', 'loss_h')))}, ws {f3(med(e(M['M5'], 'ws', 'loss_h')))}; junk1 {med(cw('M5', 'junk1')):.2f}")
    say('J4', med(cw('M6', 'junk1')) > 0.3 and med(cw('M6', 'loss_h')) > 0.15, f"M6 cws_sym: junk1 {med(cw('M6', 'junk1')):.2f}, counted loss {f3(med(cw('M6', 'loss_h')))}")
    say('J5', med(cw('M3', 'junk2')) < 0.6 and med(cw('M4', 'junk2')) < 0.35 and (cw('M4', 'rule2') > 0.9).sum() >= 12 and med(cw('M4', 'loss_h')) <= 0.08 and med(cw('M4', 'loss_h')) < med(e(M['M4'], 'ws', 'loss_h')),
        f"cws_sym junk2: M3 {med(cw('M3', 'junk2')):.2f}, M4 {med(cw('M4', 'junk2')):.2f}; M4: level-2 rule above 0.9 in {(cw('M4', 'rule2') > 0.9).sum()} of 16 (below 0.3 in {(cw('M4', 'rule2') < 0.3).sum()}), counted loss {f3(med(cw('M4', 'loss_h')))}, ws {f3(med(e(M['M4'], 'ws', 'loss_h')))}; M3: level-2 rule below 0.3 in {(cw('M3', 'rule2') < 0.3).sum()} of 16")
    w2 = {t: int((e(M[t], 'wake', 'rule2') < 0.3).sum()) for t in ('M0', 'M1', 'M2', 'M3', 'M4')}; say('J6', min(w2.values()) >= 12, 'wake, level-2 rule below 0.3 (of 16), dense top: ' + ', '.join(f'{t} {v}' for t, v in w2.items()) + f"; local top: M5 {(e(M['M5'], 'wake', 'rule2') < 0.3).sum()}, M6 {(e(M['M6'], 'wake', 'rule2') < 0.3).sum()}")
    below = {t: int((cw(t, 'loss_h') < e(M[t], 'ws', 'loss_h')).sum()) for t in M}; say('kill M', max(below.values()) >= 12, 'cws_sym below ws by the counted loss (of 16 seeds): ' + ', '.join(f'{t} {v}' for t, v in below.items()) + ' (kill if below 12 in every run)')
    ws = e(P2, 'ws', 'loss_h'); c = {f: (e(P2, 'cws_sym', 'loss_h', f), e(P2, 'cws_sym', 'rule2', f)) for f in SHARES}
    say('K1', all((r > 0.9).sum() >= 14 and (l <= ws - 0.03).sum() >= 14 for l, r in c.values()), 'cws_sym by own share: ' + '; '.join(f'{lab}: loss {f3(med(c[f][0]))}, rule above 0.9 in {(c[f][1] > 0.9).sum()}, 0.03 below ws in {(c[f][0] <= ws - 0.03).sum()} of 16' for f, lab in zip(SHARES, SHARE_LAB)) + f'; ws {f3(med(ws))}')
    t50 = {f: first(*med_curve(P2, 'cws_sym', 'rule2', f)[:2], lambda m: m > 0.5) for f in SHARES}; mid = [t50[f] for f in (0.25, 0.5, 0.75)]
    say('K2', max(mid) / min(mid) <= 2 and (0.75 * t50[0.25]) / (0.25 * t50[0.75]) >= 1.5, 'samples at which the median level-2 rule passes 0.5: ' + ', '.join(f'{lab} {t50[f] / 1e6:.2f}M' for f, lab in zip(SHARES, SHARE_LAB)) + f'; in teacher strings 1/4 against 3/4: {0.75 * t50[0.25] / 1e6:.2f}M against {0.25 * t50[0.75] / 1e6:.2f}M')
    si = (e(P2, 'cws_symi', 'loss_h'), e(P2, 'cws_symi', 'rule2')); say('K3', (si[1] > 0.9).sum() >= 12 and abs(med(si[0]) - med(c[0.5][0])) <= 0.03, f"cws_symi: level-2 rule above 0.9 in {(si[1] > 0.9).sum()} of 16, counted loss {f3(med(si[0]))} (cws_sym {f3(med(c[0.5][0]))})")
    tw, tt = e(P2, 'cws_sym_twin', 'loss_h'), e(P2, 'cws_sym_twin|twin', 'loss_h'); say('K4', (tw > c[0.5][0]).sum() >= 14 and (tw > 0.06).sum() >= 12 and abs(med(tt) - med(c[0.5][0])) <= 0.01,
        f"fed by a practicing twin: counted loss {f3(med(tw))} (level-2 rule {med(e(P2, 'cws_sym_twin', 'rule2')):.2f}, level 1 {med(e(P2, 'cws_sym_twin', 'rule1')):.2f}), above cws_sym in {(tw > c[0.5][0]).sum()} and above 0.06 in {(tw > 0.06).sum()} of 16; the twin {f3(med(tt))}, cws_sym {f3(med(c[0.5][0]))}")
    r = lambda rows, arm: np.array([e(rows, arm, f'rule{l}') for l in (1, 2, 3)]); rc = r(Lc, 'cws_sym'); n3 = rc.shape[1]
    say('K5', ((rc[0] > 0.95) & (rc[1] > 0.9) & (rc[2] > 0.8)).sum() >= 6 and med(e(Lc, 'cws_sym', 'loss_b')) <= 0.04 and med(e(Lc, 'cws_sym', 'loss')) <= 0.10, f"P3l cws_sym: rules {med(rc[0]):.2f}, {med(rc[1]):.2f}, {med(rc[2]):.2f}, all three above 0.95, 0.9, 0.8 in {((rc[0] > 0.95) & (rc[1] > 0.9) & (rc[2] > 0.8)).sum()} of {n3}; block loss {f3(med(e(Lc, 'cws_sym', 'loss_b')))}; importance-sampled {f3(med(e(Lc, 'cws_sym', 'loss')))} (an eighth of the readings: {f3(med(e(Lc, 'cws_sym', 'loss_lo')))})")
    for tag, arm in (('K6', 'ws'), ('K7', 'wake')):
        ra = r(Lc, arm); okr = ((ra[1] >= 0.5) & (ra[1] <= 0.72) & (ra[2] < 0.45)).sum(); la = med(e(Lc, arm, 'loss'))
        say(tag, okr >= 6 and (arm == 'wake' or 0.45 <= la <= 0.75), f"P3l {arm}: rules {med(ra[0]):.2f}, {med(ra[1]):.2f}, {med(ra[2]):.2f}; level 2 at 0.50 to 0.72 and level 3 below 0.45 in {okr} of {n3}; importance-sampled loss {f3(la)}, block loss {f3(med(e(Lc, arm, 'loss_b')))}")
    rd = {arm: r(Dn, arm) for arm in ('cws_sym', 'ws', 'wake')}; say('K8', (rd['cws_sym'][2] > 0.8).sum() >= 5 and all((rd[a][2] < 0.3).sum() >= 6 for a in ('ws', 'wake')),
        'P3d (dense top): ' + '; '.join(f"{a}: rules {med(rd[a][0]):.2f}, {med(rd[a][1]):.2f}, {med(rd[a][2]):.2f}, level 3 above 0.8 in {(rd[a][2] > 0.8).sum()}, below 0.3 in {(rd[a][2] < 0.3).sum()} of {n3}; loss {f3(med(e(Dn, a, 'loss')))} (block {f3(med(e(Dn, a, 'loss_b')))})" for a in rd))
    t = {tag: [first(*med_curve(rows, 'cws_sym', f'rule{l}')[:2], lambda m: m > 0.5) for l in (1, 2, 3)] for tag, rows in (('P3l', Lc), ('P3d', Dn))}; tl = t['P3l']
    say('K9', tl[0] < tl[1] < tl[2] and tl[2] <= 4 * tl[1], 'cws_sym, samples at which the median rule passes 0.5 at levels 1, 2, 3: ' + '; '.join(f"{tag} " + ', '.join(f'{v / 1e6:.2f}M' for v in vals) for tag, vals in t.items()))
    say('kill P', (rc[2] > 0.8).sum() >= 5 or (rd['cws_sym'][2] > 0.8).sum() >= 5, f"cws_sym with the level-3 rule above 0.8: P3l {(rc[2] > 0.8).sum()}, P3d {(rd['cws_sym'][2] > 0.8).sum()} of {n3} (kill if below 5 in both)")
    num['P2'] = dict(ws=med(ws), wake=med(e(P2, 'wake', 'loss_h')), wake_rule2=med(e(P2, 'wake', 'rule2')), ws_rule2=med(e(P2, 'ws', 'rule2')), cws={lab: dict(loss=med(c[f][0]), rule2=med(c[f][1])) for f, lab in zip(SHARES, SHARE_LAB)}, t50=dict(zip(SHARE_LAB, t50.values())), symi=med(si[0]), twin_fed=med(tw), twin=med(tt))
    num['P3'] = {tag: {arm: dict(rules=[med(v) for v in r(rows, arm)], loss=med(e(rows, arm, 'loss')), loss_q=[float(v) for v in np.quantile(e(rows, arm, 'loss'), (0.25, 0.75))], loss_lo=med(e(rows, arm, 'loss_lo')), loss_b=med(e(rows, arm, 'loss_b')), top_above_08=int((r(rows, arm)[2] > 0.8).sum()), top_below_03=int((r(rows, arm)[2] < 0.3).sum()),
                                 top_by_seed=[float(v) for v in r(rows, arm)[2]], junk3=med(e(rows, arm, 'junk3')), sig3=med(e(rows, arm, 'sig3'))) for arm in ('cws_sym', 'ws', 'wake')} for tag, rows in (('P3l', Lc), ('P3d', Dn))}; num['P3']['t50'] = t; num['P3']['seeds'] = n3
    num['P2']['twin_fed_rules'] = [med(e(P2, 'cws_sym_twin', f'rule{l}')) for l in (1, 2)]; num['P2']['symi_rule2'] = med(si[1]); num['P2']['wake_below_03'] = int((e(P2, 'wake', 'rule2') < 0.3).sum()); num['P2']['junk2'] = {lab: med(e(P2, 'cws_sym', 'junk2', f)) for f, lab in zip(SHARES, SHARE_LAB)}
    RW, R3 = netload('R2'), netload('R3l'); q = {a: (e(RW, a, 'loss_h'), e(RW, a, 'rule2')) for a in ('rws4', 'rws16', 'rwsww4', 'rwsww16')}; mq = {a: med(v[0]) for a, v in q.items()}
    say('Q1', (q['rws16'][1] > 0.9).sum() >= 12 and mq['rws16'] <= 0.03, f"rws16: level-2 rule above 0.9 in {(q['rws16'][1] > 0.9).sum()} of {len(q['rws16'][1])} (median {med(q['rws16'][1]):.2f}), counted loss {f3(mq['rws16'])}; cws_sym at 1/2 {f3(med(c[0.5][0]))}, ws {f3(med(ws))}")
    say('Q2', 0.75 <= med(q['rws4'][1]) <= 0.95 and mq['rws16'] < mq['rws4'] < 0.09, f"rws4: level-2 rule {med(q['rws4'][1]):.2f}, counted loss {f3(mq['rws4'])}")
    say('Q3', all(abs(mq[f'rwsww{P}'] - mq[f'rws{P}']) <= 0.01 for P in (4, 16)), '; '.join(f"{P} readings: reader from the readings {f3(mq[f'rwsww{P}'])} (level-2 rule {med(q[f'rwsww{P}'][1]):.2f}), from dreams {f3(mq[f'rws{P}'])}" for P in (4, 16)))
    tq = {a: first(*med_curve(RW, a, 'rule2')[:2], lambda m: m > 0.5) for a in q}; tws = first(*med_curve(P2, 'ws', 'rule2')[:2], lambda m: m > 0.5)
    say('Q4', tq['rws16'] <= t50[0.5] and 2 * tq['rws16'] <= tws, 'samples at which the median level-2 rule passes 0.5: ' + ', '.join(f'{a} {v / 1e6:.2f}M' for a, v in tq.items()) + f'; cws_sym at 1/2 {t50[0.5] / 1e6:.2f}M, ws {tws / 1e6:.2f}M')
    mc = med_curve(RW, 'rws16', 'loss_h')[1]; say('Q5', med(e(RW, 'rws16', 'junk1')) < 0.3 and mc[-1] - mc.min() <= 0.01, f"rws16: junk1 {med(e(RW, 'rws16', 'junk1')):.2f}, junk2 {med(e(RW, 'rws16', 'junk2')):.2f}; counted loss at the end {f3(mc[-1])}, lowest {f3(mc.min())}; share of the readings that count at the end {med(e(RW, 'rws16', 'ess')):.2f} (rws4 {med(e(RW, 'rws4', 'ess')):.2f})")
    r4 = r(R3, 'rws4'); say('Q6', 0.7 <= med(r4[1]) <= 0.9 and 0.4 <= med(r4[2]) <= 0.75 and 0.1 <= med(e(R3, 'rws4', 'loss')) <= 0.35, f"R3l rws4: rules {med(r4[0]):.2f}, {med(r4[1]):.2f}, {med(r4[2]):.2f}; importance-sampled loss {f3(med(e(R3, 'rws4', 'loss')))} (an eighth of the readings {f3(med(e(R3, 'rws4', 'loss_lo')))}), block loss {f3(med(e(R3, 'rws4', 'loss_b')))}")
    num['R2'] = {a: dict(loss=mq[a], loss_q=[float(v) for v in np.quantile(q[a][0], (0.25, 0.75))], rule2=med(q[a][1]), above_09=int((q[a][1] > 0.9).sum()), below_cws=int((q[a][0] < c[0.5][0]).sum()), t50=tq[a], ess=med(e(RW, a, 'ess')), junk1=med(e(RW, a, 'junk1')), junk2=med(e(RW, a, 'junk2'))) for a in q}; num['R2']['ws_t50'] = tws
    num['R3l'] = dict(rws4=dict(rules=[med(v) for v in r4], loss=med(e(R3, 'rws4', 'loss')), loss_lo=med(e(R3, 'rws4', 'loss_lo')), loss_b=med(e(R3, 'rws4', 'loss_b'))))
    R16 = netload('R3l16'); r16 = r(R16, 'rws16'); both = int(((r16[1] > 0.9) & (r16[2] > 0.8)).sum()); t16 = [first(*med_curve(R16, 'rws16', f'rule{l}')[:2], lambda m: m > 0.5) for l in (1, 2, 3)]; l16 = {k: med(e(R16, 'rws16', k)) for k in ('loss', 'loss_lo', 'loss_b', 'ess')}
    say('Q7', both >= 6 and l16['loss_b'] <= 0.025 and l16['loss'] <= 0.08, f"R3l16 rws16: rules {med(r16[0]):.2f}, {med(r16[1]):.2f}, {med(r16[2]):.2f}; level-2 rule above 0.9 in {(r16[1] > 0.9).sum()}, level-3 rule above 0.8 in {(r16[2] > 0.8).sum()}, both in {both} of {r16.shape[1]}; block loss {f3(l16['loss_b'])}, importance-sampled loss {f3(l16['loss'])} (an eighth of the readings {f3(l16['loss_lo'])}); "
        f"the median rule passes 0.5 at {', '.join(f'{v / 1e6:.2f}M' for v in t16)} samples (cws_sym in P3l: {', '.join(f'{v / 1e6:.2f}M' for v in tl)}); share of the readings that count {l16['ess']:.2f}")
    num['R3l']['rws16'] = dict(rules=[med(v) for v in r16], **l16, top_by_seed=[float(v) for v in r16[2]], rule2_by_seed=[float(v) for v in r16[1]], above=[int((r16[1] > 0.9).sum()), int((r16[2] > 0.8).sum())], both=both, t50=t16, total=float(max(TOTAL(q) for q in R16)))
    num['refs'] = {D: refs(D) for D in (2, 3)}; return num


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'verdicts':
        num = dict(stored=verdicts_stored(), net=verdicts_net()); json.dump(OUT, open(NET / 'verdicts.json', 'w'), indent=1); json.dump(num, open(NET / 'numbers.json', 'w'), indent=1); print(NET / 'verdicts.json'); print(NET / 'numbers.json')
    else: fig_stored(); fig_local(); fig_depth3()
