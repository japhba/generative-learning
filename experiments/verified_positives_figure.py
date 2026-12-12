"""Figure for the passed-strings-as-positives check (verified_positives.py; protocol: READBACK_CONTRAST_PROTOCOL.md, twentieth and twenty-first additions).

    python verified_positives_figure.py [output directory]
"""
import collections, json, sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out = sys.argv.pop(1) if len(sys.argv) > 1 else None
import judged_wake_sleep_figure as F
if out: F.FIG = Path(out)

RES = Path('/nfs/gatsbystor/jbauer/generative-learning/results/verified_positives')
ARMS = [('acc_own', 'own samples that pass the token verdict', 'C0', '-'), ('acc_self2', 'own samples that pass the own check', 'C1', '--'), ('acc_twin', "a frozen twin's samples that pass", 'C2', '-'),
        ('acc_teacher', 'teacher strings that pass', 'C3', '-'), ('acc_clean', 'strings of the noise-free world', 'C4', '--'), ('acc_own_mix', 'own samples that pass, plus teacher strings', 'C5', '-'),
        ('acc_self', 'own samples the reader is sure of', 'C6', ':')]
S = lambda v: (3 * v - 1) / 2 / 0.95 ** 3                                            # share of the world's rule strength


def curves(rows, arm, key):
    by = collections.defaultdict(dict)
    for r in rows:
        if r['arm'] == arm: by[r['seed']][max(r['A'], 256)] = key(r)
    xs = sorted(set.intersection(*[set(d) for d in by.values()])); return np.array(xs), np.array([[by[s][v] for v in xs] for s in sorted(by)])


def band(ax, rows, arm, key, color, ls, label=None):
    x, y = curves(rows, arm, key); ax.fill_between(x, np.quantile(y, 0.25, 0), np.quantile(y, 0.75, 0), color=color, alpha=0.2, linewidth=0); ax.plot(x, np.median(y, 0), color=color, ls=ls, label=label)


def main():
    rd = lambda n: [json.loads(l) for l in open(RES / f'{n}.jsonl')]
    stall, front, ev = rd('S_train') + rd('S_train_self2'), rd('Searly_train') + rd('Searly_train_f'), rd('S_eval')
    fig, ax = plt.subplots(2, 3, figsize=(16, 9.6), constrained_layout=True); (A, B, C), (D, E, G) = ax
    for arm, name, col, ls in ARMS:
        band(A, stall, arm, lambda r: r['loss'], col, ls, name); band(B, stall, arm, lambda r: S(r['valid3']), col, ls); band(C, stall, arm, lambda r: r['pass_own'], col, ls)
    for arm, name, col, ls in ARMS:
        if arm != 'acc_self': band(D, front, arm, lambda r: r['loss'], col, ls, name); band(E, front, arm, lambda r: S(r['valid3']), col, ls)
    for v, lab, st in ((0.58, 'the stall', '--'), (0.24, 'one factor per deep level on the logits', ':'), (0.20, 'read-back contrast', '-.')): A.axhline(v, color='k', ls=st, label=lab)
    D.axhline(0.58, color='k', ls='--', label='the stall'); D.axhline(0.171, color='k', ls='-.', label='Practice (credit where written)')
    for P in (A, D): P.set_xscale('log'); P.set_yscale('log'); P.set_ylabel('population loss, nats'); F.plain(P, [0.2, 0.5, 1, 2, 5, 10])
    for P in (B, E): P.set_xscale('log'); P.axhline(1, color='k', ls='--'); P.set_ylabel("rule written at level 3, share of the world's strength")
    C.set_xscale('log'); C.set_ylabel('own samples that pass every check'); C.axhline(0.26, color='k', ls='--', label='limit set by the token rows'); C.legend()
    for P in ax.ravel()[:5]: P.set_xlabel('accepted strings')
    A.set_title('(a) From the stall: population loss'); B.set_title('(b) From the stall: the deepest rule'); C.set_title('(c) From the stall: pass rate of own samples')
    D.set_title('(d) Level 3 unwritten: population loss'); E.set_title('(e) Level 3 unwritten: the deepest rule')
    h, lab = A.get_legend_handles_labels(); A.legend(h[7:], lab[7:], loc='upper left'); D.legend(*[v[6:] for v in D.get_legend_handles_labels()], loc='upper left'); fig.legend(h[:7], lab[:7], loc='outside lower center', ncols=4)
    by = collections.defaultdict(list)
    for r in ev: by[r['what']].append(r)
    Ps = [1, 2, 4, 8, 16, 32, 64, 128]; z = np.median([r['pass_own'] for r in by['checkpoint']])
    for what, name, col, ls in (('best_own', 'own samples', 'C0', '-'), ('best_twin', "a twin's samples", 'C2', '--'), ('best_teacher', 'teacher strings', 'C3', '-')):
        y = np.array([[r[f'P{P}'] for P in Ps] for r in by[what]]); G.fill_between(Ps, np.quantile(y, 0.25, 0), np.quantile(y, 0.75, 0), color=col, alpha=0.2, linewidth=0); G.plot(Ps, np.median(y, 0), color=col, ls=ls, marker='o', label=name)
    G.plot(Ps, 1 - (1 - z) ** np.array(Ps), color='k', ls=':', label='own samples, a perfect check'); G.axhline(np.median([r['pass_own'] for r in by['all_x4']]), color='k', ls='--', label='one sample, writer logits x 4')
    G.set_xscale('log', base=2); G.set_xticks(Ps); G.set_xticklabels([str(P) for P in Ps]); G.set_xlabel('candidates in context, P'); G.set_ylabel('the candidate with the best score passes'); G.set_title('(f) Practice in context: best of P'); G.set_ylim(0, 1.5); G.set_yticks([0, 0.25, 0.5, 0.75, 1]); G.legend(loc='upper left')
    F.save(fig, 'verified_positives')


if __name__ == '__main__': main()
