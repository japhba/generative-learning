"""Figures for the learner with a small top code (dialect_positives.py; protocol: READBACK_CONTRAST_PROTOCOL.md, twenty-second,
twenty-fourth to twenty-eighth additions).

    python dialect_positives_figure.py [output directory [results directory]]
"""
import collections, json, sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out = sys.argv.pop(1) if len(sys.argv) > 1 else None
RES = Path(sys.argv.pop(1) if len(sys.argv) > 1 else '/nfs/gatsbystor/jbauer/generative-learning/results/dialect_positives')
import judged_wake_sleep_figure as F
if out: F.FIG = Path(out)
ARMS = [('acc_own', 'own samples that pass the token verdict', 'C0', '-'), ('acc_own_free', 'the same, no homeostasis during practice', 'C0', '--'), ('acc_self2', 'own samples that pass the own check', 'C1', ':'),
        ('acc_twin', "passing samples of a twin of equal stage", 'C2', '-'), ('acc_teacher', 'teacher strings that pass', 'C3', '-'), ('acc_clean', 'strings of the noise-free world', 'C4', '--'),
        ('acc_twin_P', 'passing samples of a twin that has practiced', 'C5', '-'), ('acc_teacher_self', 'teacher strings that pass the verdict and the own check', 'C6', '-')]
ML = {3: 0.444, 6: 0.75}                                                             # exact maximum-likelihood fit of a noise-free group (protocol, twenty-second addition)
PS = [1, 2, 4, 8, 16, 32, 64, 128]
STAGES, STAGE_NAMES = ('W', 'M100', 'M300', 'P'), ['after Watching', '25,600', '76,800', '768,000']


def rd(name): return [json.loads(l) for l in open(RES / f'{name}.jsonl')]


def curves(rows, arm, key):
    """x: median accepted strings at every evaluation, y[seed, evaluation]."""
    by = collections.defaultdict(list)
    for r in rows:
        if r['arm'] == arm: by[r['seed']].append(r)
    for v in by.values(): v.sort(key=lambda r: r['A'])
    n = min(len(v) for v in by.values()); return np.array([max(np.median([v[i]['A'] for v in by.values()]), 256) for i in range(n)]), np.array([[key(v[i]) for i in range(n)] for s, v in sorted(by.items())])


def band(ax, rows, arm, key, color, ls, label=None):
    if not any(r['arm'] == arm for r in rows): return
    x, y = curves(rows, arm, key); ax.fill_between(x, np.quantile(y, 0.25, 0), np.quantile(y, 0.75, 0), color=color, alpha=0.2, linewidth=0); ax.plot(x, np.median(y, 0), color=color, ls=ls, label=label)


def share_theory(alpha, m=3, n=3, it=4000):
    """Mass on the rules of the problem at the fixed point of w <- alpha w^m / sum w^m + (1 - alpha) / n, from just off the flat point."""
    w = np.full(n, 1 / n); w[0] += 1e-3; w[1:] -= 1e-3 / (n - 1)
    for _ in range(it): t = w ** m; w = alpha * t / t.sum() + (1 - alpha) / n
    return float((w ** m).sum())


def weights():
    t = {k: rd(f'k{k}_W_train') + rd(f'k{k}_W_train_controls') + rd(f'k{k}_W_train_self2') for k in (3, 6)}; lab = rd('k3c_W_train') + rd('k3c_W_train_controls'); st2 = rd('k3_P_train')
    fig, ax = plt.subplots(2, 3, figsize=(16, 9.6), constrained_layout=True); (A, B, C), (D, E, G) = ax
    for arm, name, col, ls in ARMS:
        band(A, t[3], arm, lambda r: r['valid3'], col, ls, name); band(B, t[6], arm, lambda r: r['valid3'], col, ls); band(C, t[3], arm, lambda r: r['loss'], col, ls)
        if arm not in ('acc_self2', 'acc_teacher_self'): band(D, lab, arm, lambda r: r['solve_min'], col, ls)    # selected teacher strings: none is accepted in most seeds, so there is no common axis of accepted strings
    for P, k in ((A, 3), (B, 6)):
        P.axhline(ML[k], color='k', ls='--', label='best fit by maximum likelihood, noise-free'); P.axhline(1 / 3, color='k', ls=':', label='chance'); P.set_ylabel('top-level triples in own samples that are a rule'); P.set_ylim(0.25, 1.3); P.set_yticks([0.4, 0.6, 0.8, 1.0])
    C.set_yscale('log'); C.set_ylabel('population loss, nats'); F.plain(C, [0.5, 1, 2, 5, 10, 20])
    D.axhline(0.26, color='k', ls='--', label='limit set by the token rows'); D.axhline(0.26 / 27, color='k', ls=':', label='a flat top'); D.set_ylabel('own samples that solve their problem, lowest of the three problems'); D.set_ylim(-0.01, 0.4); D.set_yticks([0, 0.1, 0.2, 0.3])
    for arm, name, col, ls in (('acc_own', 'own samples that pass', 'C0', '-'), ('acc_clean', 'strings of the noise-free world', 'C4', '--'), ('acc_twin', 'passing samples of a twin that has practiced', 'C5', '-')): band(E, st2, arm, lambda r: r['valid3'], col, ls, name)
    E.axhline(ML[3], color='k', ls='--'); E.axhline(1 / 3, color='k', ls=':'); E.set_ylabel('top-level triples in own samples that are a rule'); E.set_ylim(0.25, 1.3); E.set_yticks([0.4, 0.6, 0.8, 1.0])
    mix = collections.defaultdict(dict)                                              # own share of the credited strings, learner with problems
    for r in rd('k3c_W_train_mix'):
        if r['A'] + r['T'] >= mix[float(r['arm'].split(':')[1])].get(r['seed'], (-1, 0))[0]: mix[float(r['arm'].split(':')[1])][r['seed']] = (r['A'] + r['T'], r['top_right'])
    al = np.linspace(0, 1, 201); G.plot(al, [share_theory(a) for a in al], color='k', label='fixed point of the update, on paper'); G.plot([1 / 3, 1 / 3], [0, 0.6], color='k', ls=':', label='threshold, one over the number of children')
    rng = np.random.default_rng(0)
    for i, (a, d) in enumerate(sorted(mix.items())):
        y = np.array([v[1] for v in d.values()]); G.scatter(a + 0.012 * rng.uniform(-1, 1, len(y)), y, color='C0', alpha=0.5, label='learners, end of practice' if i == 0 else None); G.plot([a - 0.025, a + 0.025], [np.median(y)] * 2, color='C0')
    G.set_xlabel('share of own passed samples among the credited strings'); G.set_ylabel("the root's mass on the rules of its problem"); G.set_ylim(0, 1.45); G.set_yticks([0, 0.25, 0.5, 0.75, 1])
    for P in ax.ravel()[:5]: P.set_xscale('log'); P.set_xlabel('accepted strings')
    A.set_title('(a) Three root states: the top-level rule'); B.set_title('(b) Six root states: the top-level rule'); C.set_title('(c) Three root states: population loss')
    D.set_title('(d) Problem given, one root state per problem'); E.set_title('(e) After practice: other positives, three root states'); G.set_title('(f) Problem given: own share of the positives')
    h, l = A.get_legend_handles_labels(); n = len(h) - 2; A.legend(h[n:], l[n:], loc='upper left'); D.legend(loc='upper left'); E.legend(loc='upper left'); G.legend(loc='upper left'); fig.legend(h[:n], l[:n], loc='outside lower center', ncols=3)
    F.save(fig, 'dialect_positives')


def context():
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.2), constrained_layout=True); A, B, C = ax; stages = STAGES; x = np.arange(len(stages))
    for k, ls, mk in ((3, '-', 'o'), (6, '--', 's')):
        cr = {s: rd(f'k{k}_{s}_cross') for s in stages}
        for src, name, col in (('own', 'own samples', 'C0'), ('twin', "a twin's samples", 'C2'), ('world', 'noise-free world strings', 'C4')):
            y = np.array([[r[f'acc_{src}'] for r in cr[s]] for s in stages]); A.fill_between(x, np.quantile(y, 0.25, 1), np.quantile(y, 0.75, 1), color=col, alpha=0.2, linewidth=0)
            A.plot(x, np.median(y, 1), color=col, ls=ls, marker=mk, label=f'{name}, {"three" if k == 3 else "six"} root states')
        A.axhline(k / 9, color='k', ls=':')
        for P, s, lss in ((B if k == 3 else C, 'W', ':'), (B if k == 3 else C, 'P', '-')):
            for src, name, col in (('own', 'own candidates', 'C0'), ('twin', "a twin's candidates", 'C2')):
                y = np.array([[r[f'best_{src}_P{p}'] for p in PS] for r in cr[s]]); P.fill_between(PS, np.quantile(y, 0.25, 0), np.quantile(y, 0.75, 0), color=col, alpha=0.2, linewidth=0)
                P.plot(PS, np.median(y, 0), color=col, ls=lss, marker='o', label=f'{name}, {"after Watching" if s == "W" else "after practice"}')
    A.plot([], [], color='k', ls=':', label='share of the rules the learner writes'); A.set_xticks(x); A.set_xticklabels(STAGE_NAMES); A.set_xlabel('accepted own strings in practice'); A.set_ylabel('passing strings that the own check accepts')
    A.set_ylim(-0.05, 2.1); A.set_yticks([0, 0.25, 0.5, 0.75, 1]); A.set_title('(a) What the own check accepts'); A.legend(loc='upper left', ncols=2)
    for P, t in ((B, '(b) Best of P candidates, three root states'), (C, '(c) Best of P candidates, six root states')):
        P.set_xscale('log', base=2); P.set_xticks(PS); P.set_xticklabels([str(p) for p in PS]); P.set_xlabel('candidates in context, P'); P.set_ylabel('the candidate with the best score passes'); P.set_title(t); P.set_ylim(0, 1.5); P.set_yticks([0, 0.25, 0.5, 0.75, 1]); P.legend(loc='upper left')
    F.save(fig, 'dialect_context')


def memory():
    """Practice under a verdict the learner has learned (a memory of the triples it has read in teacher strings) in place of the token verdict."""
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.2), constrained_layout=True); A, B, C = ax
    learners = (('k3', 'three root states', 'C0'), ('k6', 'six root states', 'C1'), ('k3c', 'problem given, one root state per problem', 'C2'))
    verdicts = (('_mem', 'acc_own_mem', 'memory: read more often than a uniform draw', '-'), ('_mem2', 'acc_own_mem2', "memory: at least half the table's largest count", '--'))
    prec = lambda r: 1. if r['mem_prec_own'] is None else r['mem_prec_own']
    for tagname, name, col in learners:
        for suf, arm, vname, ls in verdicts:
            rows = rd(f'{tagname}_W_train{suf}'); band(A, rows, arm, prec, col, ls)
            band(C if tagname == 'k3c' else B, rows, arm, (lambda r: r['solve_min']) if tagname == 'k3c' else (lambda r: r['valid3']), col, ls)
        band(C if tagname == 'k3c' else B, rd(f'{tagname}_W_train'), 'acc_own_free', (lambda r: r['solve_min']) if tagname == 'k3c' else (lambda r: r['valid3']), col, ':')
    A.set_ylabel('own samples the memory passes that are valid'); A.set_ylim(-0.05, 1.05); A.set_title('(a) How often the learned verdict is right')
    B.axhline(1 / 3, color='k', ls=':'); B.set_ylabel('top-level triples in own samples that are a rule'); B.set_ylim(-0.05, 1.05); B.set_title('(b) Without problems: the top-level rule')
    C.axhline(0.26, color='k', ls='--'); C.set_ylabel('own samples that solve their problem'); C.set_ylim(-0.01, 0.3); C.set_title('(c) Problem given: the hardest of the three problems')
    for P in ax: P.set_xscale('log'); P.set_xlabel('accepted strings')
    h = [plt.Line2D([], [], color=col) for _, _, col in learners] + [plt.Line2D([], [], color='k', ls=ls) for _, _, _, ls in verdicts] + [plt.Line2D([], [], color='k', ls=':')]
    fig.legend(h, [name for _, name, _ in learners] + [vname for _, _, vname, _ in verdicts] + ['token verdict'], loc='outside lower center', ncols=3)
    F.save(fig, 'dialect_memory')


if __name__ == '__main__': weights(); context(); memory()
