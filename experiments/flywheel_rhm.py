"""The flywheel on the RHM stack (user, 29 Nov 2026): own samples are right at the low levels and wrong above; a reader seeded by teacher strings
checks them; how far a sample gets is the reward for the writer; a repaired level makes teacher strings readable one level further up.
World and tied idealisation of attractor_lock_rhm.py: v symbols, m productions per symbol, pairs, depth L, a fixed set of P teacher strings that is
read again whenever the units of a level change; reader = inverse of the writer's tables. Every level has two Hebbian memories in the units of the
level below: the pair memory (which pairs of child units occurred; a stored pair is the node's state) and the context memory M[i, j] (how often
state i stood left of state j under one parent). The symbol units of a level (v of them) map states to units:
  watch:    likelihood clustering of the states by sibling context (spectral start, k-means, hard EM), teacher strings only.
  reward:   start from watch, then practice. An own sample at this level: a pair of units (u, u') drawn from the pairs that teacher strings showed
            (read with the current units), each unit writes one of its states (i, j). Verdict: the context memory holds (i, j), i.e. the sample gets
            past this level in a reader that only teacher strings have shaped. w[u, i] = pass rate of state i when unit u writes it (unit, state,
            verdict: three factors; u may write states it does not hold = exploration). Three moves, all from w:
              move:  every state goes to the unit where it passes most often;
              merge: two units whose states pass in each other's place (>= TH_MERGE of the rate in their own) become one;
              seed:  a unit left empty takes the most common state of the unit whose own samples pass least often (< TH_SEED of the median unit).
            In expectation over own samples ('reward'), or with nt sampled verdicts for every (unit, state) pair in every move ('reward_ntX': every unit
            tries every state, untargeted exploration).
  reward_move: only the first move (no merge, no seed).
  reward0:  practice from random units (no likelihood clustering first).
  own_ntX:  sampled verdicts only where they are needed. Per round nt own samples per state, written by the unit that holds it; a unit whose samples
            pass less often than TH_SEED of the median unit is seeded from (an empty unit takes its most common state), and its states then choose
            between the two units by 2 nt further verdicts each; a single state that passes less than half as often as its unit (checked twice) is
            tried nt times by every unit and goes to the best one if it passes there more than twice as often (+ 2) as at home. No merge, so a symbol may end up in two units.
A level has V + SPARE units; likelihood clustering uses V of them, practice may use the rest.
Second batch (controls for the spare units; `python flywheel_rhm.py extra`):
  watch40, watch48: likelihood clustering into 40 / 48 units, teacher strings only (a symbol may then sit in several units).
  reward48: watch48, then practice with verdicts in expectation (48 units).
  recruit, dream: attractor_lock_rhm.py (memory alone with a greedy completion that knows m; unit dreams completed by the memory).
Part 1 (one level): quality of the units against the number of sibling pairs.
Part 2 (stack, depth 3-5, levels learned from the tokens up): own samples valid up to every level, fresh strings read up to every level, units per level,
        and how much the verdict says: per node of an own sample whose children are valid, does the context memory hold the two child states when the
        node is valid / when it is not; the same for fresh teacher strings.
Usage: python flywheel_rhm.py [report]   (report = replot from the saved arrays)"""
import os, sys
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
from multiprocessing import Pool
from tqdm.auto import tqdm
from unlock_escape_rate_check import rules
from unlock_stack_check import sample, nmi, draw, V
from attractor_lock_rhm import counts, watch, units, tc

OUT = '/nfs/gatsbystor/jbauer/generative-learning/results/flywheel_rhm/flywheel_rhm.npz'; FIG = '/nfs/nhome/live/jbauer/generative-learning/reports/flywheel-rhm.png'
MS, X1, XS, DEPTHS, SEEDS1, SEEDS, NTEST, ROUNDS, TH_MERGE, TH_SEED, SPARE = [4, 8], [0.5, 1, 1.5, 2, 3, 4, 8, 16], [0.5, 1, 2, 4, 8, 16, 32, 64], [3, 4, 5], 16, 8, 5000, 20, 0.75, 0.8, 8; K = V + SPARE
MODES = ['watch', 'reward', 'reward_nt64', 'reward_move', 'reward0', 'own_nt16', 'own_nt64', 'recruit', 'dream']; MODES_B = ['watch40', 'watch48', 'reward48']; KMAX = V + 16; OUT_B = OUT.replace('.npz', '_extra.npz')

# ---- practice
def passrate(M, z, k):
    """w[u, i]: probability that an own sample gets past this level when unit u writes state i. u stands left or right as often as teacher strings
    showed it, its sibling unit is drawn from the unit pairs that teacher strings showed and writes one of its states."""
    F = (M > 0).astype(float); Z = np.eye(k)[z]; rL, rR = M.sum(1), M.sum(0); C = Z.T @ M @ Z; cL, cR = C.sum(1), C.sum(0)
    PL = Z * rL[:, None]; PL = PL / np.maximum(PL.sum(0), 1e-12); PR = Z * rR[:, None]; PR = PR / np.maximum(PR.sum(0), 1e-12)   # p(state | unit) as left / right sibling
    wL = (C / np.maximum(cL[:, None], 1e-12)) @ PR.T @ F.T; wR = (C / np.maximum(cR[None], 1e-12)).T @ PL.T @ F; side = (cL / np.maximum(cL + cR, 1e-12))[:, None]
    return side * wL + (1 - side) * wR

def practice(M, z, k, rng, nt=0, moves=('move', 'merge', 'seed')):
    z = z.copy(); n = len(M); cnt = M.sum(1) + M.sum(0); ar = np.arange(n); trials = 0
    def rates():
        nonlocal trials; w = passrate(M, z, k)
        if nt: w = rng.binomial(nt, w.clip(0, 1)) / nt; trials += w.size * nt
        return w
    def move():
        w = rates(); live = np.bincount(z, minlength=k) > 0; best = np.where(live[:, None], w, -1).argmax(0); go = w[best, ar] > w[z, ar]; z[go] = best[go]
    def merge():
        w = rates(); Zc = np.eye(k)[z] * cnt[:, None]; mass = Zc.sum(0); A = (w @ Zc) / np.maximum(mass, 1e-12)   # A[u, u']: pass rate of the states of u' when u writes them
        ratio = A / np.maximum(np.diag(A), 1e-12)[None]; sym = np.minimum(ratio, ratio.T); sym[np.diag_indices(k)] = 0; sym[mass == 0] = 0; sym[:, mass == 0] = 0; done = np.zeros(k, bool)
        for u, u2 in zip(*np.unravel_index(np.argsort(-sym, axis=None), sym.shape)):
            if sym[u, u2] < TH_MERGE: break
            if done[u] or done[u2]: continue
            a, b = (u, u2) if mass[u] >= mass[u2] else (u2, u); z[z == b] = a; done[a] = done[b] = True
    def seed():
        w = rates(); size = np.bincount(z, minlength=k); Zc = np.eye(k)[z] * cnt[:, None]; own = (w * Zc.T).sum(1) / np.maximum(Zc.sum(0), 1e-12)   # pass rate of a unit's own samples
        cand = [u for u in np.argsort(own) if size[u] > 1 and own[u] < TH_SEED * np.median(own[size > 0])]
        for f, u in zip(np.flatnonzero(size == 0), cand): i = np.flatnonzero(z == u); z[i[np.argmax(cnt[i])]] = f
    for _ in range(ROUNDS):
        z0 = z.copy(); move()
        if 'merge' in moves: merge()
        if 'seed' in moves: seed()
        if (z == z0).all(): break
    move()
    if 'merge' in moves: merge()
    return z, trials

def practice_own(M, z, k, rng, nt):
    """sampled verdicts only where they are needed: every state in the unit that holds it; the states of a unit that was seeded from, in that unit and in the seed"""
    z = z.copy(); n = len(M); cnt = M.sum(1) + M.sum(0); ar = np.arange(n); trials = 0; pairs = []
    for _ in range(ROUNDS):
        w = passrate(M, z, k)
        for f, u in pairs: i = np.flatnonzero(z == u); a, b = rng.binomial(nt, w[u, i].clip(0, 1)), rng.binomial(nt, w[f, i].clip(0, 1)); trials += 2 * len(i) * nt; z[i[b > a]] = f
        w = passrate(M, z, k); passed = rng.binomial(nt, w[z, ar].clip(0, 1)) / nt; trials += n * nt; size = np.bincount(z, minlength=k)
        own = np.bincount(z, weights=cnt * passed, minlength=k) / np.maximum(np.bincount(z, weights=cnt, minlength=k), 1e-12); cand = [u for u in np.argsort(own) if size[u] > 1 and own[u] < TH_SEED * np.median(own[size > 0])]; pairs = []
        low = np.flatnonzero((passed < 0.5 * own[z]) & (size[z] > 1) & ~np.isin(z, cand)); again = rng.binomial(nt, w[z[low], low].clip(0, 1)) / nt; trials += len(low) * nt; stray = low[(passed[low] + again) / 2 < 0.5 * own[z[low]]]; moved = 0
        for i in stray:   # a state that passes less than half as often as its unit (in two rounds of nt) is tried by every unit and goes where it passes most often
            live = np.flatnonzero(size > 0); t = rng.binomial(nt, w[live, i].clip(0, 1)); trials += len(live) * nt
            if t.max() >= 2 * t[live == z[i]][0] + 2: z[i] = live[t.argmax()]; moved += 1
        for f, u in zip(np.flatnonzero(size == 0), cand): i = np.flatnonzero(z == u); z[i[np.argmax(cnt[i])]] = f; pairs.append((f, u))
        if not pairs and not moved: break
    return z, trials

def units_fw(M, m, rng, mode):
    if mode in ('watch', 'recruit', 'dream'): return units(M, V, m, rng, mode), 0
    if mode in ('watch40', 'watch48'): return watch(M, int(mode[5:]), rng), 0
    if mode == 'reward48': return practice(M, watch(M, 48, rng), 48, rng)
    if mode == 'reward0': return practice(M, rng.integers(V, size=len(M)), K, rng)
    nt = int(mode.split('nt')[1]) if 'nt' in mode else 0; z = watch(M, V, rng)
    return practice_own(M, z, K, rng, nt) if mode.startswith('own') else practice(M, z, K, rng, nt=nt, moves=('move',) if mode == 'reward_move' else ('move', 'merge', 'seed'))

def pure(z, zt, cnt):
    """share of the states (weighted by how often they occur) that sit in a unit holding one symbol only"""
    one = np.array([len(np.unique(zt[z == u])) == 1 for u in range(z.max() + 1)]); return float(cnt[one[z]].sum() / cnt.sum())

# ---- part 1: one level
def level(a):
    modes, m, x, seed = a; rng = np.random.default_rng([seed, m, int(100 * x)]); R = [rules(V, m, rng) for _ in range(2)]; tok, _ = sample(R, int(x * tc(m)), rng)
    pair = tok[:, 0::2] * V + tok[:, 1::2]; N = counts(pair[:, 0], pair[:, 1], V * V); seen = N.sum(1) + N.sum(0) > 0; M = N[seen][:, seen]
    truth = np.full(V * V, -1); truth[R[0][:, :, 0] * V + R[0][:, :, 1]] = np.arange(V)[:, None]; zt = truth[seen]; res = dict(cover=float((M > 0).sum() / (V * m ** 3)))
    for mode in modes: z, tr = units_fw(M, m, np.random.default_rng([seed, m, int(100 * x), 1]), mode); res[f'q_{mode}'] = nmi(z, zt); res[f'exact_{mode}'] = float(nmi(z, zt) > 0.9999); res[f'pure_{mode}'] = pure(z, zt, M.sum(1) + M.sum(0)); res[f'trials_{mode}'] = tr / tc(m)
    return res

# ---- part 2: the stack
def parse_nodes(tok, R):
    """per level, which nodes are valid together with everything below them"""
    v = R[0].shape[0]; ok = np.ones(tok.shape, bool); out = []
    for h in range(1, len(R) + 1):
        inv = np.full((v, v), -1); inv[R[h - 1][:, :, 0], R[h - 1][:, :, 1]] = np.arange(v)[:, None]; up = inv[tok[:, 0::2], tok[:, 1::2]]; ok = (up >= 0) & ok[:, 0::2] & ok[:, 1::2]; out.append(ok); tok = np.maximum(up, 0)
    return out

def stack(a):
    mode, m, depth, P, seed = a; rng = np.random.default_rng([seed, m, depth, P]); R = [rules(V, m, rng) for _ in range(depth)]; tok, st = sample(R, P, rng); tk, sk = sample(R, NTEST, rng)
    sym, symk, ns, read, gen, q, rd, tfam, trials = tok, tk, V, np.ones(tk.shape, bool), [], [], [], [], 0
    for h in range(1, depth + 1):
        pair, pairk = sym[:, 0::2] * ns + sym[:, 1::2], symk[:, 0::2] * ns + symk[:, 1::2]; uniq, inv = np.unique(pair, return_inverse=True); state = inv.reshape(pair.shape); n = len(uniq)
        pos = np.searchsorted(uniq, pairk).clip(0, n - 1); read = (uniq[pos] == pairk) & read[:, 0::2] & read[:, 1::2]; rd.append(read.mean()); cnt = np.bincount(state.ravel(), minlength=n)
        if h == depth: gen.append((uniq, cnt, None, ns, None)); break
        M = counts(state[:, 0::2], state[:, 1::2], n); z, tr = units_fw(M, m, rng, mode); trials += tr / tc(m) / 2 ** (depth - h - 1); gen.append((uniq, cnt, z, ns, M)); both = read[:, 0::2] & read[:, 1::2]
        tfam.append((M[pos[:, 0::2], pos[:, 1::2]] > 0)[both].mean() if both.any() else np.nan)   # fresh teacher strings: sibling states that the context memory holds
        sym, symk, ns = z[state], np.where(read, z[pos], KMAX), KMAX + 1; q.append(nmi(symk[read], (sk[h] // m)[read]) if read.any() else np.nan)
    x = draw(np.tile(gen[-1][1].astype(float), (NTEST, 1)), rng)[:, None]; verdict = {}   # own samples: a stored top pair, then every unit -> one of its states, down to the tokens
    for h in range(depth, 0, -1):
        uniq, cnt, z, ns, _ = gen[h - 1]; code = uniq[x]; x = np.stack([code // ns, code % ns], 2).reshape(NTEST, -1)
        if h > 1: ub, cb, zb, _, Mb = gen[h - 2]; Wt = np.zeros((KMAX + 1, len(ub))); Wt[zb, np.arange(len(ub))] = cb; Wt[Wt.sum(1) == 0] = 1; x = draw(Wt[x.ravel()], rng).reshape(NTEST, -1); verdict[h] = Mb[x[:, 0::2], x[:, 1::2]] > 0   # per node of level h: do its two child states pass?
    ok = parse_nodes(x, R); pad = [np.nan] * (max(DEPTHS) - depth); hit, false = [], []
    for h in range(2, depth + 1): kids = ok[h - 2][:, 0::2] & ok[h - 2][:, 1::2]; good, bad = kids & ok[h - 1], kids & ~ok[h - 1]; hit.append(verdict[h][good].mean() if good.any() else np.nan); false.append(verdict[h][bad].mean() if bad.any() else np.nan)
    return dict(valid=[o.all(1).mean() for o in ok] + pad, node_valid=[o.mean() for o in ok] + pad, read=rd + pad, q=q + pad + [np.nan], hit=hit + pad + [np.nan], false=false + pad + [np.nan], tfam=tfam + pad + [np.nan], trials=trials)

def job(a): return dict(level=level, stack=stack)[a[0]](a[1:])

def run(modes, out_file):
    j1 = [('level', tuple(modes), m, x, s) for m in MS for x in X1 for s in range(SEEDS1)]; j2 = [('stack', mode, m, d, int(x * tc(m)), s) for mode in modes for m in MS for d in DEPTHS for x in XS for s in range(SEEDS)]
    with Pool(26) as pool: out = list(tqdm(pool.imap(job, j2[::-1] + j1, chunksize=1), total=len(j1 + j2)))
    o2, o1 = out[:len(j2)][::-1], out[len(j2):]; res = {}
    for k in o1[0]: res['l_' + k] = np.array([o[k] for o in o1], float).reshape(len(MS), len(X1), SEEDS1)
    for k in o2[0]: res['s_' + k] = np.array([o[k] for o in o2], float).reshape(len(modes), len(MS), len(DEPTHS), len(XS), SEEDS, *np.shape(o2[0][k]))
    os.makedirs(os.path.dirname(out_file), exist_ok=True); np.savez(out_file, **res)

NAME = dict(watch='watching only (likelihood clustering, 32 units)', watch40='watching only, 40 units', watch48='watching only, 48 units', reward='+ practice, verdicts in expectation', reward48='48 units + practice, verdicts in expectation',
            reward_nt64='+ practice, every unit tries every state 64 times', own_nt16='+ practice, 16 own samples per state and round', own_nt64='+ practice, 64 own samples per state and round',
            reward_move='+ practice, states move only (no merge, no seed)', reward0='practice from random units', recruit='memory alone, greedy completion (knows m)', dream='unit dreams completed by the memory (knows m)')

def report():
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    d = dict(np.load(OUT)); modes = list(MODES); f = lambda a: ' '.join(f'{x:5.2f}' for x in a); mean = lambda a: np.nanmean(a, -1)
    if os.path.exists(OUT_B): e = np.load(OUT_B); modes += MODES_B; d.update({k: (np.concatenate([d[k], e[k]]) if k.startswith('s_') else e[k]) for k in e.files if k != 'l_cover'})
    for im, m in enumerate(MS):
        print(f'\n===== m = {m}, T_c = {tc(m):.0f} sibling pairs\n  one level, sibling pairs / T_c =', f(X1), '\n    valid sibling pairs of states in the context memory', f(mean(d['l_cover'][im])))
        for mode in modes: print(f'    {NAME[mode]:48s} quality', f(mean(d[f"l_q_{mode}"][im])), '| every unit right', f(mean(d[f"l_exact_{mode}"][im])), '| states in a unit with one symbol', f(mean(d[f"l_pure_{mode}"][im])), '| verdicts / T_c', ' '.join(f'{x:6.1f}' for x in mean(d[f"l_trials_{mode}"][im])))
        print('  stack, strings / T_c =', f(XS))
        for i, depth in enumerate(DEPTHS):
            for k, mode in enumerate(modes):
                print(f'    depth {depth} {NAME[mode]:48s} own samples valid to the root', f(mean(d['s_valid'][k, im, i, :, :, depth - 1])), '| fresh strings read to the root', f(mean(d['s_read'][k, im, i, :, :, depth - 1])), '| own strings / T_c', ' '.join(f'{x:6.1f}' for x in mean(d['s_trials'][k, im, i])))
            k = modes.index('watch')
            for h in range(depth): print(f'      watching, level {h + 1}: own samples valid up to here', f(mean(d['s_valid'][k, im, i, :, :, h])), '| units', f(mean(d['s_q'][k, im, i, :, :, h])) if h < depth - 1 else '')
            for h in range(depth - 1): print(f'      watching, nodes of level {h + 2} with valid children: child states pass if the node is valid', f(mean(d['s_hit'][k, im, i, :, :, h])), '| if not', f(mean(d['s_false'][k, im, i, :, :, h])), '| fresh teacher strings', f(mean(d['s_tfam'][k, im, i, :, :, h])))
    im = MS.index(8); i = DEPTHS.index(5); P = np.array(XS); w, h0 = plt.rcParams['figure.figsize']; fig, ax = plt.subplots(2, 2, figsize=(2.7 * w, 1.9 * h0), constrained_layout=True); ax = ax.ravel(); k = modes.index('watch'); cl = plt.cm.viridis(np.linspace(0, 0.9, 4))
    for h in range(4): ax[0].plot(P, mean(d['s_q'][k, im, i, :, :, h]), marker='o', color=cl[h], label=f'units of level {h + 1}')
    ax[0].plot(P, mean(d['s_valid'][k, im, i, :, :, 4]), marker='s', color='k', ls='--', label='own samples valid to the root'); ax[0].set_ylabel('quality of the units / share of own samples'); ax[0].set_title('(a) watching only, 32 units, 5 levels:\nevery level is worse than the one below')
    for h in range(4):
        ax[1].plot(P, mean(d['s_hit'][k, im, i, :, :, h]), marker='o', color=cl[h], label=f'own sample, level-{h + 2} node valid'); ax[1].plot(P, mean(d['s_false'][k, im, i, :, :, h]), marker='x', ls=':', color=cl[h], label=f'own sample, level-{h + 2} node not valid')
    ax[1].plot(P, mean(d['s_tfam'][k, im, i, :, :, 3]), color='k', lw=0.8, label='fresh teacher string, level-5 node'); ax[1].set_ylabel('share of nodes whose two child states\nthe context memory holds'); ax[1].set_title('(b) the verdict: valid own nodes pass as often as\nteacher strings, nodes that are not valid seldom')
    sty = dict(watch=('k', '-'), watch48=('0.5', '-'), reward=('C3', '-'), own_nt16=('C1', ':'), own_nt64=('C1', '--'), recruit=('C0', '--')); shown = [mo for mo in sty if mo in modes]
    for mode in shown: ax[2].plot(P, mean(d['s_valid'][modes.index(mode), im, i, :, :, 4]), marker='o', color=sty[mode][0], ls=sty[mode][1], label=NAME[mode])
    ax[2].set_xlabel('teacher strings / $T_c$'); ax[2].set_title('(c) 5 levels, against the teacher strings')
    for mode in shown:
        if mode == 'reward': continue
        kk = modes.index(mode); ax[3].plot(P + mean(d['s_trials'][kk, im, i]), mean(d['s_valid'][kk, im, i, :, :, 4]), marker='o', color=sty[mode][0], ls=sty[mode][1], label=NAME[mode])
    ax[3].set_xlabel('(teacher strings + own strings) / $T_c$'); ax[3].set_title('(d) 5 levels, against all strings used')
    for a in ax[:3]: a.set_xscale('log'); a.set_xticks(XS); a.set_xticklabels(XS); a.minorticks_off()
    for a in ax[:2]: a.set_xlabel('teacher strings / $T_c$')
    ax[3].set_xscale('log')
    for a in ax[2:]: a.set_ylabel('share of own samples valid to the root')
    for a in ax: a.legend(loc='center left', bbox_to_anchor=(1.01, 0.5))
    fig.savefig(FIG, dpi=150, facecolor='white'); print(FIG)

if __name__ == '__main__':
    if len(sys.argv) == 1: run(MODES, OUT)
    if sys.argv[1:] == ['extra']: run(MODES_B, OUT_B)
    report()
