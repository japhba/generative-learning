"""Every registered prediction of READBACK_CONTRAST_PROTOCOL.md against the stored runs: held or failed, with the numbers.
Medians over seeds unless the prediction names a share of seeds (as registered).

    python readback_contrast_verdicts.py
"""
import json
import numpy as np
from readback_contrast_figure import load, curves, strength, RES, TOTAL, OWN

OUT = []


def med(rows, arm, key, x=OWN, **kw): xs, y = curves(rows, arm, key, x, **kw); return xs, np.median(y, 0), y


def say(tag, ok, text): OUT.append(dict(tag=tag, held=bool(ok), text=text)); print(f"{tag:4s} {'held  ' if ok else 'FAILED'} {text}")


def f(v): return f'{float(v):.3f}'


def run_C():
    _, C = load('S_arms'); x, L, Lall = med(C, 'contrast', 'loss'); _, r2, r2all = med(C, 'contrast', strength(2)); _, r3, r3all = med(C, 'contrast', strength(3)); start = L[0]
    a, b = r2[x <= 200_000][-1], r3[x <= 600_000][-1]
    say('C1', a > 0.85 and b > 0.8 and 0.17 <= L.min() <= 0.26 and r2[-1] > 0.9 and r3[-1] > 0.9 and L[-1] - L.min() <= 0.08, f'contrast: level 2 at {f(a)} by 0.2M, level 3 at {f(b)} by 0.6M; lowest loss {f(L.min())} at {x[L.argmin()]:,}; end rules {f(r2[-1])}, {f(r3[-1])}; end loss {f(L[-1])} (mean {f(Lall[:, -1].mean())}, largest {f(Lall[:, -1].max())})')
    _, Lt, _ = med(C, 'contrast_teacher', 'loss'); _, t2, _ = med(C, 'contrast_teacher', strength(2)); _, t3, _ = med(C, 'contrast_teacher', strength(3))
    say('C2', np.abs(Lt - start).max() <= 0.05 and np.abs(t2 - 0.61).max() <= 0.05 and np.abs(t3 - 0.24).max() <= 0.05, f'contrast_teacher: loss {f(start)} to {f(Lt[-1])}, rules end at {f(t2[-1])}, {f(t3[-1])}')
    res = {}
    for arm in ('contrast_twin', 'contrast_stale'): xs, Lm, La = med(C, arm, 'loss'); res[arm] = (Lm.min(), xs[Lm.argmin()], (La[:, -1] > 1).mean(), Lm[-1])
    ratio = max(res['contrast_twin'][1], res['contrast_stale'][1]) / min(res['contrast_twin'][1], res['contrast_stale'][1])
    say('C3', all(v[0] < 0.5 and v[2] >= 0.9 and v[3] > start for v in res.values()) and ratio <= 2, '; '.join(f'{k}: lowest {f(v[0])} at {v[1]:,}, end {f(v[3])}, above 1 nat in {v[2]:.0%}' for k, v in res.items()) + f'; lowest reached within a factor {ratio:.2f}')
    _, Ll, Lla = med(C, 'contrast_lag', 'loss'); say('C4', abs(Ll.min() - L.min()) <= 0.03, f'contrast_lag (64 batches): lowest {f(Ll.min())} against {f(L.min())}, end {f(Ll[-1])}')
    xc, Lc, _ = med(C, 'cws', 'loss'); _, c2, _ = med(C, 'cws', strength(2)); _, c3, _ = med(C, 'cws', strength(3)); _, cr2, _ = med(C, 'cws', 'read2'); _, cr3, _ = med(C, 'cws', 'read3')
    _, Ls, _ = med(C, 'cws_sleep', 'loss'); _, sr2, _ = med(C, 'cws_sleep', 'read2'); _, sr3, _ = med(C, 'cws_sleep', 'read3'); _, Lf, _ = med(C, 'cws_frozen', 'loss'); xt, Lte, _ = med(C, 'teacher', 'loss', TOTAL)
    below = all((np.interp(np.log(xt[xt >= 100_000]), np.log(med(C, arm, 'loss', TOTAL)[0][1:]), med(C, arm, 'loss', TOTAL)[1][1:]) < Lte[xt >= 100_000]).all() for arm in ('cws', 'cws_sleep', 'cws_frozen'))
    say('C5', c2[-1] > 0.9 and c3[-1] > 0.9 and Lc.min() <= L.min() + 0.03 and abs(cr2[-1] - 0.651) <= 0.02 and abs(cr3[-1] - 0.381) <= 0.02 and abs(Ls[-1] - Lc[-1]) <= 0.03 and abs(sr2[-1] - 0.651) <= 0.02 and abs(sr3[-1] - 0.381) <= 0.02 and abs(Lf.min() - L.min()) <= 0.03 and below,
        f'cws: rules {f(c2[-1])}, {f(c3[-1])}, lowest loss {f(Lc.min())} (contrast {f(L.min())}), reads {f(cr2[-1])}, {f(cr3[-1])}; cws_sleep: end {f(Ls[-1])} against {f(Lc[-1])}, reads {f(sr2[-1])}, {f(sr3[-1])}; cws_frozen: lowest {f(Lf.min())}; all three below teacher from 0.1M total samples on: {below}')
    _, Le, _ = med(C, 'em', 'loss', TOTAL); _, e2, _ = med(C, 'em', strength(2), TOTAL); _, e3, _ = med(C, 'em', strength(3), TOTAL)          # no own samples: counted by teacher strings
    say('C6', np.abs(Le - start).max() <= 0.05 and np.abs(e2 - e2[0]).max() <= 0.05 and np.abs(e3 - e3[0]).max() <= 0.05, f'em: loss {f(Le[0])} to {f(Le[-1])} (largest change {f(np.abs(Le - Le[0]).max())}), rules {f(e2[-1])}, {f(e3[-1])}')
    tied = lambda k, o: np.median([r[k] for r in C if r['arm'] == 'contrast|tied' and (r['O'] > 0) == o]); own = lambda k: np.median([r[k] for r in C if r['arm'] == 'contrast' and r['O'] == 0])
    d = max(abs(tied(f'read{l}', False) - own(f'read{l}')) for l in (1, 2, 3))
    say('C7', d <= 0.01 and abs(tied('read2', True) - 0.651) <= 0.02 and abs(tied('read3', True) - 0.381) <= 0.02 and tied('mi3', True) >= 1.8 * tied('mi3', False) and tied('ll3', True) < tied('ll3', False),
        f"tied reader at the checkpoint within {f(d)} of the Sleep-trained one; after contrast it reads {f(tied('read2', True))}, {f(tied('read3', True))}; information at level 3 {f(tied('mi3', False))} to {f(tied('mi3', True))} nats; log score {f(tied('ll3', False))} to {f(tied('ll3', True))}")
    v = {k: med(C, 'contrast', k)[1] for k in ('tread2', 'tread3', 'oread2', 'oread3')}
    say('C8', abs(v['tread2'][0] - 0.53) <= 0.03 and abs(v['tread3'][0] - 0.21) <= 0.03 and abs(v['oread2'][0] - 0.32) <= 0.03 and abs(v['oread3'][0] - 0.02) <= 0.03 and abs(v['oread2'][-1] - v['tread2'][-1]) <= 0.02 and abs(v['oread3'][-1] - v['tread3'][-1]) <= 0.02,
        f"as read at the start: teacher {f(v['tread2'][0])}, {f(v['tread3'][0])}, own {f(v['oread2'][0])}, {f(v['oread3'][0])}; at the end: teacher {f(v['tread2'][-1])}, {f(v['tread3'][-1])}, own {f(v['oread2'][-1])}, {f(v['oread3'][-1])}")
    say('kill C', not (L.min() >= 0.35 or res['contrast_stale'][3] <= L[-1]), f"contrast lowest {f(L.min())} (kill at 0.35 or above); contrast_stale end {f(res['contrast_stale'][3])} against {f(L[-1])}")
    _, Lw, _ = med(C, 'cws_wrote', 'loss'); _, w2, _ = med(C, 'cws_wrote', strength(2)); _, w3, _ = med(C, 'cws_wrote', strength(3))
    say('W1', np.abs(Lw - start).max() <= 0.05 and np.abs(w2 - 0.61).max() <= 0.05 and np.abs(w3 - 0.24).max() <= 0.05, f'cws_wrote: loss {f(start)} to {f(Lw[-1])} (largest {f(Lw.max())}), rules {f(w2[-1])}, {f(w3[-1])}')
    _, Lr, _ = med(C, 'cws_replay', 'loss'); _, p2, _ = med(C, 'cws_replay', strength(2)); _, p3, _ = med(C, 'cws_replay', strength(3))
    say('R1', abs(Lr.min() - Lc.min()) <= 0.03 and abs(Lr[-1] - Lc[-1]) <= 0.03 and p2[-1] > 0.9 and p3[-1] > 0.9, f'cws_replay: lowest {f(Lr.min())}, end {f(Lr[-1])} against cws {f(Lc.min())}, {f(Lc[-1])}; at the same number of own samples as the replay arm cws is at {f(np.interp(3_072_000, xc, Lc))}; rules {f(p2[-1])}, {f(p3[-1])}')
    _, P = load('S_arms_ptwin'); xp, Lp, Lpa = med(P, 'contrast_ptwin', 'loss'); early = Lp[xp < 200_000].min()
    say('T1', 0.35 <= early <= 0.55 and early >= L.min() + 0.15 and Lp[xp >= 1_000_000][0] > Lp[0] and (Lpa[:, -1] > 1).mean() >= 0.9, f'contrast_ptwin: lowest {f(early)} at {xp[Lp.argmin()]:,} (contrast {f(L.min())}); {f(Lp[xp >= 1_000_000][0])} at 1.06M; above 1 nat at the end in {(Lpa[:, -1] > 1).mean():.0%}, end {f(Lp[-1])}')
    _, Tw = load('S_arms_lr03_twins'); t2 = {a: (lambda t: (t[1].min(), t[0][t[1].argmin()], (t[2][:, -1] > 1).sum(), t[1][-1]))(med(Tw, a, 'loss')) for a in ('contrast_ptwin', 'contrast_twin')}
    say('T2', all(0.40 <= v[0] <= 0.55 and 130_000 <= v[1] <= 700_000 and v[2] >= 7 for v in t2.values()), 'rate 0.3: ' + '; '.join(f'{a}: lowest {f(v[0])} at {v[1]:,}, end {f(v[3])}, above 1 nat at the end in {v[2]} of 8' for a, v in t2.items()))
    return L, Lall


def run_L(Lall_C):
    _, C = load('S_arms'); x8, y8 = curves(C, 'contrast', 'loss', OWN, sel=lambda r: r['seed'] < 8); ref = np.median(y8, 0)[x8 <= 1_228_800].min(); out = []
    for n in (4, 8, 16, 32): _, Lm, La = med(load(f'S_arms_lag{n}')[1], 'contrast_lag', 'loss'); out.append((n, Lm.min(), La[:, -1].max()))
    say('L1', all(abs(lo - ref) <= 0.03 and hi < 0.35 for n, lo, hi in out[:3]), f'rate 3, contrast seeds 0 to 7 lowest {f(ref)}; ' + '; '.join(f'lag {n}: lowest {f(lo)}, largest end loss {f(hi)}' for n, lo, hi in out))
    _, L0, L0a = med(load('S_arms_lr03')[1], 'contrast', 'loss'); o2 = [(n,) + (lambda t: (t[1].min(), (t[2][:, -1] > 1).sum(), t[2][:, -1].max()))(med(load(f'S_arms_lr03_lag{n}')[1], 'contrast_lag', 'loss')) for n in (64, 256, 1024)]
    say('L2', abs(o2[0][1] - L0.min()) <= 0.03 and o2[0][3] < 0.35 and o2[2][2] >= 7, f'rate 0.3, no lag lowest {f(L0.min())}; ' + '; '.join(f'lag {n}: lowest {f(lo)}, above 1 nat at the end in {k} of 8, largest end loss {f(hi)}' for n, lo, k, hi in o2))


def run_E():
    _, E = load('Searly_arms_E'); _, L, La = med(E, 'contrast', 'loss'); _, r2, _ = med(E, 'contrast', strength(2)); _, r3, r3a = med(E, 'contrast', strength(3))
    say('E1', r2[-1] > 0.9 and (r3a[:, -1] < 0.4).mean() >= 0.75 and L[-1] < 0.55, f'contrast from the early checkpoint: level 2 {f(r2[-1])}; level 3 below 0.4 in {(r3a[:, -1] < 0.4).mean():.0%} (median {f(r3[-1])}); end loss median {f(L[-1])}, mean {f(La[:, -1].mean())}, lowest {f(L.min())}')
    sh = {a: (med(E, a, strength(3))[2][:, -1] > 0.5).mean() for a in ('cws', 'cws_replay', 'contrast')}
    say('E2', sh['cws'] >= 0.75 and sh['cws_replay'] >= 0.75 and sh['contrast'] < 0.75, 'level 3 above 0.5 at the end: ' + ', '.join(f'{a} {v:.0%}' for a, v in sh.items()) + f"; end loss cws {f(med(E, 'cws', 'loss')[1][-1])}, cws_replay {f(med(E, 'cws_replay', 'loss')[1][-1])} (lowest {f(med(E, 'cws_replay', 'loss')[1].min())})")


def run_D():
    _, D = load('F4_arms'); r = lambda arm, l: med(D, arm, strength(l)); start = med(D, 'contrast', 'loss')[1][0]
    say('D1', r('contrast', 2)[1][-1] > 0.95 and r('contrast', 3)[1][-1] > 0.9 and r('contrast', 4)[1][-1] < 0.1, f"contrast: rules {f(r('contrast', 2)[1][-1])}, {f(r('contrast', 3)[1][-1])}, {f(r('contrast', 4)[1][-1])}; loss lowest {f(med(D, 'contrast', 'loss')[1].min())}, end {f(med(D, 'contrast', 'loss')[1][-1])}")
    rd = [med(D, 'cws', f'read{l}')[1][-1] for l in (2, 3, 4)]; s4 = (r('cws', 4)[2][:, -1] > 0.5).mean()
    say('D2', s4 >= 0.75 and abs(rd[0] - 0.651) <= 0.02 and abs(rd[1] - 0.381) <= 0.02 and rd[2] > 0.08, f"cws: level 4 above 0.5 in {s4:.1%} (median {f(r('cws', 4)[1][-1])}, mean {f(r('cws', 4)[2][:, -1].mean())}); reads {f(rd[0])}, {f(rd[1])}, {f(rd[2])}; loss {f(med(D, 'cws', 'loss')[1][-1])}")
    fz = (r('cws_frozen', 4)[2][:, -1] < 0.1).mean(); say('D3', fz >= 0.9 and abs(r('teacher', 4)[1][-1]) < 0.02, f"cws_frozen: level 4 below 0.1 in {fz:.0%} (median {f(r('cws_frozen', 4)[1][-1])}); teacher: {f(r('teacher', 4)[1][-1])}, loss {f(med(D, 'teacher', 'loss')[1][-1])}")
    ss = (r('cws_sleep', 4)[2][:, -1] > 0.5).mean(); say('D4', ss >= 0.75, f"cws_sleep: level 4 above 0.5 in {ss:.1%} (median {f(r('cws_sleep', 4)[1][-1])}); loss {f(med(D, 'cws_sleep', 'loss')[1][-1])}")
    say('kill D', r('cws', 4)[1][-1] > r('cws_frozen', 4)[1][-1], f"level 4: cws {f(r('cws', 4)[1][-1])} against cws_frozen {f(r('cws_frozen', 4)[1][-1])}")
    sr = (r('cws_replay', 4)[2][:, -1] > 0.5).mean(); say('R2', sr >= 0.75, f"cws_replay: level 4 above 0.5 in {sr:.1%} (median {f(r('cws_replay', 4)[1][-1])}); loss {f(med(D, 'cws_replay', 'loss')[1][-1])}")
    d5 = {a: (med(D, a, strength(4), TOTAL)[1][-1], med(D, a, 'loss', TOTAL)[1][-1]) for a in ('cws_wrote', 'em')}
    say('D5', all(v[0] < 0.05 and abs(v[1] - start) <= 0.05 for v in d5.values()), f'start {f(start)}; ' + '; '.join(f'{a}: level 4 {f(v[0])}, loss {f(v[1])}' for a, v in d5.items()))


def run_B():
    _, B = load('B_mix'); end = lambda arm, key, fr: curves(B, arm, key, TOTAL, sel=lambda r: r['f'] == fr)[1][:, -1]
    for tag, arm, fr, need in (('B1', 'ws', 0.5, 0.75), ('B2', 'em', 0.0, 0.5)):
        ok = (np.abs(end(arm, strength(2), fr) - 0.61) <= 0.05) & (np.abs(end(arm, strength(3), fr) - 0.24) <= 0.05)
        say(tag, ok.mean() >= need, f'{arm}: rules within 0.05 of the stall in {ok.mean():.0%} of seeds (medians {f(np.median(end(arm, strength(2), fr)))}, {f(np.median(end(arm, strength(3), fr)))}); loss {f(np.median(end(arm, "loss", fr)))}')
    allr = (end('cws', strength(2), 0.5) > 0.85) & (end('cws', strength(3), 0.5) > 0.85) & (((3 * end('cws', 'valid1', 0.5) - 1) / 2) / 0.925 ** 3 > 0.85); Lh = {fr: np.median(end('cws', 'loss', fr)) for fr in (0.125, 0.25, 0.5, 0.75, 0.875)}; Lws = np.median(end('ws', 'loss', 0.5))
    say('B3', allr.mean() >= 0.75 and Lh[0.5] < 0.3 and Lh[0.125] > Lh[0.5] and Lh[0.875] > Lh[0.5] and max(Lh.values()) < Lws, f'cws at f = 1/2: all rules above 0.85 in {allr.mean():.0%}; loss by own share ' + ', '.join(f'{k}: {f(v)}' for k, v in Lh.items()) + f'; ws {f(Lws)}')
    Lsl = np.median(end('cws_sleep', 'loss', 0.5)); say('B4', abs(Lsl - Lh[0.5]) <= 0.05, f'cws_sleep {f(Lsl)} against cws {f(Lh[0.5])}')
    _, B4 = load('B4_mix'); e4 = lambda arm: curves(B4, arm, strength(4))[1][:, -1]
    say('B5', (e4('cws') > 0.5).mean() >= 0.5 and (e4('ws') < 0.05).all(), f"depth 4 from blank: cws level 4 above 0.5 in {(e4('cws') > 0.5).mean():.0%} (median {f(np.median(e4('cws')))}), loss {f(np.median(curves(B4, 'cws', 'loss')[1][:, -1]))}; ws level 4 largest {f(e4('ws').max())}, loss {f(np.median(curves(B4, 'ws', 'loss')[1][:, -1]))}")


def run_T():
    _, T = load('S_arms_trace'); r3 = lambda a: med(T, a, strength(3)); L = lambda a: med(T, a, 'loss')[1]; ag = lambda a: med(T, a, 'agree3')[1]; ref = L('contrast')[-1]
    x, m, _ = r3('contrast_rflat'); say('I1', np.abs(m - m[0]).max() <= 0.05 and med(T, 'contrast_rflat', strength(2))[1][-1] > 0.85 and 0.33 <= L('contrast_rflat')[-1] <= 0.5, f"reader's table erased: level 3 {f(m[0])} to {f(m[-1])} (largest change {f(np.abs(m - m[0]).max())}); level 2 {f(med(T, 'contrast_rflat', strength(2))[1][-1])}; end loss {f(L('contrast_rflat')[-1])}")
    x, m, a = r3('contrast_wflat'); sh = (a[:, -1] > 0.8).mean()
    say('I2', abs(m[0]) < 0.02 and sh >= 0.75 and abs(L('contrast_wflat')[-1] - ref) <= 0.08 and abs(ag('contrast_wflat')[0] - 1 / 9) < 0.01 and abs(ag('contrast_wflat')[-1] - ag('contrast')[-1]) <= 0.05,
        f"writer's table erased: level 3 {f(m[0])} to median {f(m[-1])}, above 0.8 in {sh:.1%} of seeds; end loss median {f(L('contrast_wflat')[-1])} against {f(ref)} (means {f(med(T, 'contrast_wflat', 'loss')[2][:, -1].mean())}, {f(med(T, 'contrast', 'loss')[2][:, -1].mean())}); agree {f(ag('contrast_wflat')[0])} to {f(ag('contrast_wflat')[-1])} against {f(ag('contrast')[-1])}")
    x, m, a = r3('contrast_rperm'); mean = a.mean(0); sh = (a[:, -1] > 0.7).mean()
    say('I3', mean[x < 500_000].min() < 0.15 and sh >= 0.75 and ag('contrast_rperm')[0] < 0.12 and abs(ag('contrast_rperm')[-1] - ag('contrast')[-1]) <= 0.08 and abs(L('contrast_rperm')[-1] - ref) <= 0.15,
        f"reader's states renamed: level 3 mean falls to {f(mean[x < 500_000].min())} at {x[mean.argmin()]:,}, ends above 0.7 in {sh:.1%} (median {f(m[-1])}); agree {f(ag('contrast_rperm')[0])} to {f(ag('contrast_rperm')[-1])}; end loss median {f(L('contrast_rperm')[-1])} against {f(ref)}")


def run_Y():
    """Seventh addition: the reader on weights of its own (cws_sym: the writer's step; cws_hebb: only its Hebb part; cws_symi: independent starts)."""
    _, C = load('S_arms'); _, Y = load('S_arms_sym'); e = lambda rows, arm, key: med(rows, arm, key)[1][-1]; Lc, Lt = e(C, 'cws', 'loss'), e(C, 'teacher', 'loss')
    s = {a: (e(Y, a, 'loss'), e(Y, a, strength(2)), e(Y, a, strength(3)), e(Y, a, 'read3'), med(Y, a, 'loss')[1].min()) for a in ('cws_sym', 'cws_hebb')}
    v = s['cws_sym']; say('Y1', abs(v[0] - Lc) <= 0.03 and v[1] >= 0.89 and v[2] >= 0.93 and v[3] >= 0.35, f"cws_sym late: loss {f(v[0])} against cws {f(Lc)}; rules {f(v[1])}, {f(v[2])}; level-3 reading {f(med(Y, 'cws_sym', 'read3')[1][0])} to {f(v[3])}")
    v = s['cws_hebb']; xh, Lh_, _ = med(Y, 'cws_hebb', 'loss'); say('Y1h', v[0] <= 0.22 and v[1] >= 0.89 and v[2] >= 0.93, f"cws_hebb late: lowest loss {f(v[4])} at {xh[Lh_.argmin()]:,} own samples, end {f(v[0])}; rules {f(v[1])}, {f(v[2])}; level-1 reading {f(med(Y, 'cws_hebb', 'read1')[1][0])} to {f(e(Y, 'cws_hebb', 'read1'))}")
    _, E = load('Searly_arms_E'); _, YE = load('Searly_arms_E_sym'); r3 = med(YE, 'cws_sym', strength(3)); sh = (r3[2][:, -1] > 0.8).mean(); Le = e(YE, 'cws_sym', 'loss')
    say('Y2', sh >= 0.75 and Le <= 0.12, f"cws_sym early: level 3 above 0.8 in {sh:.1%} (median {f(r3[1][-1])}); loss {f(Le)} against cws {f(e(E, 'cws', 'loss'))}; level-3 reading {f(med(YE, 'cws_sym', 'read3')[1][0])} to {f(e(YE, 'cws_sym', 'read3'))}")
    _, D = load('F4_arms'); _, YD = load('F4_arms_sym'); r4 = {a: med(YD, a, strength(4)) for a in ('cws_sym', 'cws_hebb')}; sh = {a: (r4[a][2][:, -1] > 0.5).mean() for a in r4}; Ld = e(YD, 'cws_sym', 'loss')
    say('Y3', sh['cws_sym'] >= 0.75 and Ld <= 0.30, f"cws_sym depth 4: level 4 above 0.5 in {sh['cws_sym']:.1%} (median {f(r4['cws_sym'][1][-1])}, mean {f(r4['cws_sym'][2][:, -1].mean())}); loss {f(Ld)} against cws {f(e(D, 'cws', 'loss'))}; level-4 reading {f(e(YD, 'cws_sym', 'read4'))}")
    say('Y3h', sh['cws_hebb'] >= 0.5, f"cws_hebb depth 4: level 4 above 0.5 in {sh['cws_hebb']:.0%}; lowest loss {f(med(YD, 'cws_hebb', 'loss')[1].min())}, end {f(e(YD, 'cws_hebb', 'loss'))}")
    _, B = load('B_mix'); _, YB = load('B_mix_sym'); end = lambda rows, arm, key, fr: curves(rows, arm, key, TOTAL, sel=lambda r: r['f'] == fr)[1][:, -1]
    allr = lambda arm: (end(YB, arm, strength(1), 0.5) > 0.85) & (end(YB, arm, strength(2), 0.5) > 0.85) & (end(YB, arm, strength(3), 0.5) > 0.85)
    Lh = {fr: np.median(end(YB, 'cws_sym', 'loss', fr)) for fr in (0.125, 0.25, 0.5, 0.75, 0.875)}; Lem, Lws = np.median(end(B, 'em', 'loss', 0.)), np.median(end(B, 'ws', 'loss', 0.5))
    say('Y4', allr('cws_sym').mean() >= 0.75 and Lh[0.5] <= 0.08 and max(Lh.values()) < min(Lem, Lws), f"cws_sym from blank at f = 1/2: all rules above 0.85 in {allr('cws_sym').mean():.1%}; loss by own share " + ', '.join(f'{k}: {f(v)}' for k, v in Lh.items()) + f"; em {f(Lem)}, ws {f(Lws)}; cws at 1/2 {f(np.median(end(B, 'cws', 'loss', 0.5)))}")
    xb = curves(YB, 'cws_hebb', 'loss', TOTAL, sel=lambda r: r['f'] == 0.5)[0]; Lhb = np.median(end(YB, 'cws_hebb', 'loss', 0.5))
    say('Y4h', allr('cws_hebb').mean() >= 0.75 and Lhb <= 0.12, f"cws_hebb from blank: all rules above 0.85 in {allr('cws_hebb').mean():.0%}; loss {f(Lhb)} at {xb[-1]:,} samples (the count at which the first seed was stopped as diverged)")
    Li = np.median(end(YB, 'cws_symi', 'loss', 0.5)); say('Y4i', allr('cws_symi').mean() >= 0.5 and Li > Lh[0.5], f"cws_symi (independent starts): all rules above 0.85 in {allr('cws_symi').mean():.1%}; loss {f(Li)} against cws_sym {f(Lh[0.5])}")
    _, B4 = load('B4_mix'); _, Y4 = load('B4_mix_sym'); e4 = {l: curves(Y4, 'cws_sym', strength(l))[1][:, -1] for l in (2, 3, 4)}; ok = np.all([e4[l] > 0.85 for l in (2, 3, 4)], 0).mean(); L4 = np.median(curves(Y4, 'cws_sym', 'loss')[1][:, -1])
    say('Y5', ok >= 0.75 and L4 <= 0.25, f"cws_sym from blank at depth 4: rules of levels 2 to 4 above 0.85 in {ok:.1%} (medians {', '.join(f(np.median(e4[l])) for l in (2, 3, 4))}); loss {f(L4)} against cws {f(np.median(curves(B4, 'cws', 'loss')[1][:, -1]))}")
    say('kill Y', not (s['cws_sym'][0] > Lt or allr('cws_sym').mean() < 0.5), f"cws_sym late {f(s['cws_sym'][0])} against teacher {f(Lt)}; tree learned from blank in {allr('cws_sym').mean():.1%}")


def run_Z():
    """Eighth addition: the reader on weights of its own, offline (the stored strings of Watching read again)."""
    e = lambda rows, arm, key: med(rows, arm, key)[1][-1]; a = 'cws_sym_replay'
    _, C = load('S_arms'); _, Z = load('S_arms_symr'); x, L, _ = med(Z, a, 'loss'); Lr = med(C, 'cws_replay', 'loss')[1]
    say('Z1', abs(L.min() - Lr.min()) <= 0.03 and L[-1] <= 0.25, f"{a} late: lowest {f(L.min())} at {x[L.argmin()]:,}, end {f(L[-1])} against cws_replay {f(Lr.min())}, {f(Lr[-1])}; rules {f(e(Z, a, strength(2)))}, {f(e(Z, a, strength(3)))}; level-3 reading {f(med(Z, a, 'read3')[1][0])} to {f(e(Z, a, 'read3'))}")
    _, ZE = load('Searly_arms_E_symr'); r3 = med(ZE, a, strength(3)); sh = (r3[2][:, -1] > 0.8).mean(); Le = med(ZE, a, 'loss')[1]
    say('Z2', sh >= 0.75 and Le.min() <= 0.15, f"{a} early: level 3 above 0.8 in {sh:.1%} (median {f(r3[1][-1])}); lowest loss {f(Le.min())}, end {f(Le[-1])}")
    _, ZD = load('F4_arms_symr'); r4 = med(ZD, a, strength(4)); sh = (r4[2][:, -1] > 0.5).mean(); Ld = e(ZD, a, 'loss')
    say('Z3', sh >= 0.75 and Ld <= 0.50, f"{a} depth 4: level 4 above 0.5 in {sh:.1%} (median {f(r4[1][-1])}); loss {f(Ld)}; rules {f(e(ZD, a, strength(2)))}, {f(e(ZD, a, strength(3)))}")


def run_X():
    """Ninth addition: a twin's samples in the second term of the reader on weights of its own (the twin runs cws_sym on its own samples alongside)."""
    _, Y = load('S_arms_sym'); _, X = load('S_arms_symtw'); a = 'cws_sym_ptwin'; x, L, La = med(X, a, 'loss'); _, Lt, _ = med(X, a + '|twin', 'loss'); own = med(Y, 'cws_sym', 'loss')[1][-1]
    say('X1', L.min() >= 0.25 and (La[:, -1] > 1).mean() >= 0.75 and abs(Lt[-1] - own) <= 0.03, f"{a} late: lowest {f(L.min())} at {x[L.argmin()]:,}, {f(L[-1])} at {x[-1]:,} (last count all seeds reached), above 1 nat there in {(La[:, -1] > 1).mean():.0%}; the twin itself is at {f(Lt[-1])} (own arm ends at {f(own)})")
    _, YB = load('B_mix_sym'); _, XB = load('B_mix_symtw'); get = lambda rows, arm: curves(rows, arm, 'loss', TOTAL, sel=lambda r: r['f'] == 0.5); xo, yo = get(YB, 'cws_sym'); xb, yb = get(XB, 'cws_sym_twin'); _, yt = get(XB, 'cws_sym_twin|twin'); mo = np.median(yo[:, -1]); Lb = np.median(yb, 0)
    say('X2', Lb.min() < 1.0 and Lb[-1] > 0.13 and (yb[:, -1] > mo).mean() >= 0.75 and abs(np.median(yt[:, -1]) - mo) <= 0.02, f"cws_sym_twin from blank: lowest median loss {f(Lb.min())} at {xb[Lb.argmin()]:,}, {f(Lb[-1])} at {xb[-1]:,} (last count all seeds reached; mean {f(yb[:, -1].mean())}, largest {f(yb[:, -1].max())}); above the own arm's median ({f(mo)}) in {(yb[:, -1] > mo).mean():.0%}; the twin itself at {f(np.median(yt[:, -1]))}")


def run_N():
    """Tenth addition: trees of depth 1 and 2 from a blank start. Does the gain from own samples need depth?"""
    _, N1 = load('B1_mix'); _, N2 = load('B2_mix'); _, B = load('B_mix'); _, B4 = load('B4_mix'); FR = (0.125, 0.25, 0.5, 0.75, 0.875); g = lambda v: f'{float(v):.4f}'
    get = lambda rows, arm, key, fr: curves(rows, arm, key, TOTAL, sel=lambda r: r['f'] == fr); end = lambda rows, arm, key, fr: get(rows, arm, key, fr)[1][:, -1]; M = lambda rows, arm, fr, key='loss': float(np.median(end(rows, arm, key, fr)))
    def first_below(rows, arm, fr, level):
        x, y = get(rows, arm, 'loss', fr); m = np.median(y, 0); return int(x[np.argmax(m < level)]) if (m < level).any() else None
    em1, ws1 = M(N1, 'em', 0.), M(N1, 'ws', 0.5); c1 = {fr: M(N1, 'cws', fr) for fr in FR}; s1 = {fr: M(N1, 'cws_sym', fr) for fr in FR}; start1 = float(np.median(get(N1, 'em', 'loss', 0.)[1][:, 0]))
    say('N1a', max([em1, ws1, *c1.values(), *s1.values()]) < 0.005, f"depth 1, loss at the end: em {g(em1)}, ws {g(ws1)}; cws by own share " + ', '.join(f'{k}: {g(v)}' for k, v in c1.items()) + '; cws_sym ' + ', '.join(f'{k}: {g(v)}' for k, v in s1.items()) + f'; first evaluation of em at {f(start1)}')
    say('N1b', min(c1.values()) >= em1 - 0.001, f"depth 1: lowest cws {g(min(c1.values()))} against em {g(em1)}; ratio to em by own share " + ', '.join(f'{k}: {v / em1:.1f}' for k, v in c1.items()) + ' (variance factor 9.1, 5.3, 4, 5.3, 9.1)')
    te, tc = first_below(N1, 'em', 0., 0.06), first_below(N1, 'cws', 0.5, 0.06); tall = {fr: first_below(N1, 'cws', fr, 0.06) for fr in FR}
    say('N1c', te is not None and tc is not None and 1 / 1.6 <= tc / te <= 1.6, f"depth 1: median loss first below 0.06 nats at {te:,} samples for em and {tc:,} for cws at f = 1/2 (ratio {tc / te:.2f}); cws by own share " + ', '.join(f'{k}: {v:,}' for k, v in tall.items()) + f"; ws {first_below(N1, 'ws', 0.5, 0.06):,}")
    say('N1d', max(abs(s1[fr] - c1[fr]) for fr in FR) <= 0.002, f"depth 1: largest difference between cws_sym and cws at the end {g(max(abs(s1[fr] - c1[fr]) for fr in FR))}")
    em2, ws2 = M(N2, 'em', 0.), M(N2, 'ws', 0.5); r_em, r_ws = M(N2, 'em', 0., strength(2)), M(N2, 'ws', 0.5, strength(2)); c2 = {fr: M(N2, 'cws', fr) for fr in FR}; s2 = {fr: M(N2, 'cws_sym', fr) for fr in FR}
    say('N2a', all(0.55 <= r <= 0.68 for r in (r_em, r_ws)) and all(0.05 <= v <= 0.12 for v in (em2, ws2)), f"depth 2, teacher strings only: level-2 rule at {f(r_em)} (em), {f(r_ws)} (ws), law 0.615; loss {g(em2)} (em), {g(ws2)} (ws), estimate 0.08")
    sh = {a: int((end(N2, a, strength(2), 0.5) > 0.85).sum()) for a in ('cws', 'cws_sym')}; n = len(end(N2, 'cws', 'loss', 0.5))
    say('N2b', min(sh.values()) >= 14 and max(c2[0.5], s2[0.5]) < 0.03, f"depth 2 at f = 1/2: level 2 above 0.85 in {sh['cws']} (cws) and {sh['cws_sym']} (cws_sym) of {n} seeds (medians {f(M(N2, 'cws', 0.5, strength(2)))}, {f(M(N2, 'cws_sym', 0.5, strength(2)))}); loss {g(c2[0.5])}, {g(s2[0.5])}")
    say('N2c', max(c2.values()) < em2, f"depth 2, cws by own share: " + ', '.join(f'{k}: {g(v)}' for k, v in c2.items()) + f"; cws_sym " + ', '.join(f'{k}: {g(v)}' for k, v in s2.items()) + f"; em {g(em2)}")
    gain = [em1 - c1[0.5], em2 - c2[0.5], M(B, 'em', 0.) - M(B, 'cws', 0.5), float(np.median(curves(B4, 'ws', 'loss')[1][:, -1]) - np.median(curves(B4, 'cws', 'loss')[1][:, -1]))]
    say('N2d', abs(gain[0]) <= 0.001 < gain[1] < 0.2 < gain[2] < gain[3], 'gain of half own samples over teacher strings only at the end, depth 1 to 4: ' + ', '.join(g(v) for v in gain) + ' nats (depth 4 against ws)')
    say('kill N', not (min(c1.values()) < em1 - 0.005 or (tc is not None and te is not None and tc < te / 2)), f"depth 1: lowest cws {g(min(c1.values()))} against em {g(em1)}; cws at f = 1/2 below 0.06 nats at {tc:,} against {te:,}")


if __name__ == '__main__':
    L, Lall = run_C(); run_L(Lall); run_E(); run_D(); run_B(); run_T(); run_Y(); run_Z(); run_X(); run_N()
    json.dump(OUT, open(RES / 'verdicts.json', 'w'), indent=1); print(RES / 'verdicts.json'); print('failed:', [o['tag'] for o in OUT if not o['held']])
