"""The reader on a frozen writer's samples (nineteenth addition of READBACK_CONTRAST_PROTOCOL.md): marks of V1 to V5, numbers and the figure.

Phase 2 from the stall checkpoint S of the tree learner (depth 3). `cws_sym`: reader and writer take the two-phase step (S_arms_sym);
`cws_sym_wfrozen`: the writer stays as it is at the checkpoint and the reader alone takes the step (S_arms_wfrozen).

    python readback_frozen_writer.py     # tex/figures/readback_frozen_writer.{png,svg}, results/readback_contrast/frozen_writer.json
"""
import json
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from readback_contrast_figure import load, curves, band, checked, RES, MAGENTA, GRAY

ARMS = (('S_arms_sym', 'cws_sym', MAGENTA, '-', 'writer and reader move (half own samples, read back)'), ('S_arms_wfrozen', 'cws_sym_wfrozen', GRAY, '--', 'writer frozen at the checkpoint, the reader alone moves'))
OUT = []


def say(tag, ok, text): OUT.append(dict(tag=tag, held=bool(ok), text=text)); print(f"{tag:4s} {'held  ' if ok else 'FAILED'} {text}")


def main():
    Y = {arm: {k: curves(load(tag)[1], arm, k) for k in ('read2', 'read3', 'll2', 'll3', 'mi2', 'mi3', 'tread2', 'oread2', 'tread3', 'oread3', 'valid2', 'valid3', 'loss')} for tag, arm, *_ in ARMS}
    med = lambda arm, k: np.median(Y[arm][k][1], 0); gap = lambda arm, l: np.median(Y[arm][f'tread{l}'][1] - Y[arm][f'oread{l}'][1], 0); F, M = 'cws_sym_wfrozen', 'cws_sym'; x = Y[F]['read2'][0]
    assert np.array_equal(x, Y[M]['read2'][0]) and Y[F]['read2'][1].shape[0] == Y[M]['read2'][1].shape[0] == 32, (x, Y[M]['read2'][0], Y[F]['read2'][1].shape)
    i15 = int(np.argmin(np.abs(np.log(np.maximum(x, 1) / 0.15e6)))); late = x >= 0.3e6; f3 = lambda v: f'{float(v):.3f}'
    say('V1', med(F, 'read2')[-1] >= 0.639 and med(F, 'read3')[-1] >= 0.37 and med(F, 'read3')[i15] >= 0.33, f"read2, read3 at the end {f3(med(F, 'read2')[-1])}, {f3(med(F, 'read3')[-1])} (moving writer {f3(med(M, 'read2')[-1])}, {f3(med(M, 'read3')[-1])}; checkpoint {f3(med(F, 'read2')[0])}, {f3(med(F, 'read3')[0])}); read3 at {x[i15] / 1e6:.3f}M samples {f3(med(F, 'read3')[i15])} (moving {f3(med(M, 'read3')[i15])})")
    say('V2', gap(F, 2)[-1] >= 0.085 and gap(F, 3)[-1] >= 0.09, f"tread - oread at the end: level 2 {f3(gap(F, 2)[-1])}, level 3 {f3(gap(F, 3)[-1])} (moving writer {f3(gap(M, 2)[-1])}, {f3(gap(M, 3)[-1])}; checkpoint {f3(gap(F, 2)[0])}, {f3(gap(F, 3)[0])})")
    say('V3', med(F, 'll2')[-1] <= -0.60 and med(F, 'll3')[-1] <= -1.40, f"ll2, ll3 at the end {f3(med(F, 'll2')[-1])}, {f3(med(F, 'll3')[-1])} (moving writer {f3(med(M, 'll2')[-1])}, {f3(med(M, 'll3')[-1])}; checkpoint {f3(med(F, 'll2')[0])}, {f3(med(F, 'll3')[0])})")
    say('V4', bool((med(F, 'll3')[late] < med(M, 'll3')[late]).all()), f"ll3 with the frozen writer below ll3 with the moving writer at {int((med(F, 'll3')[late] < med(M, 'll3')[late]).sum())} of {int(late.sum())} evaluations from 0.3M samples on")
    say('V5', all(abs(med(F, k)[-1] - med(F, k)[0]) <= 0.005 for k in ('valid2', 'valid3', 'loss')), 'writer at the end against the first row: ' + ', '.join(f"{k} {f3(med(F, k)[0])} -> {f3(med(F, k)[-1])}" for k in ('valid2', 'valid3', 'loss')))
    num = dict(x=x.tolist(), **{f'{arm}_{k}': med(arm, k).tolist() for arm in (F, M) for k in ('read2', 'read3', 'll2', 'll3', 'mi2', 'mi3', 'tread2', 'oread2', 'tread3', 'oread3')}, peak_read3=float(med(F, 'read3').max()), peak_read3_at=float(x[int(med(F, 'read3').argmax())]))
    json.dump(dict(verdicts=OUT, numbers=num), open(RES / 'frozen_writer.json', 'w'), indent=1); print(RES / 'frozen_writer.json')
    fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.6), constrained_layout=True)
    for tag, arm, c, ls, lab in ARMS:
        for P, y in zip(ax, (Y[arm]['read3'][1], Y[arm]['ll3'][1], Y[arm]['tread3'][1] - Y[arm]['oread3'][1])): band(P, Y[arm]['read3'][0], y, c, lab, ls)
    for P, yl, t in zip(ax, ('fidelity of the class read at level 3', 'log score of the true class at level 3, nats', 'level-3 rule as read, teacher minus own'), ('(a) Reading of teacher strings', "(b) Log score of that reading", '(c) What drives the step')):
        P.set_xscale('log'); P.set_xlabel('samples after the checkpoint (teacher and own)'); P.set_ylabel(yl); P.set_title(t)
    h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc='outside lower center', ncols=2); checked(fig, 'readback_frozen_writer')


if __name__ == '__main__': main()
