"""Price of depth, for tex/readback_contrast.tex: the time from the rule of a level showing in teacher strings (as the reader reads them) to the written rule,
times the strength with which it shows; per seed, medians and quartiles. Tree learner at four and three levels (Practice and classic wake-sleep), and for the
network at three levels the ratio of the times between consecutive rules. Half times as in readback_lead_figure.py.

    python readback_depth_cost.py
"""
import numpy as np
import readback_lead_figure as F
from readback_contrast_figure import load, curves
from readback_net_figure import netload
sel = lambda r: r['f'] == 0.5; q = lambda v: f'{np.median(v):.3g} [{np.quantile(v, 0.25):.3g}, {np.quantile(v, 0.75):.3g}]'
for tag, arm, D in (('B4_mix_sym', 'cws_sym', 4), ('B4_mix', 'ws', 3), ('B_mix_sym', 'cws_sym', 3), ('B_mix', 'ws', 3)):
    rows = load(tag)[1]; print(tag, arm); prev = None
    for l in range(1, D + 1):
        x, yr = curves(rows, arm, F.key('rule', l), sel=sel); tr = F.t_half(x, yr)
        if l > 1:
            _, yt = curves(rows, arm, f'tread{l}', sel=sel); tt = F.t_half(x, yt); s = F.ends(yt)
            print(f'  level {l}: strength in teacher strings as read {q(s)}; from there to the written rule {q((tr - tt) / 1e6)} M, times the strength {q((tr - tt) * s / 1e6)} M; from the rule below {q((tr - prev) / 1e6)} M, times the strength {q((tr - prev) * s / 1e6)} M')
        prev = tr
for tag, arm in (('P3l', 'cws_sym'), ('P3l', 'ws'), ('P3l', 'wake')):
    rows = netload(tag); T = [F.t_half(*curves(rows, arm, f'rule{l}')) for l in (1, 2, 3)]; I = [F.t_half(*curves(rows, arm, f'info{l}')) for l in (1, 2, 3)]
    print(tag, arm, '| rule half times (M):', [q(t / 1e6) for t in T], '| (t3 - t2) / (t2 - t1):', q((T[2] - T[1]) / (T[1] - T[0])), '| from the reading below: level 2', q((T[1] - I[0]) / 1e6), 'level 3', q((T[2] - I[1]) / 1e6), 'ratio', q((T[2] - I[1]) / (T[1] - I[0])))
print('strength ratio level 2 / level 3 in the tree:', 0.5253 / 0.2344, '; fifth level:', (0.95 * 0.1299) ** 3, 0.5 / (0.95 * 0.1299) ** 3)
