"""Are a twin's samples harder for the learner to read than its own? Late checkpoint (depth 3), learner = seed s, twin = seed s + 1
(another start after the same Watching). Per level: the fidelity with which the class the learner's reader reads equals the class that
wrote the string, for own samples, a twin's samples and teacher strings; the entropy of the reader's choice of a state (how sure it is);
how probable the strings are under the learner's own writer (nats per string, exact by the upward pass); and the strength of the rules
of levels 2 and 3 among the classes read (what the second term of the read-back contrast measures).
The states that wrote are used here only to score the reader; no learner sees them.

    python readback_contrast_twin_reading.py           # writes twin_reading.json next to the run data
"""
import json
import pickle
import numpy as np
from tqdm.auto import tqdm
import judged_wake_sleep as J
import readback_contrast as R
from readback_contrast_figure import RES

load = lambda s: pickle.load(open(f'/ceph/scratch/jbauer/judged_wake_sleep/ckpt_S_s{s}.pkl', 'rb'))['L']; n = 16; rows = []
for s in tqdm(range(n), desc='seeds'):
    L, T = load(s), load((s + 1) % n); rng = np.random.default_rng(100 + s); B = 32768
    fid = lambda cl, k, kh, M: [float((3 * (cl[l][M.gi[l][None], k[l]] == L.classes()[l][L.gi[l][None], kh[l]]).mean() - 1) / 2) for l in range(L.D)]
    ent = lambda q: [float(-(p * np.log(np.maximum(p, 1e-300))).sum(-1).mean()) for p in q]; ll = lambda x: float(J.loglik(x, L.tables(), np.full(J.K, 1 / J.K), L.w.n).mean())
    ko, xo = L.write(rng, B); kw, xw = T.write(rng, B); kt, xt = L.w.sample(rng, B); out = dict(seed=s)
    for name, k, x, cl, M in (('own', ko, xo, L.classes(), L), ('twin', kw, xw, T.classes(), T), ('teacher', kt, xt, None, None)):
        kh, q = L.read(x, rng)[:2]
        out[name] = dict(fidelity=fid(cl, k, kh, M) if cl is not None else [float((3 * (J.S_OF[k[l]] == L.classes()[l][L.gi[l][None], kh[l]]).mean() - 1) / 2) for l in range(L.D)], entropy=ent(q), loglik=ll(x), rule_read=R.as_read(L, x, rng, L.classes()))
    out['twin_under_twin'] = float(J.loglik(xw, T.tables(), np.full(J.K, 1 / J.K), T.w.n).mean()); rows.append(out)
mean = lambda name, key: np.mean([r[name][key] for r in rows], 0).round(4).tolist()
res = dict(rows=rows, **{f'{name}_{key}': mean(name, key) for name in ('own', 'twin', 'teacher') for key in ('fidelity', 'entropy', 'loglik', 'rule_read')})
res['kl_twin_to_learner'] = round(float(np.mean([r['twin_under_twin'] - r['twin']['loglik'] for r in rows])), 4)       # KL(p_twin || p_learner): how foreign a twin's law is, in nats per string
json.dump(res, open(RES / 'twin_reading.json', 'w'), indent=1); print({k: v for k, v in res.items() if k != 'rows'}); print(RES / 'twin_reading.json')
