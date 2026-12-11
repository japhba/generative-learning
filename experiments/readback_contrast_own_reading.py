"""How reliably the reader reads an own sample against a teacher string, per level, at the late checkpoint (depth 3).
Own sample: fidelity with which the class read equals the class that wrote. Teacher string: the same for the class behind the string.
The states that wrote are used here only to score the reader; no learner sees them.

    python readback_contrast_own_reading.py            # writes own_reading.json next to the run data
"""
import json
import pickle
import numpy as np
from tqdm.auto import tqdm
import readback_contrast as R
from readback_contrast_figure import RES

rows = []
for s in tqdm(range(8), desc='seeds'):
    with open(f'/ceph/scratch/jbauer/judged_wake_sleep/ckpt_S_s{s}.pkl', 'rb') as f: L = pickle.load(f)['L']
    rng = np.random.default_rng(s); cls = L.classes(); k, x = L.write(rng, 32768); kh = L.read(x, rng)[0]
    own = [float((3 * (cls[l][L.gi[l][None], k[l]] == cls[l][L.gi[l][None], kh[l]]).mean() - 1) / 2) for l in range(L.D)]
    kt, xt = L.w.sample(rng, 32768); sc = L.score(xt, kt, rng); rows.append(dict(seed=s, own=own, teacher=[sc[f'read{l + 1}'] for l in range(L.D)]))
out = dict(rows=rows, own_mean=np.mean([r['own'] for r in rows], 0).round(4).tolist(), teacher_mean=np.mean([r['teacher'] for r in rows], 0).round(4).tolist())
out['level1_ratio_cubed'] = round(float(np.mean([(r['teacher'][0] / r['own'][0]) ** 3 for r in rows])), 4)
json.dump(out, open(RES / 'own_reading.json', 'w'), indent=1); print({k: v for k, v in out.items() if k != 'rows'}); print(RES / 'own_reading.json')
