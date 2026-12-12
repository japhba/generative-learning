"""Stored teacher sets (twelfth addition of READBACK_CONTRAST_PROTOCOL.md): how far the writers at the end of the runs are from each other
and from the world, as laws over strings. KL(A || B) by sampling 100,000 strings from A (exact likelihoods of both by sum-product).

    python readback_contrast_stored_laws.py [folder with final_S<N>_<arm>_<share>_s<seed>.npz] [output json]
"""
import json, sys
import numpy as np
from tqdm.auto import tqdm
import judged_wake_sleep as J

D = sys.argv[1] if len(sys.argv) > 1 else '/ceph/scratch/jbauer/readback_contrast'; OUT = sys.argv[2] if len(sys.argv) > 2 else f'{D}/stored_laws.json'
w = J.World(3, (0.925, 0.95, 0.95)); rng = np.random.default_rng(0); W = (w.G, np.full(J.K, 1 / J.K))


def law(N, arm, f, s): z = np.load(f'{D}/final_S{N}_{arm}_{f}_s{s}.npz'); return [J.softmax(z[f'V{l}']) for l in range(3)], J.softmax(z['rho'])


def kl(A, B, n=100000): x = w.sample(rng, n, G=A[0], rho=A[1])[1]; return float((J.loglik(x, A[0], A[1], w.n) - J.loglik(x, B[0], B[1], w.n)).mean())


out = []
for N in tqdm((256, 1024, 4096, 16384, 65536), desc='stored set'):
    for s in tqdm(range(16), desc='seed', leave=False):
        ex, cw, em = law(N, 'exact', 0.0, s), law(N, 'cws_sym', 0.5, s), law(N, 'em', 0.0, s)
        out.append(dict(N=N, seed=s, exact_cws=kl(ex, cw), world_cws=kl(W, cw), world_exact=kl(W, ex), exact_em=kl(ex, em), world_em=kl(W, em), cws_exact=kl(cw, ex)))
json.dump(out, open(OUT, 'w'))
for N in (256, 1024, 4096, 16384, 65536):
    r = [o for o in out if o['N'] == N]; m = {k: np.median([o[k] for o in r]) for k in r[0] if k not in ('N', 'seed')}
    print(f'N {N:6d} ' + '  '.join(f'{k} {v:.3f}' for k, v in m.items()) + f"  seeds with KL(exact || cws) < KL(world || cws): {np.mean([o['exact_cws'] < o['world_cws'] for o in r]):.2f}")
print(OUT)
