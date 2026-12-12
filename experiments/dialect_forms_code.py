"""What practice on own passed samples does to the forms, the choices the verdict does not see (looked at after the twenty-ninth
addition of READBACK_CONTRAST_PROTOCOL.md; nothing was predicted). Per checkpoint of dialect_positives.py, medians over the seeds:

  top_form       largest probability a level-2 row gives to one of the three forms of the class it writes for a child (1/3: flat)
  most_reliable  share of the rows whose most probable form is the one whose tokens are written most reliably (1/3: chance)
  mi_form        own passed samples: information (nats, at most ln 3) of the form of a level-1 state on the level-2 state that wrote it,
                 given the class of the level-1 state; entropy_form: entropy of the form given the class
  read2, read2_redrawn   the reader's sampled reading (as in the credit step) gives the level-2 state that wrote, for passed own strings
                 as written and with the forms redrawn (the three tokens of every level-1 group shifted by a random letter: classes and
                 the verdict are unchanged)

    python dialect_forms_code.py --k_top 3 --cks W M300 P [--ckdir /ceph/scratch/jbauer/dialect_positives_b10]
"""
import argparse
import sys

import numpy as np

import judged_wake_sleep as J
import verified_positives as VP
import dialect_positives as DP

Q, K = J.Q, J.K
sys.modules['__main__'].Small = DP.Small        # the checkpoints were pickled by dialect_positives.py run as a script


def redraw(x, rng):
    t = x.reshape(len(x), -1, 3); return ((t + rng.integers(Q, size=t.shape[:2])[..., None]) % Q).reshape(len(x), -1)


def look(cfg, seed, which, n=120_000):
    L = DP.load(cfg, seed, which); rng = np.random.default_rng([seed, 981]); G0, G1 = J.softmax(L.V[0]), J.softmax(L.V[1]); cls = L.classes(); f = G0.max(-1).prod(-1); top, best = [], []
    for g1 in range(3):
        for c in range(3):
            for k in range(K):
                p = G1[g1, k, c]; g0 = 3 * g1 + c; hs = np.where(cls[0][g0] == np.bincount(cls[0][g0], weights=p, minlength=Q).argmax())[0]
                if len(hs) == 3: q = p[hs] / p[hs].sum(); top.append(q.max()); best.append(q.argmax() == f[g0, hs].argmax())
    k, x = L.write(rng, n); ok = VP.passes(x, L.D); k = [v[ok] for v in k]; x = x[ok]; out = dict(top_form=np.median(top), most_reliable=np.mean(best)); mi, ent = [], []
    for name, xx in (('read2', x), ('read2_redrawn', redraw(x, rng))): out[name] = (L.read(xx, rng)[0][1] == k[1]).mean()
    for g1 in range(3):
        for c in range(3):
            g0 = 3 * g1 + c; h, par = k[0][:, g0], k[1][:, g1]; s = cls[0][g0][h]; m_, e_ = 0., 0.
            for sv in range(Q):
                m = s == sv; joint = np.zeros((K, K)); np.add.at(joint, (par[m], h[m]), 1); joint /= joint.sum(); nz = joint > 0; ph = joint.sum(0); ph = ph[ph > 0]
                m_ += m.mean() * (joint[nz] * np.log(joint[nz] / np.outer(joint.sum(1), joint.sum(0))[nz])).sum(); e_ += m.mean() * -(ph * np.log(ph)).sum()
            mi.append(m_); ent.append(e_)
    return dict(**out, mi_form=np.mean(mi), entropy_form=np.mean(ent))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--k_top', type=int, default=3); ap.add_argument('--labeled', action='store_true'); ap.add_argument('--cks', nargs='+', default=['W', 'M300', 'P'])
    ap.add_argument('--ckdir', default='/ceph/scratch/jbauer/dialect_positives'); ap.add_argument('--seeds', type=int, nargs=2, default=[0, 16]); cfg = vars(ap.parse_args())
    for which in cfg['cks']:
        rows = [look(cfg, s, which) for s in range(*cfg['seeds'])]; print(which, {k: round(float(np.median([r[k] for r in rows])), 4) for k in rows[0]})


if __name__ == '__main__': main()
