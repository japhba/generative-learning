"""Sampled-string check of order3_uncertain_codes.py (binary world, one token per bit): every counter and reader is estimated from strings.

Learner: four states k with prior softmax(rho); p(h_i | k) = exp(V_ki h_i) / 2 cosh V_ki; a token x_i copies h_i with probability (1 + phi) / 2.
Code of a string: h_hat_i sampled from the one-pass posterior of h_i given x_i. A batch is half teacher strings, half own (or a twin's) strings.
Arms:
  wake      classic wake-sleep through the string: teacher strings are read by the reader table (code pattern -> state), the writer moves to the
            read code; own strings read back train the reader table at the state that wrote them
  sampled   the same, with the reader table trained on the written code (the writing state of both levels)
  pracR     teacher strings only fill the judge's counter of code patterns; own strings are read back, get the verdict
            r - 1 = (teacher frequency / own frequency of the pattern) - 1, and the writer is credited at the state that wrote them
  twinread  the same verdict rule on the strings of a twin (a pracR learner with another start): no writing state, so credit at the state the reader table reads
  exact     teacher strings credited by the writer's exact posterior
  means     Watching with the mean code m = phi x and the best reader of the bound (it shares the writer's weights)
  pracN     the same on teacher strings, minus the same on own strings read back (no writing state, no verdict)
Run: python order3_uncertain_codes_sampled.py"""
import json, numpy as np
from pathlib import Path
from tqdm.auto import tqdm

OUT = Path('/nfs/gatsbystor/jbauer/generative-learning/results/order3_uncertain_codes')
P = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]); H = np.array([[1 if (n >> (2 - i)) & 1 else -1 for i in range(3)] for n in range(8)]); K = 4
def soft(r): e = np.exp(r - r.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)
def flip(rng, shape, p): return np.where(rng.random(shape) < p, 1, -1)
def pat(h): return (h > 0) @ np.array([4, 2, 1])
def draw(rng, probs): return np.minimum((rng.random(probs.shape[:-1] + (1,)) > probs.cumsum(-1)).sum(-1), probs.shape[-1] - 1)
def onehot(i, n): return np.eye(n)[i]

class Learners:
    def __init__(s, rng, S): s.rho, s.V, s.N, s.cW = np.zeros((S, K)), 0.1 * rng.normal(size=(S, K, 3)), np.ones((S, 8, K)), np.ones((S, 8)); s.S = S
    def write(s, rng, B, phi):
        k = draw(rng, np.broadcast_to(soft(s.rho)[:, None, :], (s.S, B, K))); v = np.take_along_axis(np.tanh(s.V), k[:, :, None], 1); h = flip(rng, v.shape, (1 + v) / 2); return k, h, h * flip(rng, h.shape, (1 + phi) / 2)
    def credit(s, k, target, w, lr):                                                                            # mean over the batch of w (target - v) at state k
        o = onehot(k, K) * w[:, :, None]; n = o.mean(1); s.V += lr * (np.einsum('sbk,sbi->ski', o, target) / k.shape[1] - n[:, :, None] * np.tanh(s.V)); s.rho += lr * (n - w.mean(1)[:, None] * soft(s.rho))
    def laws(s): v = np.tanh(s.V); return np.einsum('sk,skn->sn', soft(s.rho), np.prod((1 + v[:, :, None, :] * H[None, None]) / 2, -1))
def count(idx, n): S = idx.shape[0]; out = np.zeros((S, n)); np.add.at(out, (np.arange(S)[:, None], idx), 1); return out

def run(arm, kappa, a, S=64, B=256, strings=2**23, lr=0.25, decay=0.98, seed=0):
    rng = np.random.default_rng(seed); phi = np.sqrt(1 - kappa); A = Learners(rng, S); T = Learners(rng, S) if arm == 'twinread' else None; cT, cF = np.ones((S, 8)), np.ones((S, 8)); half = B // 2
    Ch = np.prod((1 + phi * H[:, None, :] * H[None, :, :]) / 2, -1); pstar = np.prod((1 + a * P[:, None, :] * H[None]) / 2, -1).mean(0); pT = pstar @ Ch; ref = float((pT * np.log(pT * 8)).sum())
    steps = strings // B; rec = set(np.unique(np.round(np.geomspace(1, steps, 60)).astype(int)).tolist()); curve = []
    for t in tqdm(range(1, steps + 1), desc=f'{arm} kappa {kappa} a {a}', leave=False):
        kT = rng.integers(K, size=(S, half)); x = P[kT] * flip(rng, (S, half, 3), (1 + a) / 2) * flip(rng, (S, half, 3), (1 + phi) / 2); hh = x * flip(rng, x.shape, (1 + phi) / 2); cT += count(pat(hh), 8)
        k, h, xo = A.write(rng, half, phi); ho = xo * flip(rng, xo.shape, (1 + phi) / 2); po = pat(ho)
        if arm in ('wake', 'sampled'): A.credit(draw(rng, np.take_along_axis(A.N / A.N.sum(-1, keepdims=True), pat(hh)[:, :, None].repeat(K, 2), 1)), hh, np.ones((S, half)), lr)
        if arm == 'exact':
            v = np.tanh(A.V); m = phi * x; post = soft(A.rho)[:, None, :] * np.prod(1 + v[:, None] * m[:, :, None, :], -1); post /= post.sum(-1, keepdims=True); tgt = (m[:, :, None, :] + v[:, None]) / (1 + m[:, :, None, :] * v[:, None])
            A.V += lr * np.einsum('sbk,sbki->ski', post, tgt - v[:, None]) / half; A.rho += lr * (post.mean(1) - soft(A.rho))
        if arm in ('means', 'pracN'):
            for sign, xs in [(1, x)] + ([(-1, xo)] if arm == 'pracN' else []):
                v = np.tanh(A.V); m = phi * xs; lq = np.log(soft(A.rho))[:, None, :] + np.einsum('ski,sbi->sbk', A.V, m) - np.log(2 * np.cosh(A.V)).sum(-1)[:, None, :]; qk = soft(lq)
                A.V += sign * lr * (np.einsum('sbk,sbi->ski', qk, m) / half - qk.mean(1)[:, :, None] * v); A.rho += sign * lr * (qk.mean(1) - soft(A.rho))
        if arm == 'pracR': r = np.take_along_axis(cT / cT.sum(1, keepdims=True) / (A.cW / A.cW.sum(1, keepdims=True)), po, 1); A.credit(k, h, r - 1, lr)
        if arm == 'twinread':
            kt, ht, xt = T.write(rng, half, phi); hr = xt * flip(rng, xt.shape, (1 + phi) / 2); pt = pat(hr); rt = np.take_along_axis(cT / cT.sum(1, keepdims=True) / (T.cW / T.cW.sum(1, keepdims=True)), pt, 1)
            xf, pf = np.roll(hr, 1, 0), np.roll(pt, 1, 0); rf = np.take_along_axis(cT / cT.sum(1, keepdims=True) / (cF / cF.sum(1, keepdims=True)), pf, 1)       # learner s reads the strings of twin s - 1
            A.credit(draw(rng, np.take_along_axis(A.N / A.N.sum(-1, keepdims=True), pf[:, :, None].repeat(K, 2), 1)), xf, rf - 1, lr); cF = decay * cF + count(pf, 8)
            T.credit(kt, ht, rt - 1, lr); T.cW = decay * T.cW + count(pt, 8)
        A.cW = decay * A.cW + count(po, 8); idx = (pat(h) if arm == 'sampled' else po) * K + k; A.N = decay * A.N + count(idx, 8 * K).reshape(S, 8, K)   # Sleep: reader table at the writing state
        if t in rec:
            pW = A.laws(); pWx = pW @ Ch; curve.append(dict(strings=t * B, kl=((pT * np.log(pT / pWx)).sum(1) / ref).tolist(), amp=(pW @ H.prod(1) / a**3).tolist()))
    return dict(arm=arm, kappa=kappa, a=a, S=S, B=B, lr=lr, ref=ref, curve=curve)

if __name__ == '__main__':
    from multiprocessing import Pool
    jobs = [(arm, kappa, a) for kappa, a in [(0.1, 1.0), (0.3, 1.0), (0.3, 0.8)] for arm in ['wake', 'sampled', 'pracR', 'twinread', 'exact', 'means', 'pracN']]
    with Pool(len(jobs)) as pool: res = pool.starmap(run, jobs)
    json.dump(res, open(OUT / 'sampled.json', 'w'))
