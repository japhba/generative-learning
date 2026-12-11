"""Post-hoc diagnosis of the failed arm cws_hebb (not a registered run): seed 0 of the late checkpoint.
Logs, per level, the use of every state on teacher strings and on own samples and the drift of the reader's rows relative to the writer's.
variant 'hebb': dU = lr (J_pos - J_neg); 'hebbc': the same with its row sum removed (dU = lr (dJ - (m_pos - m_neg) / S))."""
import sys, pickle, json, numpy as np
import readback_contrast as R
J, K = R.J, R.K
variant, steps = sys.argv[1], int(sys.argv[2])
with open('/ceph/scratch/jbauer/judged_wake_sleep/ckpt_S_s0.pkl', 'rb') as f: ck = pickle.load(f)
L = ck['L']; w = L.w; rng = np.random.default_rng([0, 999]); B, lr, eps = 512, 3., 0.1
kt, xt = w.sample(np.random.default_rng(10 ** 6), 16384); U0 = [u.copy() for u in L.U]; V0 = [v.copy() for v in L.V]
for step in range(1, steps + 1):
    xo = L.write(rng, B)[1]; pos = R.read_stats(L, w.sample(rng, B)[1], rng); neg = R.read_stats(L, xo, rng); G = L.tables()
    for l in range(L.D):
        dJ = pos[l][0] - neg[l][0]; dm = (pos[l][1] - neg[l][1])[:, :, None, None]
        L.V[l] += lr * (dJ - dm * G[l]); L.balance(l)
        L.U[l] += lr * (dJ if variant == 'hebb' else dJ - dm / L.S[l] if variant == 'hebbc' else dJ - dm * G[l]); L.bU[l] -= eps * np.log(K * neg[l][1])
    if step % 200 == 0 or step == steps:
        big = [R.read_stats(L, w.sample(rng, 8192)[1], rng), R.read_stats(L, L.write(rng, 8192)[1], rng)]; s = R.score(L, xt, kt, rng)
        out = dict(step=step, O=step * B, loss=round(s['loss'], 3), read=[round(s[f'read{l + 1}'], 3) for l in range(L.D)])
        for l in range(L.D):
            mT, mO = big[0][l][1], big[1][l][1]; rowsum = ((L.U[l] - U0[l]) - (L.V[l] - V0[l])).mean(-1)            # drift of the reader's rows relative to the writer's, per (g, k, c)
            out[f'l{l + 1}'] = dict(mT_sd=round(float(mT.std() * K), 3), mO_sd=round(float(mO.std() * K), 3), mT_minus_mO_sd=round(float((mT - mO).std() * K), 3), rowdrift_sd_over_k=round(float(rowsum.sum(-1).std(-1).mean()), 3), bU_sd=round(float(L.bU[l].std(-1).mean()), 3))
        print(json.dumps(out), flush=True)
