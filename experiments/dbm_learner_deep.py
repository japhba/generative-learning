"""Three-level exploration for the DBM learner (outside the protocol of dbm_learner.py): directed writer with D hidden layers, deterministic one-pass reader, exact laws by enumeration, exact expected updates on the CPU.
Which levels does Watching reach, and what do own strings add? Usage: python experiments/dbm_learner_deep.py <b1> <s2> <s3> <worlds> <T1> <T2>, e.g. 1.5 4 4 8 6000 8000. Sizes: 3 tokens per group, layers of 4, 3, 2 units."""
import numpy as np, torch
torch.set_default_dtype(torch.float64)
lc = lambda u: torch.logaddexp(u, -u); E = torch.einsum
det = lambda d: {k: ([None if x is None else x.detach() for x in v] if isinstance(v, list) else v.detach()) for k, v in d.items()}
clone = lambda P: {k: v.detach().clone().requires_grad_() for k, v in P.items()}

class Deep:
    """sizes = (tokens per group T, n1, n2, ..., nD). Level-1 units own T tokens each in the world; the learner's first layer is free. Parameters: t (top table), V1..VD (writer), R1..RD (reader); V_l, R_l have shape [L, n_{l-1}, n_l] for l >= 2 and [L, n1, N] for l = 1."""
    def __init__(s, T, ns, dev):
        st = lambda n: torch.tensor(((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2 - 1, dtype=torch.float64, device=dev)
        s.T, s.ns, s.D, s.N, s.dev = T, tuple(ns), len(ns), ns[0] * T, dev; s.X = st(s.N); s.H = [None] + [st(n) for n in ns]; s.TREE = torch.kron(torch.eye(ns[0], device=dev), torch.ones(1, T, device=dev))
    def writer(s, P):
        lp = [None] * (s.D + 1); cond = [None] * (s.D + 1); A = [None] * (s.D + 1); lp[s.D] = torch.log_softmax(P["t"], -1)
        for l in range(s.D, 1, -1):
            A[l] = E("km,lgm->lkg", s.H[l], P[f"V{l}"]); cond[l] = E("hg,lkg->lhk", s.H[l - 1], A[l]) - lc(A[l]).sum(-1)[:, None]; lp[l - 1] = torch.logsumexp(cond[l] + lp[l][:, None], -1)
        u = E("hg,lgn->lhn", s.H[1], P["V1"]); lpx_h1 = E("xn,lhn->lxh", s.X, u) - lc(u).sum(-1)[:, None]; return dict(lp=lp, cond=cond, A=A, lpx_h1=lpx_h1, lpx=torch.logsumexp(lpx_h1 + lp[1][:, None], -1))
    def reader(s, P):
        pre = E("xn,lgn->lxg", s.X, P["R1"]); m, lQ, ent, lQs = [None], [None], [None], [None, None]
        for l in range(1, s.D + 1):
            if l > 1: pre = E("lxg,lgm->lxm", m[l - 1], P[f"R{l}"]); ps = E("hg,lgm->lhm", s.H[l - 1], P[f"R{l}"]); lQs.append(ps @ s.H[l].T - lc(ps).sum(-1, keepdim=True))
            m.append(torch.tanh(pre)); lQ.append(pre @ s.H[l].T - lc(pre).sum(-1, keepdim=True)); ent.append((lc(pre) - pre * m[l]).sum(-1))
        return dict(m=m, lQ=lQ, ent=ent, lQs=lQs)
    def bound(s, w, r, P, kind):
        Q1 = r["lQ"][1].exp()
        if kind == "means":
            B = (Q1 * w["lpx_h1"]).sum(-1) + sum(r["ent"][1:])
            for l in range(2, s.D + 1): B = B + (E("lxg,lgm->lxm", r["m"][l - 1], P[f"V{l}"]) * r["m"][l]).sum(-1) - E("lxk,lk->lx", r["lQ"][l].exp(), lc(w["A"][l]).sum(-1))
            return B + E("lxk,lk->lx", r["lQ"][s.D].exp(), w["lp"][s.D])
        F = w["lp"][s.D]                                                                             # F_l(h_l): bound on log p(h_l) with the sampled chain above it
        for l in range(s.D, 1, -1): F = (r["lQs"][l].exp() * (w["cond"][l] - r["lQs"][l] + F[:, None])).sum(-1)
        return (Q1 * (w["lpx_h1"] + F[:, None])).sum(-1) + r["ent"][1]
    def worlds(s, b1, sq, seeds, dbm_top=False):
        """Directed worlds: tree first layer of weight b1, Gaussian directions with squared norm sq[l-2] per unit of level l, uniform top (or the top law of the two-layer Boltzmann machine)."""
        L = len(seeds); P = dict(V1=(b1 * s.TREE)[None].repeat(L, 1, 1))
        for l in range(2, s.D + 1):
            W = np.stack([np.random.default_rng(1000 * l + seed if l > 2 else seed).normal(size=(s.ns[l - 2], s.ns[l - 1])) for seed in seeds]); P[f"V{l}"] = torch.tensor(W * np.sqrt(sq[l - 2]) / np.linalg.norm(W, axis=1, keepdims=True), device=s.dev)
        P["t"] = lc(E("km,lgm->lkg", s.H[2], P["V2"])).sum(-1) if dbm_top else torch.zeros(L, 2 ** s.ns[-1], device=s.dev); w = s.writer(P); wd = dict(p=w["lpx"].exp(), lp=w["lpx"], L=L, P=P, cut={})
        for l in range(2, s.D + 1):                                                                 # the world with levels l and above removed
            Q = {k: v.clone() for k, v in P.items()}
            for j in range(l, s.D + 1): Q[f"V{j}"].zero_()
            Q["t"].zero_(); wd["cut"][l] = (wd["p"] * (wd["lp"] - s.writer(Q)["lpx"])).sum(1)
        return wd
    def init(s, seeds, scale=0.1):
        shapes = dict(V1=(s.ns[0], s.N), R1=(s.ns[0], s.N)) | {f"{c}{l}": (s.ns[l - 2], s.ns[l - 1]) for c in "VR" for l in range(2, s.D + 1)}; P = {}
        gens = [torch.Generator().manual_seed(seed) for seed in seeds]
        for k in sorted(shapes): P[k] = torch.stack([scale * torch.randn(*shapes[k], generator=g) for g in gens]).to(s.dev).requires_grad_()
        P["t"] = torch.zeros(len(seeds), 2 ** s.ns[-1], device=s.dev, requires_grad=True); return P
    def law(s, P): return s.writer(P)["lpx"].exp().detach()
    def step(s, P, p, kind, lr, own=False, neg=None, freeze=(), alive=None):
        w = s.writer(P)
        if kind == "exact": loss = -(p * w["lpx"]).sum()
        else:
            r = s.reader(P); loss = -(p * s.bound(w, r, P, kind)).sum()
            if own: loss = loss + ((w["lpx"].exp().detach() if neg is None else neg) * s.bound(w, det(r), P, kind)).sum()
        for (k, v), g in zip(P.items(), torch.autograd.grad(loss, list(P.values()), allow_unused=True)):
            if g is not None and k not in freeze: v.data -= lr * (g if alive is None else g * alive.view(-1, *[1] * (g.dim() - 1))).nan_to_num(0.0, 0.0, 0.0)
    def stats(s, P, wd):
        with torch.no_grad(): return dict(kl=(wd["p"] * (wd["lp"] - s.writer(P)["lpx"])).sum(1), **{f"V{l}": P[f"V{l}"].flatten(1).norm(dim=1) for l in range(2, s.D + 1)})

if __name__ == "__main__":
    import sys, json, pathlib
    OUT = pathlib.Path("/nfs/gatsbystor/jbauer/generative-learning/results/dbm_learner")
    torch.set_num_threads(8)
    b1, s2, s3, nw, T1, T2, lr = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), 0.2
    S = Deep(3, (4, 3, 2), "cpu"); seeds = list(range(100, 100 + nw)); wd = S.worlds(b1, (s2, s3), seeds); res = dict(b1=b1, s2=s2, s3=s3, cut3=wd["cut"][3].tolist(), cut2=wd["cut"][2].tolist(), arms={})
    marks = lambda n: sorted({0, n} | {int(round(x)) for x in np.geomspace(1, n, 30)})
    def trace(P, kind, steps, **kw):
        ms, out = set(marks(steps)), []
        for it in range(steps + 1):
            if it in ms: out.append(dict(step=it, **{k: v.tolist() for k, v in S.stats(P, wd).items()}))
            S.step(P, wd["p"], kind, lr, **kw)
        return out
    ref = {}
    for name, fr in (("no level 3", ("V3", "t")), ("one layer", ("V2", "V3", "t"))):
        P = S.init(seeds)
        for k in fr:
            if k != "t": P[k].data.zero_()
        ref[name] = trace(P, "exact", T1, freeze=fr)[-1]["kl"]
    res["ref"] = ref; C = S.init(seeds); res["arms"]["watching"] = trace(C, "means", T1); g = torch.Generator().manual_seed(7)
    for l in (2, 3):                                                                                     # a layer that Watching left at zero restarts from noise of size 1e-3
        dead = (C[f"V{l}"].flatten(1).norm(dim=1) < 1e-3).view(-1, 1, 1)
        for c in "VR": C[f"{c}{l}"].data.copy_(torch.where(dead, 1e-3 * torch.randn(C[f"{c}{l}"].shape, generator=g), C[f"{c}{l}"].data))
    for name, kw in dict(watch=dict(kind="means"), own=dict(kind="means", own=True), sampled=dict(kind="sampled"), sampled_own=dict(kind="sampled", own=True), exact=dict(kind="exact")).items(): res["arms"][name] = trace(clone(C), steps=T2, **kw)
    json.dump(res, open(OUT / f"deep_flow_{b1}_{s2}_{s3}.json", "w"))
    f = lambda v: "[" + " ".join(f"{x:.4f}" for x in v) + "]"
    print(f"b1 {b1} s2 {s2} s3 {s3}\n  worth of level 3 (tree world): {f(res['cut3'])}\n  best writer without level 3:  {f(ref['no level 3'])}\n  best one-layer writer:        {f(ref['one layer'])}")
    for name, tr in res["arms"].items(): e = tr[-1]; print(f"  {name:12s} KL {f(e['kl'])}\n               |V2| {f(e['V2'])}  |V3| {f(e['V3'])}")
