"""A reader/writer learner with dynamics in a deep Boltzmann machine world: does the deep layer stall on teacher strings, and do the learner's own strings, read back by the same reader, release it?

World (as in dbm_factorized_reader.py): x - h1 - h2, +-1 units, no biases. First layer a tree: G groups of T tokens, one h1 unit per group, weight b1 (sets how sharply a string fixes its level-1 code).
Deep weights W2_star: Gaussian directions, squared norm s per deep unit.
Learner, nothing given but the layer sizes (with --local also which tokens each level-1 unit sees and writes: local receptive fields, weights free):
  writer: directed, with its own deep units. A table over h2, V2 (h2 -> h1), V1 (h1 -> x), all free; the world is in this family.
  reader: deterministic, one bottom-up pass, m1 = tanh(R1 x), m2 = tanh(R2^T m1).
  bound B(x) <= log p_V(x) with the reader's code. means: factorized over both layers, level 2 reads the level-1 MEANS. sampled: level 2 reads a SAMPLED level-1 code.
  Watching (teacher strings): writer and reader ascend the bound.
  Practice (own = True): in addition the writer descends the bound on negatives: its own strings, read back by the same reader (the writing state is not used), or a foreign law (stale own, a twin's).
  ws: classic wake-sleep (writer: wake with the sampled reader; reader: sleep on own strings with their writing state).
  exact: maximum likelihood (exact posterior on teacher strings).
flow: exact expected updates by enumeration (no sampling noise). Watching from a random start, then the arms from the watched state (deep weights reset to noise of size 1e-3).
mix:  batches of sampled strings from a random start; a fraction f of every batch is the learner's own strings, the rest fresh teacher strings (own-share heatmap at a fixed total count). --arms name:own fractions in eighths.
All learners of a run (cells x worlds x own fractions) are one batch on the GPU; laws over the 2^N strings are enumerated.
Usage: python experiments/dbm_learner.py flow|mix [--size 4,3,2] [--cells 0.7,1 ...] [--worlds 16] [--only <flow arms after Watching>] ...   (writes <out>/<mode>_G<G>T<T>M<M2><tag>.json)
"""
import argparse, json, pathlib
import numpy as np, torch
from tqdm.auto import tqdm
torch.set_default_dtype(torch.float64)
OUT = pathlib.Path("/nfs/gatsbystor/jbauer/generative-learning/results/dbm_learner")
lc = lambda u: torch.logaddexp(u, -u)                                                              # log 2 cosh
E = torch.einsum
clone = lambda P: {k: v.detach().clone().requires_grad_() for k, v in P.items()}
det = lambda d: {k: v.detach() for k, v in d.items()}

class Space:
    """All strings and codes of one world size, and the exact laws and bounds of a batch of L learners on them. Index letters: l learner, x string, h level-1 code, k deep state, g level-1 unit, m deep unit, n token."""
    def __init__(s, G, T, M2, dev, local=False):
        st = lambda n: torch.tensor(((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2 - 1, dtype=torch.float64, device=dev)
        s.G, s.T, s.M2, s.N, s.dev = G, T, M2, G * T, dev; s.X, s.H1, s.H2 = st(G * T), st(G), st(M2); s.TREE = torch.kron(torch.eye(G, device=dev), torch.ones(1, T, device=dev)); s.mask = s.TREE if local else torch.ones_like(s.TREE)   # local: every level-1 unit of the learner sees and writes only its own group of tokens
    def writer(s, P):
        logpi = torch.log_softmax(P["t"], -1); a = E("km,lgm->lkg", s.H2, P["V2"]); lph1_h2 = E("hg,lkg->lhk", s.H1, a) - lc(a).sum(-1)[:, None]; lph1 = torch.logsumexp(logpi[:, None] + lph1_h2, -1)
        u = E("hg,lgn->lhn", s.H1, P["V1"] * s.mask); lpx_h1 = E("xn,lhn->lxh", s.X, u) - lc(u).sum(-1)[:, None]; return dict(logpi=logpi, a=a, lph1_h2=lph1_h2, lph1=lph1, lpx_h1=lpx_h1, lpx=torch.logsumexp(lpx_h1 + lph1[:, None], -1))
    def reader(s, P):
        pre1 = E("xn,lgn->lxg", s.X, P["R1"] * s.mask); m1 = torch.tanh(pre1); pre2 = E("lxg,lgm->lxm", m1, P["R2"]); m2 = torch.tanh(pre2); pre2s = E("hg,lgm->lhm", s.H1, P["R2"]); lq = lambda pre, H: pre @ H.T - lc(pre).sum(-1, keepdim=True)
        return dict(m1=m1, m2=m2, lQ1=lq(pre1, s.H1), lQ2=lq(pre2, s.H2), lQ2s=lq(pre2s, s.H2), ent1=(lc(pre1) - pre1 * m1).sum(-1), ent2=(lc(pre2) - pre2 * m2).sum(-1))
    def bound(s, w, r, V2, kind):
        Q1 = r["lQ1"].exp()
        if kind == "means": Q2 = r["lQ2"].exp(); return (Q1 * w["lpx_h1"]).sum(-1) + (E("lxg,lgm->lxm", r["m1"], V2) * r["m2"]).sum(-1) + E("lxk,lk->lx", Q2, w["logpi"] - lc(w["a"]).sum(-1)) + r["ent1"] + r["ent2"]
        return (Q1 * (w["lpx_h1"] + (r["lQ2s"].exp() * (w["lph1_h2"] + w["logpi"][:, None] - r["lQ2s"])).sum(-1)[:, None])).sum(-1) + r["ent1"]
    def worlds(s, cells, seeds):
        """One world per (cell, seed), cells = (b1, s). Returns the laws and the quantities of the 6 Dec check."""
        b1 = torch.tensor([c[0] for c in cells for _ in seeds], device=s.dev); W2 = []
        for (_, sq) in cells:
            for seed in seeds: W = np.random.default_rng(seed).normal(size=(s.G, s.M2)); W2.append(W * np.sqrt(sq) / np.linalg.norm(W, axis=0))
        W2 = torch.tensor(np.stack(W2), device=s.dev); V1 = b1[:, None, None] * s.TREE[None]; P = dict(t=lc(E("km,lgm->lkg", s.H2, W2)).sum(-1), V2=W2, V1=V1); w = s.writer(P); lp = w["lpx"]; p = lp.exp()
        lp0 = s.writer(dict(t=torch.zeros_like(P["t"]), V2=torch.zeros_like(W2), V1=V1))["lpx"]; m = torch.tanh(E("xn,lgn->lxg", s.X, V1)); C = lambda q: E("lx,lxg,lxj->lgj", q, m, m); Cm = C(p); I = torch.eye(s.G, device=s.dev)
        Eh2 = torch.softmax(w["lpx_h1"] + w["lph1"][:, None], -1) @ (torch.softmax(w["logpi"][:, None] + w["lph1_h2"], -1) @ s.H2)                                    # world's posterior means of the deep units
        return dict(p=p, lp=lp, Eh2=Eh2, L=len(b1), meta=dict(b1=b1.tolist(), s=[c[1] for c in cells for _ in seeds], world=[sd for _ in cells for sd in seeds], W2=W2.flatten(1).norm(dim=1).tolist(), tree_floor=(p * (lp - lp0)).sum(1).tolist(),
                    kappa=(1 - torch.diagonal(Cm, dim1=1, dim2=2).mean(1)).tolist(), curv_means=torch.linalg.eigvalsh(Cm - I).amax(1).tolist(), curv_same=torch.linalg.eigvalsh(Cm - C(lp0.exp())).amax(1).tolist()))
    def init(s, seeds, scale=0.1):
        def one(seed): g = torch.Generator().manual_seed(seed); return [scale * torch.randn(*sh, generator=g) for sh in ((s.G, s.M2), (s.G, s.N), (s.G, s.N), (s.G, s.M2))]
        Z = [torch.stack(z).to(s.dev).requires_grad_() for z in zip(*map(one, seeds))]; return dict(t=torch.zeros(len(seeds), 2 ** s.M2, device=s.dev, requires_grad=True), V2=Z[0], V1=Z[1], R1=Z[2], R2=Z[3])
    def law(s, P): return s.writer(P)["lpx"].exp().detach()
    def step(s, P, p, kind, lr, own=False, neg=None, freeze=(), alive=None):
        """One update of every learner. p[l, x]: law of the teacher strings used (exact, or the empirical law of a batch). neg: None = the learner's own exact law; a tensor = that law; a function = applied to the own law (e.g. a sampler)."""
        w = s.writer(P); nl = lambda: w["lpx"].exp().detach() if neg is None else neg(w["lpx"].exp().detach()) if callable(neg) else neg
        if kind == "exact": loss = -(p * w["lpx"]).sum()
        elif kind == "ws":
            r = s.reader(P); wd = det(w); post = torch.softmax(wd["lpx_h1"] + wd["lph1"][:, None], -1); ph2 = torch.softmax(wd["logpi"][:, None] + wd["lph1_h2"], -1)
            loss = -(p * s.bound(w, det(r), P["V2"], "sampled")).sum() - (nl() * (post * (r["lQ1"] + (ph2 * r["lQ2s"]).sum(-1)[:, None])).sum(-1)).sum()
        else:
            r = s.reader(P); loss = -(p * s.bound(w, r, P["V2"], kind)).sum()
            if own: loss = loss + (nl() * s.bound(w, det(r), P["V2"], kind)).sum()
        for (k, v), g in zip(P.items(), torch.autograd.grad(loss, list(P.values()), allow_unused=True)):
            if g is not None and k not in freeze: v.data -= lr * (g if alive is None else g * alive.view(-1, *[1] * (g.dim() - 1))).nan_to_num(0.0, 0.0, 0.0)
    def stats(s, P, wd):
        with torch.no_grad():
            w = s.writer(P); m2 = s.reader(P)["m2"]; sp = wd["p"].sqrt()[:, :, None]; Y, Z = wd["Eh2"] * sp, m2 * sp; A = Z.transpose(1, 2) @ Z; ok = torch.diagonal(A, dim1=1, dim2=2).sum(1) > 1e-12
            beta = torch.linalg.solve(A + 1e-12 * torch.eye(s.M2, device=s.dev) * torch.diagonal(A, dim1=1, dim2=2).sum(1).clamp_min(1e-300)[:, None, None], Z.transpose(1, 2) @ Y)
            read = torch.where(ok, 1 - ((Y - Z @ beta) ** 2).sum((1, 2)) / (Y ** 2).sum((1, 2)), torch.zeros_like(ok, dtype=torch.float64))                        # share of the world's deep posterior means that the reader's deep units explain (linear, label-free)
            return dict(kl=(wd["p"] * (wd["lp"] - w["lpx"])).sum(1), V2=P["V2"].flatten(1).norm(dim=1), R2=P["R2"].flatten(1).norm(dim=1), read=read)

def marks(n, k=40): return sorted({0, n} | {int(round(x)) for x in np.geomspace(1, n, k)})

def trace(S, wd, P, kind, steps, lr, cap=20.0, twin=None, desc="", **kw):
    """Run one arm with exact expected updates. A learner whose population KL passes cap nats (or is not finite) is frozen there (diverged). twin: a second batch of learners that practice properly on their own strings; their law is our negatives."""
    ms, out, alive = set(marks(steps)), [], torch.ones(wd["L"], device=S.dev)
    for it in tqdm(range(steps + 1), desc=desc, leave=False):
        if it in ms: st = S.stats(P, wd); alive = alive * (st["kl"] < cap).double(); out.append(dict(step=it, **{k: v.tolist() for k, v in st.items()}))
        if twin is not None: kw["neg"] = S.law(twin); S.step(twin, wd["p"], "means", lr, own=True)
        S.step(P, wd["p"], kind, lr, alive=alive, **kw)
    return out

def flow(S, cells, nworlds, T1, T2, lr, only, reset_table=False):
    seeds = list(range(100, 100 + nworlds)); wd = S.worlds(cells, seeds); ls = [1000 * c + w for c in range(len(cells)) for w in range(nworlds)]; res = dict(meta=wd["meta"], arms={})
    def watched(off):
        P = S.init([l + off for l in ls]); tr = trace(S, wd, P, "means", T1, lr, desc="watching"); g = torch.Generator().manual_seed(77 + off)
        for k in ("V2", "R2"): P[k].data.copy_(1e-3 * torch.randn(P[k].shape, generator=g).to(S.dev))
        if reset_table: P["t"].data.zero_()                                                           # diagnostic: the watched table over the deep states is forgotten as well
        return P, tr
    one = S.init(ls); one["V2"].data.zero_(); res["one_layer"] = trace(S, wd, one, "exact", T1, lr, freeze=("V2", "t"), desc="one layer")[-1]["kl"]                # best one-layer writer (free first layer, exact posterior)
    C, res["arms"]["watching"] = watched(0); Ct, _ = watched(500_000); res["arms"]["scratch_own"] = trace(S, wd, S.init(ls), "means", T1, lr, own=True, desc="scratch_own")
    arms = dict(watch=dict(kind="means"), own=dict(kind="means", own=True), stale=dict(kind="means", own=True, neg=S.law(C)), twin_frozen=dict(kind="means", own=True, neg=S.law(Ct)), twin=dict(kind="means", own=True, twin=clone(Ct)),
                own_reader_frozen=dict(kind="means", own=True, freeze=("R1", "R2")), sampled=dict(kind="sampled"), sampled_own=dict(kind="sampled", own=True), ws=dict(kind="ws"), exact=dict(kind="exact"))
    for name, kw in arms.items():
        if not only or name in only: res["arms"][name] = trace(S, wd, clone(C), steps=T2, lr=lr, desc=name, **kw)
    return res

def mix(S, cells, nworlds, total, batch, lr, arms):
    """Own-share heatmap. Learners of an arm = cells x worlds x its own fractions; every update uses `batch` strings per learner, round(batch f) of them its own, the rest fresh teacher strings."""
    seeds = list(range(100, 100 + nworlds)); wd1 = S.worlds(cells, seeds); ms = {m // batch: m for m in (2 ** np.arange(9, int(np.log2(total)) + 1)).tolist() if m >= batch}; res = dict(meta=wd1["meta"], arms={}); g = torch.Generator(device=S.dev).manual_seed(0)
    draw = lambda q, wgt: torch.zeros_like(q).scatter_add_(1, torch.multinomial(q, batch, replacement=True, generator=g), wgt); spec = dict(means=dict(kind="means", own=True), sampled=dict(kind="sampled", own=True), ws=dict(kind="ws"), exact=dict(kind="exact"), twin=dict(kind="means", own=True))
    for arm, fr in arms.items():
        rep = lambda v: v.repeat_interleave(len(fr), 0); wd = dict(p=rep(wd1["p"]), lp=rep(wd1["lp"]), Eh2=rep(wd1["Eh2"]), L=wd1["L"] * len(fr)); f = torch.tensor(fr, device=S.dev).repeat(wd1["L"]); nO = (batch * f).round(); nT = batch - nO
        j = torch.arange(batch, device=S.dev)[None]; wT = (j < nT[:, None]) / nT[:, None]; wO = (j < nO[:, None]) / nO[:, None].clamp_min(1); ls = [1000 * c + w for c in range(len(cells)) for w in range(nworlds) for _ in fr]
        P = S.init(ls); twin = S.init([l + 500_000 for l in ls]) if arm == "twin" else None; alive = torch.ones(wd["L"], device=S.dev); out = []; kw = dict(spec[arm])
        for u in tqdm(range(total // batch + 1), desc=arm, leave=False):
            if u in ms: st = S.stats(P, wd); alive = alive * (st["kl"] < 20.0).double(); out.append(dict(samples=ms[u], **{k: v.tolist() for k, v in st.items()}))
            if twin is not None: tl = S.law(twin); S.step(twin, draw(wd["p"], wT), "means", lr, own=True, neg=lambda q: draw(q, wO)); kw["neg"] = draw(tl, wO)       # the twin practices on its own strings; ours are replaced by the twin's
            else: kw["neg"] = lambda q: draw(q, wO)
            S.step(P, draw(wd["p"], wT), lr=lr, alive=alive, **kw)
        res["arms"][arm] = dict(fractions=fr, trace=out)
    return res

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=("flow", "mix")); ap.add_argument("--size", default="4,3,2"); ap.add_argument("--cells", nargs="+", default=["0.7,1"]); ap.add_argument("--worlds", type=int, default=16)
    ap.add_argument("--T1", type=int, default=4000); ap.add_argument("--T2", type=int, default=6000); ap.add_argument("--lr", type=float, default=0.2); ap.add_argument("--total", type=int, default=2 ** 20); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--arms", nargs="+", default=["means:0,1,2,3,4,5,6,7", "sampled:0,1,2,3,4,5,6,7", "ws:2,4,6", "exact:0", "twin:4"]); ap.add_argument("--only", nargs="*", default=[]); ap.add_argument("--local", action="store_true"); ap.add_argument("--reset-table", action="store_true"); ap.add_argument("--device", default="cuda"); ap.add_argument("--out", default=str(OUT)); ap.add_argument("--tag", default=""); A = ap.parse_args(); size = tuple(map(int, A.size.split(","))); cells = [tuple(map(float, c.split(","))) for c in A.cells]; S = Space(*size, A.device, A.local)
    res = flow(S, cells, A.worlds, A.T1, A.T2, A.lr, A.only, A.reset_table) if A.mode == "flow" else mix(S, cells, A.worlds, A.total, A.batch, A.lr, {a.split(":")[0]: [int(k) / 8 for k in a.split(":")[1].split(",")] for a in A.arms})
    path = pathlib.Path(A.out) / f"{A.mode}_G{size[0]}T{size[1]}M{size[2]}{A.tag}.json"; path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(dict(args=vars(A), cells=cells, **res))); print(path)
