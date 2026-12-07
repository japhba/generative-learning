"""Relation world: a token states whether two hidden sites agree. Checking and writing are local, parsing is not.

World: N = L*L sites on a rhombus-shaped patch of the triangular lattice with open boundaries, u_a = +-1 uniform, one token per edge,
x_ab = u_a u_b (E = 3L^2 - 4L + 1 tokens, 2(L-1)^2 triangles, 2^(N-1) valid strings). The product of the three tokens of a triangle is +1,
and on the open patch the triangles are all the checks there are; a site is the product of the tokens on a path to a reference site.
`--hub` adds a site joined to all others, which makes every site one token away from a reference (control).

Learner: writer with N_z = N private deep units and a constant unit, token e ~ sigmoid(2 beta W_e . phi(z)), phi = products of two units, rows
of W of unit norm; verifier = third-order memory stamped by 32 stored teacher strings; parser = one layer over tokens and products of two tokens.
Arms: practice (own samples, the verifier's vote as third factor), sleep (classic wake-sleep, no verdict), ae (teacher strings, backprop),
exact (wake with the exact posterior), foreign (a twin's strings, parsed), drawn (teacher strings credited to a drawn z), nocap, mix:<own share>.
Added while running (see the protocol): settle (no writer: the check memory run as an attractor from a random string), cleanup (own string,
settled by the check memory, plain Hebb from the deep state to the settled tokens), grad[:lambda] (the writer as a network: gradient ascent on
the expected number of passed checks, minus lambda times the squared token means and token-pair correlations), trial[:rho] (sparse rows, one
check per token and step, fan-out as a resource; rho > 0 gives deep unit i a local field around site i).

Usage: python experiments/relation_world.py --L 5 --arms practice,sleep,ae --seeds 16 --total 22 [--hub] [--device cuda]
Protocol: experiments/RELATION_WORLD_PROTOCOL.md. Output: /nfs/gatsbystor/jbauer/generative-learning/results/relation_world/<tag>.json
"""
import argparse, json, math, pathlib, time
import numpy as np, torch
from tqdm.auto import tqdm

OUT = pathlib.Path("/nfs/gatsbystor/jbauer/generative-learning/results/relation_world")
LS = torch.nn.functional.logsigmoid


def gf2_rank(M):
    """Rank over GF(2) of a 0/1 matrix."""
    M = np.array(M, dtype=np.uint8) % 2; r = 0
    for c in range(M.shape[1]):
        piv = np.nonzero(M[r:, c])[0]
        if len(piv) == 0: continue
        M[[r, r + piv[0]]] = M[[r + piv[0], r]]; rows = np.nonzero(M[:, c])[0]; rows = rows[rows != r]; M[rows] ^= M[r]; r += 1
        if r == M.shape[0]: break
    return r


def coin(p, gen): return torch.where(torch.rand(p.shape, device=p.device, generator=gen) < p, 1.0, -1.0)


class World:
    def __init__(s, L, hub, dev, wrap=False):
        N = L * L; idx = lambda q, r: (q % L) * L + (r % L)
        edges = [(idx(q, r), idx(q + dq, r + dr)) for q in range(L) for r in range(L) for dq, dr in ((1, 0), (0, 1), (1, 1)) if wrap or (q + dq < L and r + dr < L)] + ([(N, a) for a in range(N)] if hub else [])
        s.L, s.N, s.E, s.dev = L, N + hub, len(edges), dev; s.edges = torch.tensor(edges, device=dev); eid = {frozenset(e): k for k, e in enumerate(edges)}; assert len(eid) == s.E
        nb = [[] for _ in range(s.N)]
        for a, b in edges: nb[a].append(b); nb[b].append(a)
        s.tri = torch.tensor(sorted({tuple(sorted((eid[frozenset((a, b))], eid[frozenset((a, c))], eid[frozenset((b, c))]))) for a in range(s.N) for b in nb[a] for c in nb[a] if b < c and frozenset((b, c)) in eid}), device=dev)
        order, parent = [0], {0: None}                                                                    # spanning tree from site 0, for the validity test
        for a in order:
            for b in nb[a]:
                if b not in parent: parent[b] = (a, eid[frozenset((a, b))]); order.append(b)
        s.tree = [(b, *parent[b]) for b in order[1:]]
        s.D = torch.full((s.N, s.N), 99.0)                                                                # distances between sites
        for src in range(s.N):
            s.D[src, src] = 0; queue = [src]
            for a in queue:
                for b in nb[a]:
                    if s.D[src, b] > 90: s.D[src, b] = s.D[src, a] + 1; queue.append(b)
        s.radius = int(s.D.max(1).values.min()); s.within2 = int((s.D <= 2).sum(1).max()); s.D = s.D.to(dev)                # best pinned site: sites within distance 2 of it
        s.G = np.zeros((s.E, s.N), np.uint8); s.G[np.arange(s.E), [a for a, b in edges]] = 1; s.G[np.arange(s.E), [b for a, b in edges]] = 1

    def strings(s, n, gen): u = torch.randint(0, 2, (n, s.N), device=s.dev, generator=gen) * 2.0 - 1; return u[:, s.edges[:, 0]] * u[:, s.edges[:, 1]]

    def valid(s, x):
        u = torch.ones(len(x), s.N, device=s.dev)
        for b, a, e in s.tree: u[:, b] = u[:, a] * x[:, e]
        return ((u[:, s.edges[:, 0]] * u[:, s.edges[:, 1]]) == x).all(1)

    def passed(s, x): return (x[:, s.tri[:, 0]] * x[:, s.tri[:, 1]] * x[:, s.tri[:, 2]] > 0).float().mean().item()


class Verifier:
    """Third-order memory over all triples of tokens: a triple is a check if its product never changed over the stored strings."""
    def __init__(s, X):
        P, E = X.shape; f, g = torch.triu_indices(E, E, 1, device=X.device); C = (X[:, f] * X[:, g]).T @ X      # (pairs, E): sum of x_f x_g x_e
        p, e = ((C.abs() == P) & (torch.arange(E, device=X.device)[None] > g[:, None])).nonzero(as_tuple=True)  # each triple once
        s.tri = torch.stack([f[p], g[p], e], 1); s.sign = C[p, e].sign(); s.flat = s.tri.T.flatten()
        s.count = torch.zeros(E, device=X.device).index_add_(0, s.flat, torch.ones(len(s.flat), device=X.device)).clamp(min=1)

    def votes(s, x):
        """t_e in [-1, 1]: mean over the checks of token e of the product of the other two tokens."""
        prod = s.sign * x[:, s.tri[:, 0]] * x[:, s.tri[:, 1]] * x[:, s.tri[:, 2]]
        return torch.zeros_like(x).index_add_(1, s.flat, prod.repeat(1, 3) * x[:, s.flat]) / s.count


class Writer:
    def __init__(s, E, Nz, beta, dev, gen):
        s.K = Nz + 1; s.i, s.j = torch.triu_indices(s.K, s.K, 1, device=dev); s.beta, s.Nz, s.dev = beta, Nz, dev   # unit 0 is the constant
        s.W = torch.randn(E, len(s.i), device=dev, generator=gen); s.norm()
    def norm(s): s.W /= s.W.norm(dim=1, keepdim=True)
    def phi(s, z): zc = torch.cat([torch.ones(len(z), 1, device=s.dev), z], 1); return zc[:, s.i] * zc[:, s.j]
    def draw(s, n, gen): return torch.randint(0, 2, (n, s.Nz), device=s.dev, generator=gen) * 2.0 - 1
    def write(s, z, gen): f = s.phi(z); return f, coin(torch.sigmoid(2 * s.beta * f @ s.W.T), gen)
    def hebb(s, t, f, lr): s.W += lr * t.T @ f / len(f); s.norm()
    def usage(s): w = (s.W ** 2).sum(0); return torch.zeros(s.K, device=s.dev).index_add_(0, s.i, w).index_add_(0, s.j, w)[1:]
    def cap(s, F):
        if F > 0: g = torch.cat([torch.ones(1, device=s.dev), (F / s.usage()).clamp(max=1) ** 0.5]); s.W *= g[s.i] * g[s.j]; s.norm()


class Parser:
    """Reader into the deep units: one layer over tokens and products of two tokens, trained by Sleep (delta rule)."""
    def __init__(s, E, Nz, dev): s.f, s.g = torch.triu_indices(E, E, 1, device=dev); s.R = torch.zeros(Nz, E + len(s.f), device=dev)
    def psi(s, x): return torch.cat([x, x[:, s.f] * x[:, s.g]], 1)
    def mean(s, x): return torch.tanh(s.psi(x) @ s.R.T)
    def sleep(s, z, x, lr): p = s.psi(x); s.R += lr * (z - torch.tanh(p @ s.R.T)).T @ p / len(x)


def all_z(Nz, dev): return ((torch.arange(2 ** Nz, device=dev)[:, None] >> torch.arange(Nz, device=dev)) & 1) * 2.0 - 1


def loglik(A, x):
    """log p(x | z) for every string (rows) and every deep state (columns); A = logits of every deep state."""
    return ((1 + x) / 2) @ LS(2 * A).T + ((1 - x) / 2) @ LS(-2 * A).T


def measure(world, wr, W, beta, gen, Xt, Phi=None, n=4096):
    z = wr.draw(n, gen); a = beta * wr.phi(z) @ W.T; xs, x0 = coin(torch.sigmoid(2 * a), gen), a.sign(); E = world.E
    top = W.abs().argmax(1); GW = np.zeros((E, wr.K), np.uint8); GW[np.arange(E), wr.i[top].cpu().numpy()] = 1; GW[np.arange(E), wr.j[top].cpu().numpy()] = 1; GW = GW[:, 1:]
    rW = gf2_rank(GW); cover = (rW + world.N - 1 - gf2_rank(np.concatenate([GW, world.G], 1))) / (world.N - 1)
    rms = lambda x: (((x.T @ x / len(x)) ** 2).sum() - E).div(E * (E - 1)).sqrt().item()
    xv = x0[world.valid(x0)][:512]; span = gf2_rank((xv < 0).cpu().numpy()) / (world.N - 1) if len(xv) else 0.0                # GF(2) rank of the valid own strings (bit = sites differ): 1 if they span the code
    out = dict(pass_noisy=world.passed(xs), valid_noisy=world.valid(xs).float().mean().item(), pass_sign=world.passed(x0), valid_sign=world.valid(x0).float().mean().item(), cover=cover, span=span, units=int((GW.sum(0) > 0).sum()),
               sharp=((W ** 2).max(1).values / (W ** 2).sum(1)).mean().item(), singles=int((wr.i[top] == 0).sum()), pair_own=rms(xs), pair_teacher=rms(Xt[:n]))
    if Phi is not None:                                                                                   # exact KL(p_star || p_W), over a fixed sample of teacher strings
        A = beta * Phi @ W.T; lp = torch.cat([torch.logsumexp(loglik(A, x), 1) for x in Xt[:2048].split(256)]) - wr.Nz * math.log(2); out["kl"] = (-(world.N - 1) * math.log(2) - lp.mean()).item()
    return out


def settle(x, ver, T, gen, p=0.34):
    """The check memory run as an attractor: a token flips if more of its checks fail than pass (a coin decides ties); a third of the tokens update per sweep."""
    for _ in range(T):
        prod = ver.sign * x[:, ver.tri[:, 0]] * x[:, ver.tri[:, 1]] * x[:, ver.tri[:, 2]]; F = torch.zeros_like(x).index_add_(1, ver.flat, prod.repeat(1, 3))
        r = torch.rand(2, *x.shape, device=x.device, generator=gen); x = torch.where(((F < 0) | ((F == 0) & (r[0] < 0.5))) & (r[1] < p), -x, x)
    return x


def field_mask(world, wr, rho):
    """Local fields: deep unit i sits at site i and reaches the tokens whose two sites are within distance rho of it; the constant unit reaches the tokens of one central site."""
    D = world.D; a, b = world.edges[:, 0], world.edges[:, 1]; c = int((D <= 2).sum(1).argmax()); ok = torch.cat([((a == c) | (b == c))[:, None], (D[a] <= rho) & (D[b] <= rho)], 1)
    return (ok[:, wr.i] & ok[:, wr.j]).float()


def l1_project(W):
    """Rows onto the L1 ball of radius 1 (sparse rows)."""
    a = W.abs(); over = a.sum(1) > 1; srt, _ = a.sort(1, descending=True); cs = srt.cumsum(1) - 1; k = torch.arange(1, W.shape[1] + 1, device=W.device); rho = ((srt * k > cs).float() * k).argmax(1)
    theta = (cs.gather(1, rho[:, None]) / (rho[:, None] + 1)).clamp(min=0); return torch.where(over[:, None], W.sign() * (a - theta).clamp(min=0), W)


class Trial:
    """Exploratory practice rule: rows start at zero and live on the L1 ball; each token listens to one of its checks per step; potentiation needs free fan-out at both deep units."""
    def __init__(s, world, ver, wr, rho, lr, F):
        s.wr, s.ver, s.lr, s.F = wr, ver, lr, F; s.M = field_mask(world, wr, rho) if rho > 0 else torch.ones_like(wr.W); lists = [[] for _ in range(world.E)]
        for k, t in enumerate(ver.tri.tolist()):
            for e in t: lists[e].append(k)
        s.n = torch.tensor([len(l) for l in lists], device=wr.dev); s.chk = torch.tensor([l + [0] * (int(s.n.max()) - len(l)) for l in lists], device=wr.dev); wr.W = torch.zeros_like(wr.W)
    def step(s, B, gen):
        wr, ver = s.wr, s.ver; f, x = wr.write(wr.draw(B, gen), gen); prod = ver.sign * x[:, ver.tri[:, 0]] * x[:, ver.tri[:, 1]] * x[:, ver.tri[:, 2]]
        pick = s.chk.gather(1, (torch.rand(len(s.n), device=wr.dev, generator=gen) * s.n).long()[:, None])[:, 0]; d = (prod[:, pick] * x).T @ f / B              # one check per token this step
        w = wr.W.abs().sum(0); full = (torch.zeros(wr.K, device=wr.dev).index_add_(0, wr.i, w).index_add_(0, wr.j, w) >= s.F).float(); blocked = torch.maximum(full[wr.i], full[wr.j])[None]
        wr.W = l1_project((wr.W + s.lr * torch.where(d * wr.W >= 0, d * (1 - blocked), d)) * s.M)


def string_code(world, x): return ((x[:, [e for _, _, e in world.tree]] > 0).long() * (2 ** torch.arange(world.N - 1, device=x.device))).sum(1)


def deficit(world, x):
    """Share of the valid strings that occur among the valid rows of x, and how many bits their distribution falls short of uniform."""
    cnt = torch.bincount(string_code(world, x[world.valid(x)]), minlength=2 ** (world.N - 1)).float(); p = cnt / cnt.sum(); return (cnt > 0).float().mean().item(), world.N - 1 + (p[p > 0] * p[p > 0].log2()).sum().item()


class AE(torch.nn.Module):
    """Reader (tokens and pairs of tokens -> code) and writer (pairs of code units -> tokens) trained on teacher strings by backprop."""
    def __init__(s, wr, par, E, gen):
        super().__init__(); s.wr, s.par = wr, par
        s.R = torch.nn.Parameter(0.01 * torch.randn(wr.Nz, par.R.shape[1], device=wr.dev, generator=gen)); s.W = torch.nn.Parameter(torch.randn(E, len(wr.i), device=wr.dev, generator=gen) / math.sqrt(len(wr.i)))
    def code(s, x): m = torch.tanh(s.par.psi(x) @ s.R.T); return m + (torch.where(m >= 0, 1.0, -1.0) - m).detach()                        # straight-through binary code
    def loss(s, x):
        zb = s.code(x); a = s.wr.phi(zb) @ s.W.T; c = zb.T @ zb / len(zb)
        return torch.nn.functional.softplus(-2 * x * a).mean() + 0.1 * (zb.mean(0) ** 2).mean() + 0.1 * ((c - torch.eye(len(c), device=c.device)) ** 2).mean()


def run_settle(L, hub, seed, dev):
    gen = torch.Generator(device=dev).manual_seed(seed); world = World(L, hub, dev); ver = Verifier(world.strings(32, gen)); n = 2 ** 20 if world.N <= 16 else 2 ** 14; x = coin(torch.full((n, world.E), 0.5, device=dev), gen); rows, done = [], 0
    for T in (10, 20, 40, 80, 160, 320, 640, 1280): x = settle(x, ver, T - done, gen); done = T; rows.append(dict(sweeps=T, valid=world.valid(x).float().mean().item(), passed=world.passed(x)))
    out = dict(arm="settle", L=L, hub=hub, seed=seed, sites=world.N, tokens=world.E, rows=rows)
    if world.N <= 16: out["reach"], out["deficit"] = deficit(world, x); out["reach_teacher"], out["deficit_teacher"] = deficit(world, world.strings(n, gen))
    return out


def run(arm, L, hub, seed, total, batch, lr, beta, F, lr_R, dev, sweeps, lr_trial):
    gen = torch.Generator(device=dev).manual_seed(seed); world = World(L, hub, dev); ver = Verifier(world.strings(32, gen)); wr = Writer(world.E, world.N, beta, dev, gen); Xt = world.strings(4096, gen); kind, _, opt_s = arm.partition(":")
    par = Parser(world.E, world.N, dev); Phi = wr.phi(all_z(wr.Nz, dev)) if wr.Nz <= 17 else None; steps = 2 ** total // batch; evals = sorted({0, steps} | {round(2 ** (k / 2)) for k in range(2, 2 * int(math.log2(steps)) + 1)})
    true = {tuple(t) for t in world.tri.tolist()}; mine = {tuple(sorted(t)) for t in ver.tri.tolist()}; rows = []
    info = dict(arm=arm, L=L, hub=hub, seed=seed, sites=world.N, tokens=world.E, checks_true=len(true), checks_found=len(mine & true), checks_false=len(mine - true), radius=world.radius, within2=world.within2)
    own = float(arm.split(":")[1]) if arm.startswith("mix") else {"practice": 1, "nocap": 1, "sleep": 0.5, "foreign": 0.5}.get(arm, 0); n_own = round(own * batch)
    if arm == "ae": ae = AE(wr, par, world.E, gen); opt = torch.optim.Adam(ae.parameters(), lr=3e-3)
    if arm == "foreign": tw = Writer(world.E, world.N, beta, dev, gen)
    if kind == "grad": Wg = torch.nn.Parameter(0.01 * torch.randn(wr.W.shape, device=dev, generator=gen)); opt = torch.optim.Adam([Wg], lr=0.01); lam = float(opt_s or 0)
    if kind == "cleanup": wr.W = 0.01 * torch.randn(wr.W.shape, device=dev, generator=gen)
    if kind == "trial": tr = Trial(world, ver, wr, int(opt_s or 0), lr_trial, F)
    for step in tqdm(range(steps + 1), desc=f"{arm} L{L} seed {seed}", leave=False):
        if step in evals:
            W, b = (ae.W.detach(), 1.0) if arm == "ae" else (Wg.detach(), 1.0) if kind == "grad" else (wr.W, beta); row = dict(strings=step * batch, **measure(world, wr, W, b, gen, Xt, Phi))
            if step == steps and wr.Nz <= 16: row["all_valid"] = world.valid((Phi @ W.T).sign()).float().mean().item(); row["reach"], row["deficit"] = deficit(world, (Phi @ W.T).sign())
            if arm == "ae": row["rewrite_pass"] = world.passed((wr.phi(ae.code(Xt)) @ W.T).sign())
            if arm in ("sleep", "foreign") or arm.startswith("mix"): z = wr.draw(4096, gen); row["parse_own"] = (par.mean(wr.write(z, gen)[1]).sign() == z).float().mean().item()
            rows.append(row)
        if arm == "ae": opt.zero_grad(); ae.loss(world.strings(batch, gen)).backward(); opt.step(); continue
        if kind == "grad":
            m = torch.tanh(wr.phi(wr.draw(batch, gen)) @ Wg.T); C = m.T @ m / batch; pen = (C ** 2).sum() - (C.diagonal() ** 2).sum() + (m.mean(0) ** 2).sum()
            J = (ver.sign * m[:, ver.tri[:, 0]] * m[:, ver.tri[:, 1]] * m[:, ver.tri[:, 2]]).mean(0).sum(); opt.zero_grad(); (lam * pen - J).backward(); opt.step(); continue
        if kind == "cleanup":
            f, x = wr.write(wr.draw(batch, gen), gen); wr.W = wr.W + lr * settle(x, ver, sweeps, gen).T @ f / batch; wr.W = wr.W / wr.W.norm(dim=1, keepdim=True).clamp(min=1); continue
        if kind == "trial": tr.step(batch, gen); continue
        if arm == "exact":
            x = world.strings(batch, gen); q = torch.softmax(loglik(beta * Phi @ wr.W.T, x), 1); wr.W += lr * x.T @ (q @ Phi) / batch; wr.norm(); wr.cap(F); continue
        if arm == "drawn": wr.hebb(world.strings(batch, gen), wr.phi(wr.draw(batch, gen)), lr); wr.cap(F); continue
        if n_own:                                                                                         # own samples: writing state kept
            z = wr.draw(n_own, gen); f, x = wr.write(z, gen)
            if arm not in ("practice", "nocap"): par.sleep(z, x, lr_R)
            if arm not in ("sleep", "foreign"): wr.hebb(ver.votes(x), f, lr * n_own / batch)
        if arm == "foreign":                                                                              # a twin practices; its strings are parsed and judged
            z2 = tw.draw(batch - n_own, gen); f2, x2 = tw.write(z2, gen); tw.hebb(ver.votes(x2), f2, lr); tw.cap(F); wr.hebb(ver.votes(x2), wr.phi(par.mean(x2)), lr * (batch - n_own) / batch)
        elif n_own < batch and arm not in ("practice", "nocap"):                                          # teacher strings: wake through the parser's mean code
            x = world.strings(batch - n_own, gen); wr.hebb(x, wr.phi(par.mean(x)), lr * (batch - n_own) / batch)
        if arm != "nocap": wr.cap(F)
    return dict(**info, rows=rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--L", type=int, default=4); ap.add_argument("--hub", action="store_true"); ap.add_argument("--arms", default="practice"); ap.add_argument("--seeds", type=int, default=16); ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--total", type=int, default=22, help="log2 of the number of strings"); ap.add_argument("--batch", type=int, default=1024); ap.add_argument("--lr", type=float, default=0.1); ap.add_argument("--beta", type=float, default=4.0)
    ap.add_argument("--F", type=float, default=8.0); ap.add_argument("--lr-R", type=float, default=0.05); ap.add_argument("--device", default="cuda"); ap.add_argument("--tag", default=""); ap.add_argument("--sweeps", type=int, default=40); ap.add_argument("--lr-trial", type=float, default=0.3)
    a = ap.parse_args(); t0 = time.time(); runs = []; tag = a.tag or f"L{a.L}{'hub' if a.hub else ''}"; OUT.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for arm in tqdm(a.arms.split(","), desc="arms"):
            for seed in tqdm(range(a.seed0, a.seed0 + a.seeds), desc=arm, leave=False):
                if arm == "settle": runs.append(run_settle(a.L, a.hub, seed, a.device)); print("settle     seed", seed, [(r["sweeps"], round(r["valid"], 4)) for r in runs[-1]["rows"]], {k: round(v, 4) for k, v in runs[-1].items() if "reach" in k or "deficit" in k}, flush=True); continue
                with torch.set_grad_enabled(arm == "ae" or arm.startswith("grad")): runs.append(run(arm, a.L, a.hub, seed, a.total, a.batch, a.lr, a.beta, a.F, a.lr_R, a.device, a.sweeps, a.lr_trial))
                r = runs[-1]; e = r["rows"][-1]; print(f"{arm:10s} seed {seed:3d} checks {r['checks_found']}/{r['checks_true']} (+{r['checks_false']} false)  pass {e['pass_sign']:.3f}  valid {e['valid_sign']:.3f}  cover {e['cover']:.2f}  span {e['span']:.2f}  units {e['units']}  sharp {e['sharp']:.2f}" + (f"  KL {e['kl']:.3f}" if "kl" in e else ""), flush=True)
    json.dump(dict(args=vars(a), runs=runs, seconds=time.time() - t0), open(OUT / f"{tag}.json", "w")); print(OUT / f"{tag}.json")
