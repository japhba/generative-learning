"""Four-room maze for the forward-backward (FB) representation of Touati & Ollivier 2021 (arXiv 2103.07945; their "discrete maze").

World: 11 x 11 grid, a cross of walls with four doors, actions stay / up / down / left / right, deterministic (a move into a wall stays in place).
Watching: transitions of a uniform random walker, kept as the table nxt[s, a]. Reader B: the d smoothest non-constant modes of the walker's successor
matrix (chosen, as in fb_ring_toy.py; the paper trains B). Practice: for a code z, value iteration on the stored transitions for the reward B z gives the
policy pi_z, and F_z(s, a) = B(s) + gamma * (B summed over the discounted future of pi_z from the next state). No reward and no new data.
A reward r enters only afterwards, through its code z_R = E_rho[r B] (rho uniform over the free cells).
Writes reports/fb-maze-{reader,goal,dim,rewards}.{png,svg} and reports/fb-maze-toy.json.
"""
import json
import numpy as np, matplotlib.pyplot as plt
from pathlib import Path
from tqdm.auto import tqdm

SIDE, GAMMA, N_WALK, SEED, N_PAIRS = 11, 0.95, 200_000, 0, 200
DOORS = {(2, 5), (7, 5), (5, 1), (5, 8)}
MOVES = np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]])  # (row, column) steps; "stay" first, so that ties resolve to staying
DIMS, D_SMALL, D_LARGE = [4, 8, 12, 16, 24, 32, 40, 48, 56, 64, 80, 96, 103], 16, 64
OUT = Path(__file__).resolve().parents[1] / "reports"


def four_rooms():
    """Free cells as (row, column), the grid of their indices (-1 = wall), and the table of steps nxt[s, a]."""
    free = np.array([(r, c) for r in range(SIDE) for c in range(SIDE) if (r != 5 and c != 5) or (r, c) in DOORS]); index = -np.ones((SIDE, SIDE), dtype=int); index[free[:, 0], free[:, 1]] = np.arange(len(free))
    nxt = np.empty((len(free), 5), dtype=int)
    for s, cell in enumerate(free):
        for a, move in enumerate(MOVES): r, c = cell + move; nxt[s, a] = index[r, c] if 0 <= r < SIDE and 0 <= c < SIDE and index[r, c] >= 0 else s
    return free, index, nxt


def watch(rng, world):
    """Random walker's transitions -> table of atomic steps, the only thing kept from the data."""
    s, nxt = 0, -np.ones_like(world)
    for a in rng.integers(5, size=N_WALK): nxt[s, a] = world[s, a]; s = world[s, a]
    assert (nxt >= 0).all(), "the walker did not cover every (cell, action)"
    return nxt


def distances(nxt):
    n = len(nxt); D = np.where(np.eye(n, dtype=bool), 0, np.where((nxt[:, :, None] == np.arange(n)).any(1), 1, np.inf))
    for k in range(n): D = np.minimum(D, D[:, [k]] + D[[k], :])
    return D


def walker(nxt): n, A = nxt.shape; P = np.zeros((n, n)); np.add.at(P, (np.repeat(np.arange(n), A), nxt.ravel()), 1 / A); return P


def modes(nxt):
    """Eigenmodes of the walker, smoothest first, without the constant one, scaled so that E_rho[B B^T] = 1. Also the walker's successor eigenvalues."""
    P = walker(nxt); assert np.allclose(P, P.T); lam, U = np.linalg.eigh(P); order = np.argsort(-lam); assert np.allclose(U[:, order[0]] ** 2, 1 / len(nxt))
    return np.sqrt(len(nxt)) * U[:, order[1:]], 1 / (1 - GAMMA * lam[order])


def practice(B, Z, nxt, tol=1e-12):
    """Value iteration for the rewards B z, one code per row of Z. Returns the greedy policies pi[code, s]."""
    R, Q = Z @ B.T, np.zeros((len(Z), *nxt.shape))
    while True:
        Q_new = R[:, :, None] + GAMMA * Q.max(2)[:, nxt]; done = abs(Q_new - Q).max() < tol; Q = Q_new
        if done: return np.round(Q, 9).argmax(2)


def successor(pi, nxt): n = len(nxt); P = np.zeros((n, n)); P[np.arange(n), nxt[np.arange(n), pi]] = 1; return np.linalg.inv(np.eye(n) - GAMMA * P)


def forward(B, pi, nxt): return B[:, None, :] + GAMMA * (successor(pi, nxt) @ B)[nxt]


def best_returns(r, nxt):
    V = np.zeros(len(nxt))
    for _ in range(3000): V = r + GAMMA * V[nxt].max(1)
    return V


def frac_optimal(pi, r, V_best, nxt): return np.isclose(successor(pi, nxt) @ r, V_best, rtol=0, atol=1e-8).mean()


def route(pi, nxt, s):
    path = [s]
    while nxt[path[-1], pi[path[-1]]] not in path: path.append(nxt[path[-1], pi[path[-1]]])
    return path


def goal_scores(pi, g, nxt, D):
    """For the policy pi and the goal g: the paper's quality, and the share of starts that end on the goal / next to it / with the best route."""
    n = len(nxt); V = successor(pi, nxt)[:, g]; end = np.array([route(pi, nxt, s)[-1] for s in range(n)]); rests = nxt[end, pi[end]] == end
    return (V * (1 - GAMMA) / GAMMA ** D[:, g]).mean(), ((end == g) & rests).mean(), ((D[end, g] == 1) & rests).mean(), np.isclose(V, GAMMA ** D[:, g] / (1 - GAMMA), rtol=0, atol=1e-8).mean()


def checks(Ball, nxt):
    # with every mode, F^T B is the successor density of the policy it defines (the FB condition), up to the constant mode left out of B
    n = len(nxt); z = np.random.default_rng(1).normal(size=n - 1); pi = practice(Ball, z[None], nxt)[0]; F = forward(Ball, pi, nxt)
    M = np.eye(n)[:, None, :] + GAMMA * successor(pi, nxt)[nxt]
    assert np.allclose(F @ Ball.T, n * M - 1 / (1 - GAMMA), atol=1e-6), "F^T B is not the successor density"


def show(ax, values, free, cmap, **kw):
    img = np.full((SIDE, SIDE), np.nan); img[free[:, 0], free[:, 1]] = values
    ax.imshow(img, cmap=plt.get_cmap(cmap).with_extremes(bad="0.25"), **kw); ax.set(xticks=[], yticks=[])


def arrows(ax, pi, free, **kw): go = pi > 0; ax.quiver(free[go, 1], free[go, 0], MOVES[pi[go], 1], MOVES[pi[go], 0], angles="xy", scale_units="xy", scale=1.6, pivot="mid", **kw)


def mark(ax, free, cells, marker, **kw): ax.plot(free[cells, 1], free[cells, 0], marker=marker, linestyle="none", **kw)


def save(fig, name): fig.savefig(OUT / f"{name}.svg"); fig.savefig(OUT / f"{name}.png", dpi=150); plt.close(fig); print(OUT / f"{name}.png")


def main():
    free, index, world = four_rooms(); nxt = watch(np.random.default_rng(SEED), world); n = len(nxt); D = distances(nxt); Ball, spectrum = modes(nxt); checks(Ball, nxt)
    cell = lambda r, c: int(index[r, c]); rho_code = lambda r, B: (r[:, None] * B).mean(0); numbers = dict(cells=n, gamma=GAMMA, longest_route=int(D.max()), successor_eigenvalues=spectrum[:8].round(2).tolist(), dims=DIMS)

    # the reader's first components
    fig, axes = plt.subplots(1, 6, figsize=plt.figaspect(0.19), layout="constrained")
    for k, ax in enumerate(axes): show(ax, Ball[:, k], free, "RdBu_r", vmin=-abs(Ball[:, :6]).max(), vmax=abs(Ball[:, :6]).max()); ax.set_title(f"$B_{k + 1}$")
    save(fig, "fb-maze-reader")

    # one goal at a small and a large code dimension
    g, s0 = cell(8, 8), cell(1, 1); fig, axes = plt.subplots(2, 4, figsize=plt.figaspect(0.52), layout="constrained"); numbers["example"] = dict(goal=[8, 8], start=[1, 1], distance=int(D[s0, g]))
    for row, d in zip(axes, (D_SMALL, D_LARGE)):
        B = Ball[:, :d]; z = rho_code(np.eye(n)[g], B); pi = practice(B, z[None], nxt)[0]; F = forward(B, pi, nxt); path = route(pi, nxt, s0); a0 = pi[s0]
        seen, value = B @ z, (F @ z).max(1); future = (1 - GAMMA) * (np.eye(n)[s0] + GAMMA * successor(pi, nxt)[nxt[s0, a0]]); through_B = (1 - GAMMA) / n * F[s0, a0] @ B.T + 1 / n
        assert np.isclose(future.sum(), 1) and np.isclose(through_B.sum(), 1); root = lambda x: np.sign(x) * np.sqrt(abs(x))
        show(row[0], seen, free, "RdBu_r", vmin=-abs(seen).max(), vmax=abs(seen).max()); show(row[1], value, free, "viridis"); arrows(row[1], pi, free, color="w"); row[1].plot(free[path, 1], free[path, 0], color="C1")
        for ax, x in zip(row[2:], (future, through_B)): show(ax, root(x), free, "RdBu_r", vmin=-root(future.max()), vmax=root(future.max()))
        for ax in row: mark(ax, free, [g], "*", color="k"); mark(ax, free, [s0], "o", color="C1")
        row[0].set_ylabel(f"d = {d}")
        numbers["example"][str(d)] = dict(end=free[path[-1]].tolist(), steps=len(path) - 1, end_to_goal=int(D[path[-1], g]), seen_peak=free[seen.argmax()].tolist(), seen_at_goal=float(seen[g]), seen_min=float(seen.min()))
    for ax, title in zip(axes[0], ("reward $r_z$", "value and policy", "true future", "future through $B$")): ax.set_title(title)
    save(fig, "fb-maze-goal")

    # what the code dimension buys: every goal, and the nearer of two goals
    rng = np.random.default_rng(SEED); R = np.array([np.eye(n)[a] + np.eye(n)[b] for a, b in (rng.choice(n, 2, replace=False) for _ in range(N_PAIRS))]); best = [best_returns(r, nxt) for r in tqdm(R, desc="best returns")]; one, two = [], []
    for d in tqdm(DIMS, desc="code dimension"):
        B = Ball[:, :d]; one.append(np.mean([goal_scores(pi, g_, nxt, D) for g_, pi in enumerate(practice(B, B / n, nxt))], 0))
        two.append(np.mean([frac_optimal(pi, r, V, nxt) for r, V, pi in zip(R, best, practice(B, R @ B / n, nxt))]))
    one = np.array(one); numbers |= dict(quality=one[:, 0].tolist(), on_goal=one[:, 1].tolist(), next_to_goal=one[:, 2].tolist(), best_route=one[:, 3].tolist(), two_goals=two)
    fig, ax = plt.subplots(layout="constrained")
    ax.plot(DIMS, one[:, 1], marker="o", label="one goal: ends on the goal"); ax.plot(DIMS, one[:, 2], marker="o", label="one goal: ends next to the goal"); ax.plot(DIMS, two, marker="o", label="nearer of two goals: best policy")
    ax.set(xlabel="code dimension d", ylabel="share of starts"); ax.legend(); save(fig, "fb-maze-dim")

    # rewards that are not single goals
    g0, g1 = cell(8, 8), cell(2, 2); ga, sa, blocked = cell(8, 10), cell(8, 6), cell(8, 8); gd, sd, door = cell(8, 8), cell(2, 8), cell(5, 8)
    tasks = (("nearer of two goals, d = 64", D_LARGE, np.eye(n)[g0] + np.eye(n)[g1], [g0, g1], [], None), ("goal and a cell to avoid, d = 64", D_LARGE, np.eye(n)[ga] - 2 * np.eye(n)[blocked], [ga], [blocked], sa),
             ("goal and a closed door, d = 103", n - 1, np.eye(n)[gd] - 20 * np.eye(n)[door], [gd], [door], sd))
    fig, axes = plt.subplots(1, 3, figsize=plt.figaspect(0.36), layout="constrained"); numbers["rewards"] = {}
    for ax, (title, d, r, goals, avoid, start) in zip(axes, tasks):
        B = Ball[:, :d]; pi = practice(B, rho_code(r, B)[None], nxt)[0]; F = forward(B, pi, nxt); show(ax, (F @ rho_code(r, B)).max(1), free, "viridis"); arrows(ax, pi, free, color="w"); mark(ax, free, goals, "*", color="k"); mark(ax, free, avoid, "X", color="C3"); ax.set_title(title)
        numbers["rewards"][title] = dict(best_policy=float(frac_optimal(pi, r, best_returns(r, nxt), nxt)))
        if start is not None: path = route(pi, nxt, start); ax.plot(free[path, 1], free[path, 0], color="C1"); mark(ax, free, [start], "o", color="C1"); numbers["rewards"][title] |= dict(steps=len(path) - 1, reaches_goal=path[-1] == goals[0], avoids=not set(path) & set(avoid), shortest=int(D[start, goals[0]]))
    save(fig, "fb-maze-rewards")
    for name, d, r, s, target in (("closed door, d = 64", D_LARGE, np.eye(n)[gd] - 20 * np.eye(n)[door], sd, gd), ("cell to avoid, penalty 20, d = 64", D_LARGE, np.eye(n)[ga] - 20 * np.eye(n)[blocked], sa, ga)):
        B = Ball[:, :d]; pi = practice(B, rho_code(r, B)[None], nxt)[0]; path = route(pi, nxt, s); numbers["rewards"][name] = dict(best_policy=float(frac_optimal(pi, r, best_returns(r, nxt), nxt)), steps=len(path) - 1, reaches_goal=path[-1] == target)
    (OUT / "fb-maze-toy.json").write_text(json.dumps(numbers, indent=1, default=lambda x: x.item())); print(json.dumps(numbers, default=lambda x: x.item()))


if __name__ == "__main__": main()
