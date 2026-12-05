"""Ring toy for the forward-backward (FB) representation of Touati & Ollivier 2021 (arXiv 2103.07945; their Appendix B.2 example).

World: ring of K sites, actions stay / -1 / +1, deterministic. Watching: transitions of a uniform random walker.
Reader B: the lowest d/2 harmonics of the ring, or one unit per site (d = K). Practice: Bellman sweeps on the stored
transitions, F_z(s,a) <- B(s) + gamma F_z(s', pi_z(s')) with pi_z greedy on F_z . z. No reward and no new data.
A reward r enters only afterwards, through its code z_R = E_rho[r B] (rho uniform over sites).
"""
import json
import numpy as np, matplotlib.pyplot as plt
from pathlib import Path
from tqdm.auto import tqdm

K, GAMMA, N_WALK, SEED, SWEEPS_FINAL = 32, 0.95, 4000, 0, 600
ACTIONS = np.array([0, -1, 1])  # "stay" first, so that ties resolve to staying
OUT = Path(__file__).resolve().parents[1] / "reports" / "fb-ring-toy.png"


def watch(rng):
    """Random walker's transitions -> table of atomic steps nxt[s, a], the only thing kept from the data."""
    s, nxt = 0, -np.ones((K, 3), dtype=int)
    for _ in range(N_WALK): a = rng.integers(3); s1 = (s + ACTIONS[a]) % K; nxt[s, a] = s1; s = s1
    assert (nxt >= 0).all(), "the walker did not cover every (site, action)"
    return nxt


def reader(d):
    """B[s] in R^d with E_rho[B B^T] = 1: the lowest d/2 harmonics, or one unit per site for d = K."""
    if d == K: return np.sqrt(K) * np.eye(K)
    phase = np.outer(2 * np.pi * np.arange(K) / K, np.arange(1, d // 2 + 1))
    return np.sqrt(2) * np.concatenate([np.cos(phase), np.sin(phase)], axis=1)


def code(r, B): return (r[:, None] * B).mean(0)


def greedy(F, z): return np.round(F @ z, 10).argmax(1)


def practice(B, z, nxt, sweeps):
    """Bellman sweeps for one code z. Returns the greedy policy after every sweep and the final F[s, a, :]."""
    F, policies = np.zeros((K, 3, B.shape[1])), []
    for _ in range(sweeps): pi = greedy(F, z); F = B[:, None, :] + GAMMA * F[nxt, pi[nxt]]; policies.append(greedy(F, z))
    return policies, F


def site_successor(pi, nxt):
    """(1 - gamma P_pi)^-1 over sites, for the policy pi."""
    P = np.zeros((K, K)); P[np.arange(K), nxt[np.arange(K), pi]] = 1
    return np.linalg.inv(np.eye(K) - GAMMA * P)


def best_returns(r, nxt):
    V = np.zeros(K)
    for _ in range(2000): V = r + GAMMA * V[nxt].max(1)
    return V


def frac_optimal(pi, r, V_best, nxt): return np.isclose(site_successor(pi, nxt) @ r, V_best, rtol=0, atol=1e-8).mean()


def checks(nxt):
    # d = K: F^T B is the successor density M / rho of the policy it defines (the FB condition), for a random code
    B = reader(K); z = np.random.default_rng(1).normal(size=K); (*_, pi), F = practice(B, z, nxt, SWEEPS_FINAL)
    M = np.eye(K)[:, None, :] + GAMMA * site_successor(pi, nxt)[nxt]
    assert np.allclose(F @ B.T, K * M, atol=1e-6), "F^T B is not the successor density"
    # the random walker's successor matrix has the first harmonic as its leading non-constant singular pair
    P = np.zeros((K, K))
    for a in range(3): P[np.arange(K), nxt[:, a]] += 1 / 3
    U = np.linalg.svd(np.linalg.inv(np.eye(K) - GAMMA * P))[0][:, 1:3]; H = reader(2) / np.sqrt(K)
    overlap = np.linalg.norm(H.T @ U) ** 2 / 2
    assert overlap > 1 - 1e-8, overlap
    # steps to the goal: the walker (exact mean hitting time) against the d = 2 learner
    A = np.eye(K) - P; A[0] = 0; A[0, 0] = 1; rhs = np.ones(K); rhs[0] = 0
    r = np.eye(K)[0]; pi = practice(reader(2), code(r, reader(2)), nxt, SWEEPS_FINAL)[0][-1]; steps = []
    for s in range(1, K):
        n = 0
        while s != 0: s = nxt[s, pi[s]]; n += 1; assert n <= K
        steps.append(n)
    print(f"mean steps to a goal: random walker {np.linalg.solve(A, rhs)[1:].mean():.1f}, learner with d = 2 {np.mean(steps):.2f}")
    return dict(walker_steps=float(np.linalg.solve(A, rhs)[1:].mean()), learner_steps=float(np.mean(steps)))


def main():
    nxt = watch(np.random.default_rng(SEED)); numbers = dict(sites=K, gamma=GAMMA, first_sweep_all_optimal={}) | checks(nxt)
    tasks = {"one goal": [np.eye(K)[0]], "nearer of two goals": [np.eye(K)[0] + np.eye(K)[sep] for sep in range(1, K // 2 + 1)]}
    best = {name: [best_returns(r, nxt) for r in rewards] for name, rewards in tasks.items()}
    fig, (ax_sweep, ax_dim) = plt.subplots(1, 2, figsize=plt.figaspect(0.42), layout="constrained")

    sweeps = np.arange(1, K // 2 + 5); r = tasks["one goal"][0]
    for d in (2, 4, 8, 16, K):
        policies = practice(reader(d), code(r, reader(d)), nxt, sweeps[-1])[0]
        curve = [frac_optimal(pi, r, best["one goal"][0], nxt) for pi in policies]
        ax_sweep.plot(sweeps, curve, marker="o", label=f"d = {d}" + (" (one unit per site)" if d == K else ""))
        numbers["first_sweep_all_optimal"][d] = int(next(n for n, c in zip(sweeps, curve) if c == 1)); print(f"one goal, d = {d}: first sweep with every start optimal = {numbers['first_sweep_all_optimal'][d]}; curve {np.round(curve, 3).tolist()}")
    ax_sweep.set(xlabel="Bellman sweeps over the stored transitions", ylabel="starts with the best route to the goal", title="Practice: one goal"); ax_sweep.xaxis.get_major_locator().set_params(integer=True); ax_sweep.legend()

    dims = [*range(2, K, 2), K]
    for name, rewards in tasks.items():
        curve = [np.mean([frac_optimal(practice(reader(d), code(r, reader(d)), nxt, SWEEPS_FINAL)[0][-1], r, V, nxt) for r, V in zip(rewards, best[name])]) for d in tqdm(dims, desc=name)]
        ax_dim.plot(dims, curve, marker="o", label=name); numbers[name] = dict(zip(dims, map(float, curve))); print(name, dict(zip(dims, np.round(curve, 3).tolist())))
    ax_dim.set(xlabel="code dimension d", ylabel="starts with the best policy", title="After practice: what d buys"); ax_dim.legend()
    fig.savefig(OUT, dpi=150); fig.savefig(OUT.with_suffix(".svg")); OUT.with_suffix(".json").write_text(json.dumps(numbers, indent=1)); print(OUT)


if __name__ == "__main__": main()
