"""The training algorithm of Touati & Ollivier 2021 (arXiv 2103.07945, Algorithm 1 and Appendix D) on the ring of fb_ring_toy.py and the four-room
maze of fb_maze_toy.py: F and B are networks trained jointly, without reward, on the Bellman loss for successor measures (their eq. 164) plus the
orthonormality penalty on B (eq. 165).

As in the paper: three hidden layers of 256 ReLU units; F reads the one-hot state and the code and returns |A| x d numbers, B reads the one-hot state;
codes z = sqrt(d) u x / |x| with x Gaussian and u Cauchy(0.5), squashed to z / sqrt(1 + |z|^2 / d); Boltzmann policy at temperature 200 in the target;
Polyak target networks (0.95, every 40 updates); Adam, learning rate 1e-3, batch 128.
Differences: transitions come from the uniform walker's table (state and action uniform) instead of a replay buffer; the average over target states and
the penalty use every state instead of a minibatch; gamma = 0.95; evaluation is greedy (the paper: Boltzmann at temperature 1).
The temperature of 200 is on the scale of F^T z, which grows with (number of states) / (1 - gamma): a step toward a goal changes F^T z by about 170 gamma^k in the
paper's maze (k steps from the goal), 140 gamma^k in this maze and 44 gamma^k on the ring, so on the ring the policies trained on are close to uniform.
Every --every updates, for every goal g with code B(g): the paper's policy quality (discounted reward of the policy over that of the best policy,
averaged over starts), the share of starts that end on the goal, and the share of the span of B that lies in the d smoothest modes of the walker.
Usage: python fb_learned.py --world ring|maze --d 16 --out <dir>
"""
import argparse, json, time
from pathlib import Path
import numpy as np, torch
from torch import nn
from tqdm.auto import tqdm
from fb_maze_toy import GAMMA, distances, four_rooms

TAU, POLYAK, POLYAK_EVERY, BATCH, LR, LAMBDA, RING = 200., 0.95, 40, 128, 1e-3, 1., 32


def world(name): return four_rooms()[2] if name == "maze" else (np.arange(RING)[:, None] + np.array([0, -1, 1])) % RING


def mlp(i, o): return nn.Sequential(nn.Linear(i, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, o))


def squash(z): return z / torch.sqrt(1 + z.pow(2).sum(-1, keepdim=True) / z.shape[-1])


def codes(b, d): x = torch.randn(b, d); u = torch.distributions.Cauchy(0., 0.5).sample((b, 1)); return squash(d ** 0.5 * u * x / x.norm(dim=1, keepdim=True))


def forward(net, s_onehot, z, A): return net(torch.cat([s_onehot, z], 1)).view(len(z), A, z.shape[1])


@torch.no_grad()
def evaluate(Fnet, Bnet, nxt, D, smooth):
    n, A = nxt.shape; eye = torch.eye(n); B = Bnet(eye); d = B.shape[1]; Z = squash(B)                         # code of goal g: B(g)
    F = forward(Fnet, eye.repeat(n, 1), Z.repeat_interleave(n, 0), A).view(n, n, A, d)                          # F[g, s, a, :]
    pi = torch.einsum("gsad,gd->gsa", F, Z).argmax(2).numpy(); quality, on_goal = [], []
    for g in range(n):
        P = np.zeros((n, n)); P[np.arange(n), nxt[np.arange(n), pi[g]]] = 1; V = np.linalg.solve(np.eye(n) - GAMMA * P, np.eye(n)[g]); s = np.arange(n)
        for _ in range(3 * n): s = nxt[s, pi[g][s]]
        quality.append((V * (1 - GAMMA) / GAMMA ** D[:, g]).mean()); on_goal.append(((s == g) & (nxt[g, pi[g][g]] == g)).mean())
    span = np.linalg.qr(B.numpy())[0]; return dict(quality=float(np.mean(quality)), on_goal=float(np.mean(on_goal)), span_in_smooth=float(np.linalg.norm(smooth[:, :d].T @ span) ** 2 / d)), B.numpy()


def main():
    p = argparse.ArgumentParser(); p.add_argument("--world", required=True, choices=["ring", "maze"]); p.add_argument("--d", type=int, required=True); p.add_argument("--steps", type=int, default=40_000)
    p.add_argument("--every", type=int, default=2_000); p.add_argument("--seed", type=int, default=0); p.add_argument("--threads", type=int, default=4); p.add_argument("--out", type=Path, required=True); a = p.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed); nxt_np = world(a.world); n, A = nxt_np.shape; d = a.d; nxt, eye, eye_d = torch.tensor(nxt_np), torch.eye(n), torch.eye(d)
    P = np.zeros((n, n)); np.add.at(P, (np.repeat(np.arange(n), A), nxt_np.ravel()), 1 / A); lam, U = np.linalg.eigh(P); smooth = U[:, np.argsort(-lam)]; D = distances(nxt_np)   # smooth[:, 0] is the constant mode
    Fnet, Bnet, Ft, Bt = mlp(n + d, A * d), mlp(n, d), mlp(n + d, A * d), mlp(n, d); Ft.load_state_dict(Fnet.state_dict()); Bt.load_state_dict(Bnet.state_dict())
    opt = torch.optim.Adam([*Fnet.parameters(), *Bnet.parameters()], lr=LR); history, losses, t0 = [], [], time.time()
    for step in tqdm(range(1, a.steps + 1), desc=f"{a.world} d={d}"):
        s, act, z = torch.randint(n, (BATCH,)), torch.randint(A, (BATCH,)), codes(BATCH, d); s1 = nxt[s, act]; B = Bnet(eye)
        with torch.no_grad(): F1 = forward(Ft, eye[s1], z, A); pi = torch.softmax(torch.einsum("bad,bd->ba", F1, z) / TAU, 1); target = GAMMA * torch.einsum("ba,bad->bd", pi, F1) @ Bt(eye).T
        Fsa = forward(Fnet, eye[s], z, A)[torch.arange(BATCH), act]
        loss = 0.5 * (Fsa @ B.T - target).pow(2).mean() - (Fsa * B[s]).sum(1).mean(); penalty = 0.25 * (B.T @ B / n - eye_d).pow(2).sum()
        opt.zero_grad(); (loss + LAMBDA * penalty).backward(); opt.step(); losses.append(loss.item())
        if step % POLYAK_EVERY == 0:
            with torch.no_grad():
                for target_net, net in ((Ft, Fnet), (Bt, Bnet)):
                    for pt, pn in zip(target_net.parameters(), net.parameters()): pt.mul_(POLYAK).add_((1 - POLYAK) * pn)
        if step % a.every == 0:
            metrics, B_np = evaluate(Fnet, Bnet, nxt_np, D, smooth); assert np.isfinite(losses[-1]), "loss diverged"
            history.append(dict(step=step, loss=float(np.mean(losses[-a.every:])), penalty=penalty.item(), seconds=time.time() - t0, **metrics)); tqdm.write(json.dumps(history[-1]))
    a.out.mkdir(parents=True, exist_ok=True); stem = a.out / f"learned_{a.world}_d{d}_seed{a.seed}"
    stem.with_suffix(".json").write_text(json.dumps(dict(world=a.world, d=d, n=n, seed=a.seed, steps=a.steps, gamma=GAMMA, history=history))); np.savez(stem.with_suffix(".npz"), B=B_np, smooth=smooth); print(stem.with_suffix(".json"))


if __name__ == "__main__": main()
