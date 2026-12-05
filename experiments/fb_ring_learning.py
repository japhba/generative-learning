"""Watch F, B and z being learned: the training rule of Touati & Ollivier 2021 (arXiv 2103.07945; Algorithm 1, eqs. 164-165) with networks on the ring of
fb_ring_toy.py at small d (default 3: one number for the constant mode, which every table of futures has as its leading direction, and two for a
plane), so that the addresses can be drawn. Settings as fb_learned.py (three hidden layers of 256 units, Polyak targets, Adam 1e-3,
batch 128), except the temperature of the Boltzmann policy in the target, which is an argument (0 = greedy argmax).

Starts: "random" (fresh networks) or "alias": B first regressed onto the winding-3 map B(s) = sqrt(2) (cos 3 theta_s, sin 3 theta_s) (d = 3: with a constant 1 in
front), the analogue of the
three-times-wrapped embedding of tex/practice_loop_ring.tex (on 32 sites it is a bijection, so every address is distinct but neighbours lie far apart); F fresh.
--warmup n: for the first n updates only F learns (B frozen), so that the planner is consistent with the starting reader before B may move.

Every --every updates: training loss, the share of (goal, start) pairs whose route is a best one (fb_ring_toy.frac_optimal), the winding number of the
centered B in its leading principal plane, and the share of its centered variance in the first harmonic pair. At log-spaced snapshot steps also, for every goal g with code z_g = squash(B(g)): the greedy policy and
the itinerary F(s, pi(s), z_g) of the chosen action.
Usage: python fb_ring_learning.py --tau 50 --init random --out <dir>
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
from tqdm.auto import tqdm
from fb_learned import BATCH, LAMBDA, LR, POLYAK, POLYAK_EVERY, codes, forward, mlp, squash
from fb_ring_toy import GAMMA, K, best_returns, frac_optimal

NXT = (np.arange(K)[:, None] + np.array([0, -1, 1])) % K; THETA = 2 * np.pi * np.arange(K) / K; A = 3
SNAPSHOTS = [0, 250, 500, 1_000, 1_500, 2_000, 3_000, 4_000, 5_000, 7_500, 10_000, 15_000, 20_000, 30_000, 40_000, 50_000, 60_000, 80_000, 100_000, 125_000, 150_000, 200_000, 250_000, 300_000, 400_000]
HARMONIC = np.stack([np.cos(THETA), np.sin(THETA)], 1) / np.sqrt(K / 2)   # orthonormal columns
BEST = [best_returns(np.eye(K)[g], NXT) for g in range(K)]


def plane(B):
    """Coordinates of the centered addresses in their two leading principal directions, and those directions (d x 2)."""
    Bc = B - B.mean(0); U = np.linalg.svd(Bc, full_matrices=False)[2][:2].T; return Bc @ U, U


def winding(B): P = plane(B)[0]; a = np.angle(P[:, 0] + 1j * P[:, 1]); return int(np.round(np.angle(np.exp(1j * (np.roll(a, -1) - a))).sum() / (2 * np.pi)))


@torch.no_grad()
def look(Fnet, Bnet):
    """Addresses B, codes z_g, greedy policies pi[g, s], itineraries F(s, pi(s), z_g), and the share of (goal, start) pairs on a best route."""
    eye = torch.eye(K); B = Bnet(eye); Z = squash(B); D = B.shape[1]; F = forward(Fnet, eye.repeat(K, 1), Z.repeat_interleave(K, 0), A).view(K, K, A, D)   # F[g, s, a, :]
    pi = torch.einsum("gsad,gd->gsa", F, Z).argmax(2).numpy(); Fpi = F.numpy()[np.arange(K)[:, None], np.arange(K)[None], pi]
    opt = float(np.mean([frac_optimal(pi[g], np.eye(K)[g], BEST[g], NXT) for g in range(K)])); Bc = B.numpy() - B.numpy().mean(0)
    return dict(B=B.numpy(), z=Z.numpy(), pi=pi, F=Fpi), dict(optimal=opt, winding=winding(B.numpy()), first_harmonic=float(np.linalg.norm(HARMONIC.T @ Bc) ** 2 / np.linalg.norm(Bc) ** 2))


def main():
    p = argparse.ArgumentParser(); p.add_argument("--tau", type=float, required=True); p.add_argument("--d", type=int, default=3); p.add_argument("--init", required=True, choices=["random", "alias"]); p.add_argument("--steps", type=int, default=60_000)
    p.add_argument("--every", type=int, default=250); p.add_argument("--seed", type=int, default=0); p.add_argument("--threads", type=int, default=3); p.add_argument("--warmup", type=int, default=0); p.add_argument("--out", type=Path, required=True); a = p.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed); D = a.d; nxt, eye, eye_d = torch.tensor(NXT), torch.eye(K), torch.eye(D)
    Fnet, Bnet, Ft, Bt = mlp(K + D, A * D), mlp(K, D), mlp(K + D, A * D), mlp(K, D)
    if a.init == "alias":
        target = torch.tensor(np.stack([np.ones(K)] * (D - 2) + [np.sqrt(2) * np.cos(3 * THETA), np.sqrt(2) * np.sin(3 * THETA)], 1), dtype=torch.float32); assert D in (2, 3); pre = torch.optim.Adam(Bnet.parameters(), lr=LR)
        for _ in range(2_000): pre.zero_grad(); (Bnet(eye) - target).pow(2).mean().backward(); pre.step()
        assert abs(winding(Bnet(eye).detach().numpy())) == 3
    Ft.load_state_dict(Fnet.state_dict()); Bt.load_state_dict(Bnet.state_dict()); optF, optB = torch.optim.Adam(Fnet.parameters(), lr=LR), torch.optim.Adam(Bnet.parameters(), lr=LR)
    history, snaps, losses, t0 = [], [], [], time.time(); state, m = look(Fnet, Bnet); snaps.append(dict(step=0, **state, **m)); history.append(dict(step=0, loss=float("nan"), **m))
    for step in tqdm(range(1, a.steps + 1), desc=f"tau={a.tau} {a.init}"):
        s, act, z = torch.randint(K, (BATCH,)), torch.randint(A, (BATCH,)), codes(BATCH, D); s1 = nxt[s, act]; B = Bnet(eye)
        with torch.no_grad():
            F1 = forward(Ft, eye[s1], z, A); q = torch.einsum("bad,bd->ba", F1, z); pi = torch.softmax(q / a.tau, 1) if a.tau > 0 else torch.nn.functional.one_hot(q.argmax(1), A).float()
            target = GAMMA * torch.einsum("ba,bad->bd", pi, F1) @ Bt(eye).T
        Fsa = forward(Fnet, eye[s], z, A)[torch.arange(BATCH), act]
        loss = 0.5 * (Fsa @ B.T - target).pow(2).mean() - (Fsa * B[s]).sum(1).mean(); penalty = 0.25 * (B.T @ B / K - eye_d).pow(2).sum()
        optF.zero_grad(); optB.zero_grad(); (loss + LAMBDA * penalty).backward(); optF.step(); losses.append(loss.item())
        if step > a.warmup: optB.step()
        if step % POLYAK_EVERY == 0:
            with torch.no_grad():
                for target_net, net in ((Ft, Fnet), (Bt, Bnet)):
                    for pt, pn in zip(target_net.parameters(), net.parameters()): pt.mul_(POLYAK).add_((1 - POLYAK) * pn)
        if step % a.every == 0 or step in SNAPSHOTS:
            state, m = look(Fnet, Bnet); assert np.isfinite(losses[-1]), "loss diverged"
            if step % a.every == 0: history.append(dict(step=step, loss=float(np.mean(losses[-a.every:])), seconds=time.time() - t0, **m))
            if step in SNAPSHOTS: snaps.append(dict(step=step, **state, **m)); tqdm.write(json.dumps(dict(step=step, **m)), file=sys.stderr)
    a.out.mkdir(parents=True, exist_ok=True); stem = a.out / f"ring_learning_d{D}_tau{a.tau:g}_{a.init}_warmup{a.warmup}_seed{a.seed}"
    stem.with_suffix(".json").write_text(json.dumps(dict(d=D, tau=a.tau, init=a.init, warmup=a.warmup, seed=a.seed, steps=a.steps, gamma=GAMMA, sites=K, history=history)))
    np.savez(stem.with_suffix(".npz"), steps=[sn["step"] for sn in snaps], **{k: np.stack([sn[k] for sn in snaps]) for k in ("B", "z", "pi", "F", "optimal", "winding", "first_harmonic")}); print(stem.with_suffix(".json"))


if __name__ == "__main__": main()
