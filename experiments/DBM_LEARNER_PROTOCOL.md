# DBM learner: protocol

Written 7 Dec 2026, 04:10 UK, before the runs below. Script: `experiments/dbm_learner.py`.
Results: `/nfs/gatsbystor/jbauer/generative-learning/results/dbm_learner/`.

## Question
The exact check of 6 Dec (`experiments/dbm_factorized_reader.py`) compared fixed points on a one-parameter family with
the deep direction given. Here the learner has dynamics and nothing is given but the layer sizes. Two outcomes kill the
route:
- (a) a twin's strings work as well as the learner's own as negatives;
- (b) the stall on teacher strings disappears once the deep direction is not given.

## Setup
- World: deep Boltzmann machine x - h1 - h2, +-1 units, no biases. First layer a tree (G groups of T tokens, weight b1),
  deep weights with Gaussian directions and squared norm s per deep unit. kappa = 1 - E[m^2] is how unsure a string
  leaves a level-1 unit. Sizes (G, T, M2) = (4, 3, 2) and (6, 2, 3); 12 tokens, so every law is enumerated.
- Writer: directed, own deep units: a table over h2, V2 (h2 -> h1), V1 (h1 -> x), all free, Gaussian start of size 0.1.
  The world is in the family.
- Reader: deterministic, one pass: m1 = tanh(R1 x), m2 = tanh(R2^T m1).
- Bound B(x) <= log p_V(x) with the reader's code. `means`: level 2 reads the level-1 means. `sampled`: level 2 reads a
  sampled level-1 code (expectation over the code taken exactly).
- Watching: writer and reader ascend B on teacher strings.
- Practice (`+own`): the writer also descends B on negatives, read by the same reader. Negatives: the learner's own
  strings (own law, no writing state), its own law frozen at the watched state (`stale`), a twin's law frozen at its
  watched state (`twin_frozen`), the current law of a twin that practices properly on its own strings (`twin`).
- Other arms: `own_reader_frozen`; `sampled`, `sampled_own`; `ws` (classic wake-sleep: reader trained by sleep with the
  writing state); `exact` (maximum likelihood); one-layer writer with exact posterior (the reference for "no deep layer").
- `flow`: exact expected updates, learning rate 0.2. Watching for 4,000 updates from a random start, deep weights then
  reset to noise of size 1e-3, arms for 6,000 updates. 16 worlds per cell (12 for the larger size).
- `mix`: batches of 32 sampled strings from a random start, a fraction f = 0, 1/8, ..., 7/8 of each batch the learner's
  own, the rest fresh teacher strings; total count up to 2^20; score = population KL at fixed total count.

## Seen before this protocol was fixed
One world, (4, 3, 2), b1 = 0.7, s = 1 (kappa 0.33), exact updates: watching with the means reader ends with deep
weights at zero (KL 0.0152, best one-layer writer 0.0076); `own` reaches KL 0; `stale`, `twin_frozen`, `twin` diverge;
`own_reader_frozen` stays at the one-layer value; `sampled` ends at 0.0011; `exact` reaches 0. A first build with a
separate judge network (its own deep weights, contrast on those only) and a writer trained by reward diverged; the
rule above replaced it. So F1 to F5 below are tests of whether that one world generalizes; the mix predictions are new.

## Predictions
- F1 (stall, kill b). Watching with the means reader ends with |V2| < 1e-3 in at least 90 % of the worlds whose
  curvature at zero, the top eigenvalue of C_m - 1, is negative, and in no world at b1 = 1.5.
- F2. `own` from the watched state ends below 1 % of the one-layer KL in at least 90 % of worlds in every cell.
- F3 (kill a). `stale`, `twin_frozen` and `twin` end above the watched state's KL in at least 90 % of worlds.
- F4. `own_reader_frozen` ends above 90 % of the one-layer KL.
- F5. `sampled` and `ws` are not stuck but end above `own`, by more at larger kappa; `sampled_own` ends where `own` does.
- M1. In cells where F1 holds, some own fraction f > 0 is below f = 0 at equal total count for the means reader from
  some count on, and f = 0 stays at or above the one-layer KL. At b1 = 1.5 (control) f = 0 is best at every count.
- M2. `twin` at f = 1/2 is above own at f = 1/2 from 2^14 strings on.
- M3 (unsure). The sampled reader at f = 0 is ahead of the means reader with own strings at small counts and behind at
  large counts in the cells with kappa >= 0.46.
- M4. `exact` at f = 0 is the lowest curve at every count.

## Known limit before running
The stall needs the deep layer's top code correlation below kappa / (1 - kappa), so in the stall regime the deep layer
is worth little: below about 0.2 nats against the tree first layer, and less against a free first layer.

## Changes to the setup while running (7 Dec, before the mix runs)
- mix: batches of 128 at learning rate 0.05 and totals up to 2^22 (batches of 32 at 0.2 were too noisy for the
  contrast: own shares ended above teacher only in a first test), 12 worlds, cells (0.5, 4), (0.7, 1), (1.5, 1).
- flow: the reset of the deep weights to noise of size 1e-3 after Watching is applied to every learner, also where
  Watching had learned the deep layer; those learners relearn it in every arm.

## Further runs (added 7 Dec 05:05 UK, after the results of all runs above, before any result of these)
- Local receptive fields (`--local`): every level-1 unit of the learner sees and writes only its own group of tokens
  (weights free). The first layer can then not absorb deep structure, so the reference "no deep layer" is the tree
  floor, several times the free one-layer writer's KL. Same cells and arms as above, flow at both sizes and mix.
  - L1. Stall after Watching in at least 90 % of worlds with negative curvature, none at b1 = 1.5 (as F1).
  - L2. `own` ends below 1 % of the reference in at least 14 of 16 worlds in the cells (0.7, 1), (0.7, 2), (1, 1), (1, 2).
  - L3. Foreign negatives end above the watched KL in at least 90 % of worlds (as F3).
  - L4. mix, cells (0.7, 1) and (0.7, 2): own shares 3/8 to 5/8 are below teacher only for the means reader from 2^17
    strings on; the sampled reader on teacher strings only is still the lowest arm other than `exact` at 2^22.
- Large batches (`_big`): cell (0.7, 1), free first layer, batches of 2,048 at learning rate 0.05, total 2^26 strings.
  - B1 (unsure, the margin is small). At 2^26 the means reader with half own strings ends below the sampled reader on
    teacher strings only: its noise floor falls with the batch size, the sampled reader's bias (0.13 of the one-layer
    KL in the flow) does not.
