# DBM learner: results

7 Dec 2026. Protocol and predictions: `experiments/DBM_LEARNER_PROTOCOL.md`. Runs: `experiments/dbm_learner.py`.
Figures and tables: `experiments/dbm_learner_plot.py` (`summary <json>` prints every number below). Three-level
exploration: `experiments/dbm_learner_deep.py`. Data: `/nfs/gatsbystor/jbauer/generative-learning/results/dbm_learner/`.
Figures: `reports/dbm-learner-flow.png` and `reports/dbm-learner-mix.png` (local receptive fields, cell (0.5, 4));
`reports/dbm-learner-flow-free.png` and `reports/dbm-learner-mix-free.png` (free first layer, cell (0.7, 1)).

## Answer
- Neither kill criterion fired. (b) With nothing given but the layer sizes, Watching with a reader that passes means
  leaves the writer's deep weights at exactly zero in every world where the linear theory says so. (a) Only the
  learner's own current strings work as negatives; a frozen own law or a frozen twin's law makes the learner worse.
- The rule that works is a contrast, not a judgement: the writer ascends the bound on teacher strings and descends it
  on its own strings, read back by the same reader. This is the positive and negative phase of Boltzmann learning on
  a variational bound. No own string is accepted or reinforced. The build with a judge network and a rewarded writer
  (the original proposal) diverged and was replaced before the protocol was fixed.
- In expected updates the contrast with a one-pass reader is as fast as maximum likelihood with the exact posterior,
  and every teacher-only learner with a reader stops short: the means reader at zero deep weights, the sampled reader
  and classic wake-sleep with 24 to 60 % of the deep layer's worth unlearned (local receptive fields, kappa 0.33 to
  0.54).
- With sampled strings the contrast pays about four times the gradient noise. With local receptive fields, in the
  stall cells, an own share between 1/8 and 7/8 is below every teacher-only arm except the exact posterior from 2^13
  strings on. With a free
  first layer the deep layer is worth little and the order depends on the batch size.

## The learner
World: Boltzmann machine x - h1 - h2 with +-1 units; G groups of T tokens, one level-1 unit per group (weight b1),
M2 deep units (Gaussian directions, squared norm s). kappa = 1 - E[m^2]: how unsure a string leaves a level-1 unit.
Writer: table over h2, V2 (h2 -> h1), V1 (h1 -> x). Reader: m1 = tanh(R1 x), m2 = tanh(R2^T m1), one pass.
Bound B(x) <= log p_V(x) with the hidden units filled in by the reader (`means`: level 2 reads the level-1 means;
`sampled`: it reads a sampled level-1 code). Watching: writer and reader ascend B on teacher strings. Practice: the
writer also descends B on its own strings read back by the same reader; the writing state is not used; the reader
learns from teacher strings only.

Linear theory at zero deep weights. Watching: dV2/dt = (C_T - 1) V2 with C_T = E_teacher[m1 m1^T], whose diagonal is
1 - kappa: the reader's uncertainty about the level-1 code is a decay on the layer above, and zero is stable when the
top eigenvalue of C_T - 1 is negative. Practice: dV2/dt = (C_T - C_own) V2, which has zero trace. If the writer's law
is the world's, the two terms cancel for any reader, so the world is a fixed point whatever the reader's bias. It is
not the only one: the rule matches teacher and own strings only in the statistics the reader's code carries.

## Local receptive fields, exact expected updates, sizes (4, 3, 2), 192 worlds (`flow_G4T3M2_local.json`)
Every level-1 unit of the learner sees and writes its own group of tokens, so the reference "no deep layer" is the
tree floor (0.04 to 0.72 nats). Solved = KL below 1 % of the reference after 6,000 updates from the watched state.

| b1, s | kappa | reference, nats | stuck after Watching | own solved | exact solved | sampled reader, KL / reference | classic wake-sleep | reader frozen | frozen own law | practicing twin |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.5, 1 | 0.54 | 0.037 | 16/16 | 16/16 | 16/16 | 0.60 | 0.61 | 0.89 | 10.3 | 0.97 |
| 0.5, 2 | 0.54 | 0.090 | 16/16 | 16/16 | 16/16 | 0.57 | 0.60 | 0.96 | 3.2 | 0.29 |
| 0.5, 4 | 0.54 | 0.174 | 16/16 | 16/16 | 16/16 | 0.55 | 0.60 | 0.88 | 1.4 | 0.30 |
| 0.7, 1 | 0.33 | 0.075 | 9/16 | 16/16 | 16/16 | 0.28 | 0.29 | 0.89 | 44 | 0.73 |
| 0.7, 2 | 0.33 | 0.182 | 4/16 | 16/16 | 16/16 | 0.25 | 0.29 | 0.71 | 89 | 0.49 |
| 0.7, 4 | 0.33 | 0.350 | 2/16 | 16/16 | 16/16 | 0.24 | 0.30 | 0.95 | 60 | 0.66 |
| 1.0, 1 | 0.14 | 0.122 | 0/16 | 16/16 | 16/16 | 0.055 | 0.063 | 0.97 | 166 | 1.13 |
| 1.0, 2 | 0.14 | 0.296 | 0/16 | 16/16 | 16/16 | 0.050 | 0.069 | 0.54 | 76 | 1.02 |
| 1.0, 4 | 0.14 | 0.564 | 0/16 | 16/16 | 16/16 | 0.050 | 0.078 | 0.99 | 40 | 0.83 |
| 1.5, 1 | 0.02 | 0.155 | 0/16 | 16/16 | 16/16 | 0.002 | 0.002 | 0.64 | 32 | 1.40 |
| 1.5, 2 | 0.02 | 0.377 | 0/16 | 16/16 | 16/16 | 0.002 | 0.003 | 1.19 | 12 | 1.64 |
| 1.5, 4 | 0.02 | 0.716 | 0/16 | 16/16 | 16/16 | 0.003 | 0.005 | 0.85 | 6.0 | 0.68 |

(Columns from "sampled reader" on: median KL over the reference at the end.)

- Stuck after Watching: 63/63 worlds with negative curvature, 0/129 with positive. Watching continued: 0/63 leave.
- The 63 stuck worlds: own solves 63/63, median 645 updates to 1 % of the reference (exact posterior: 806); sampled
  reader on teacher strings 0/63, median 0.56 of the reference left; classic wake-sleep 0.60; reader frozen 0.90.
- Negatives from a frozen law (own or twin; the two watched laws coincide here): KL above the watched one in 185/192
  worlds. Negatives from a twin that itself practices on its own strings: solved 7/192, above the watched KL in
  130/192; in the stuck worlds 4/63 solved, 27/63 below half the reference. The twin's law starts equal to the
  learner's and helps until the two part.
- Deep reading of teacher strings (share of the world's deep posterior means explained by the reader's deep code) in
  the stuck worlds: 0.00 after Watching, 0.90 after Practice, 0.96 for the sampled reader.

## Local receptive fields, sampled strings (`mix_G4T3M2_local_means.json`, `mix_G4T3M2_local_refs.json`)
Batches of 128, learning rate 0.05, random start, 12 worlds per cell. Median KL(world || writer) in nats at 2^22
strings (teacher and own strings counted alike):

| arm | (0.5, 4) | (0.7, 1) | (0.7, 2) | (1.5, 1) control |
|---|---|---|---|---|
| means reader, teacher only | 0.146 | 0.053 | 0.080 | 0.0012 |
| means reader, own share 1/8 | 0.0080 | 0.0044 | 0.0058 | 0.0033 |
| means reader, own share 1/4 | 0.0038 | 0.0030 | 0.0030 | 0.0023 |
| means reader, own share 1/2 | 0.0025 | 0.0026 | 0.0029 | 0.0010 |
| means reader, own share 3/4 | 0.0038 | 0.0030 | 0.0032 | 0.0024 |
| means reader, own share 7/8 | 0.0062 | 0.0044 | 0.0057 | 0.0030 |
| sampled reader, teacher only | 0.081 | 0.016 | 0.038 | 0.00045 |
| sampled reader, own share 1/2 | 0.0015 | 0.0023 | 0.0025 | 0.0013 |
| classic wake-sleep, own share 1/2 | 0.088 | 0.016 | 0.041 | 0.0009 |
| exact posterior, teacher only | 0.0005 | 0.0005 | 0.0006 | 0.0003 |
| means reader, half a twin's strings | 4.4 | 4.0 | 4.3 | 2.3 |

In the three stall cells every own share from 1/8 to 7/8 is below both teacher-only arms with a reader, and below
classic wake-sleep, from 2^13 strings on (2^16 in cell (0.5, 4): 0.020 to 0.026 against 0.13 to 0.18). In the control
cell own shares are ahead up to 2^17, behind the sampled reader from 2^18, and level with the means reader at the end.

## Free first layer (`flow_G4T3M2.json`, `flow_G4T3M2_long.json`, `mix_G4T3M2_means.json`, `mix_G4T3M2_refs.json`, `mix_G4T3M2_big.json`)
A free first layer absorbs most of the deep structure: the best one-layer writer is at 0.002 to 0.22 nats where the
tree floor is 0.04 to 0.72.
- Exact updates: stuck after Watching in 63/63 worlds with negative curvature and in 34/129 with positive (16, 15 and
  16 of 16 at kappa 0.33). Own from the watched state below 1 % of the one-layer KL in 16, 14, 16, 16, 15, 15 of 16
  for (0.7, 1), (0.7, 2), (1, 1), (1, 2), (1.5, 1), (1.5, 2); in 2, 10, 11 of 16 at s = 4 and 1, 0, 0 of 16 at
  kappa 0.54. With 40,000 updates: own 12, 8, 9, 12 of 16 for (0.5, 2), (0.7, 4), (1, 4), (1.5, 4), exact posterior
  14, 7, 7, 11. Two of 64 long own runs ended in a bad state (KL 4.5 and 6.6 times the one-layer KL with deep weights
  1.4 and 8 times the world's): the rule is not a gradient flow.
- Half of the gain in the main cell (0.7, 1) is the level-1 bias of the means reader (watched KL 2.1 times the
  one-layer KL), not the deep layer.
- Sampled strings, batches of 128, cell (0.7, 1), 2^22 strings: means reader teacher only 0.021 nats; own shares 3/8
  to 5/8 0.0076 to 0.0087; sampled reader teacher only 0.0027; classic wake-sleep 0.003 to 0.004; exact 0.0017.
  Own shares are ahead of the sampled reader up to 2^15, level at 2^16 and behind from 2^17.
- Batches of 2,048 up to 2^26 strings, cell (0.7, 1): own share 1/2 ends at 0.0005, sampled reader teacher only at
  0.0013, classic wake-sleep 0.0014, exact 0.0001; own share ahead from 2^16 on.

## Larger world, sizes (6, 2, 3), 40 worlds (`flow_G6T2M3_local.json`, `flow_G6T2M3.json`)
- Local receptive fields: stuck after Watching in 21/21 worlds with negative curvature, 0/19 with positive. Own from
  the watched state solves 21/21 of the stuck worlds. In the 19 worlds where Watching had learned part of the deep
  layer (KL 0.15 to 0.6 of the reference), own strings from the watched state end just below where teacher strings
  end (0.13 to 0.5 against 0.17 to 0.52), as do the sampled reader and classic wake-sleep; the exact posterior solves
  them (19/19), and so does Practice from a random start (40/40). Diagnosis (outside
  the protocol): forgetting the watched table over the deep states as well changes nothing
  (`flow_G6T2M3_local_resettable.json`), so the trap is in the first layer. In the watched learner the two weights of
  a group that the deep layer uses are unequal in reader and writer alike, e.g. (0.5, 3.8) where the world has (1, 1):
  the level-1 unit has become a copy of one token. Its code is then certain, the decay is gone, and the means reader
  learns part of the deep layer with a wrong first layer. Own strings do not repair this: the reader's code is blind
  to the second token's ties to other groups, and the contrast only matches what the reader's code carries. Practice
  from a random start keeps the first layer symmetric (weights inspected in two worlds of cell (1, 1)).
- Free first layer: the deep layer is worth 0.001 to 0.05 nats; no arm with a reader, and not the exact posterior,
  gets below 1 % of it in 6,000 updates in the stall cells. Foreign negatives diverge in 40/40.

## Predictions
| | prediction | outcome |
|---|---|---|
| F1, kill (b) | stall in >= 90 % of worlds with negative curvature, none at b1 = 1.5 | holds: 63/63, 0/48 |
| F2 | own below 1 % in >= 90 % of worlds in every cell | fails: holds in 5 of 12 cells (14/16 in a sixth; not at s = 4, not at kappa 0.54 in 6,000 updates; the exact posterior fails in the same cells) |
| F3, kill (a) | frozen own law, frozen twin, practicing twin end above the watched KL in >= 90 % | holds: 192, 192, 190 of 192 |
| F4 | reader frozen ends above 90 % of the one-layer KL | holds in 170/192 |
| F5 | sampled reader and wake-sleep not stuck but above own, more so at larger kappa; sampled + own = own | holds at kappa <= 0.33; at kappa 0.54 nothing has converged in 6,000 updates |
| M1 | some own share beats teacher only for the means reader in stall cells; control: teacher only best at every count | holds in (0.7, 1), marginal in (0.5, 4); control fails up to 2^15 (own shares speed up the first layer), holds from 2^17 |
| M2 | twin's strings above own from 2^14 | holds |
| M3 | sampled reader teacher only ahead early, behind late | fails, reversed at batches of 128 |
| M4 | exact posterior lowest at every count | holds, except level with the sampled reader at the last counts of the control cell |
| L1 | local fields: stall as F1 | holds exactly: 63/63, 0/129 |
| L2 | local fields: own solves >= 14/16 in four cells | holds: 16/16 in all twelve cells |
| L3 | local fields: foreign negatives above the watched KL in >= 90 % | holds for frozen laws (185/192); fails for the practicing twin (130/192) |
| L4 | local fields, sampled strings: own shares below teacher only from 2^17; sampled reader teacher only still lowest | first part holds (from 2^13); second part fails: own shares are 4 to 30 times below it in the stall cells |
| B1 | large batches: own share ends below the sampled reader teacher only | holds: 0.0005 against 0.0013 |

## Three levels (exploration, not in the protocol; `deep_flow_*.json`)
Sizes 3 tokens per group, 4, 3, 2 units; free first layer; 8 worlds in each of three cells. Watching with the means
reader leaves the level-3 weights at exactly zero in 24/24 worlds, also where it learns level 2. A world this small
does not need level 3 (the best writer without it is below 0.001 nats in 20/24 worlds), so nothing follows about a
bottom-up unlock. Watching ends at 0.001 to 0.08 nats; own strings bring the KL below 0.001 nats in 22/24 worlds, the
exact posterior in 20/24.

## Limits
- No verdict. Every own string is demoted; teacher strings push back where own strings are right. Practice is not
  offline: without teacher strings in the loop the rule only unlearns.
- Own against twin is "the negatives must follow the learner's current law". The reader reads every string alike and
  the writing state is not used; a foreign source with the same law on strings would do the same.
- The exact posterior on teacher strings alone is at least as good in every run. What own strings beat is every
  teacher-only learner that reads with a one-pass reader.
- The stall needs the top code correlation below kappa / (1 - kappa): a deep layer that is weak against the reader's
  uncertainty. A free first layer then absorbs most of it.
- Teacher and own strings differ in second-order token statistics at the watched state (correlations between groups);
  this difference is what the rule uses. The README's surface test is not met.
- The reader's update is the gradient of the bound (one step of backpropagation inside the reader). The writer's
  update is a delta rule per layer with the sign of the source.
- The contrast is not a gradient flow: 2 of 64 long runs with a free first layer ended in a bad state. It also
  inherits the reader's blind spots: in the larger world, started from a watched state whose first layer the means
  reader had bent (a level-1 unit copying one token), it stays at that partial state, which the exact posterior leaves.
- The reset of the deep weights after Watching is applied to every learner.
