# Judged wake-sleep on a noisy Z_3 tree: protocol

Written 11 Dec 2026, 03:05 UK. Script: `experiments/judged_wake_sleep.py`.
Results: `/nfs/gatsbystor/jbauer/generative-learning/results/judged_wake_sleep/`.

## Question
Does a plain Helmholtz machine (deep directed writer, one-pass reader with a sampled state per group) meet the README
when Watching is classic wake-sleep and Practice is a verdict on own strings read back? The theory below says where it
can and where it cannot. Outcomes that kill the route:
- (a) classic wake-sleep on fresh teacher strings does not stop at the fixed point derived below;
- (b) Practice from that fixed point does not move the writer toward the world;
- (c) from a blank start nothing of this is reachable.

## Setup
- World: Z_3 tree, depth D = 3, 27 tokens. A group at level l = 1..D has a state k = (a, s); its three children are
  meant to show the letters (a, a - s, a + s). Tokens show their letter with fidelity a_0 = 0.925; a child group shows
  the meant letter as its class s with fidelity a_l = 0.95 (soft rules, so overshoot costs). Singles and pairs are
  uniform at every level; a rule shows only in triples.
- Learner: the same tree of groups (9 states each, wiring given). Writer tables V (softmax rows), reader per group
  q(k | children) = softmax(b + sum_c U[k, c, h_c]), one pass, bottom-up, one sampled state per group. Start: Gaussian
  noise of size 0.3 on every logit.
- Watching = classic wake-sleep (Hinton et al. 1995): wake on a teacher string read into sampled states; sleep on an
  own sample, every reader toward the state that wrote, from the written children. During Watching the judge counts
  how often every triple of children's codes occurs when teacher strings are read (teacher shares) and when own
  samples are read back (own shares); level 1 counts token triples.
- Practice: an own sample is written and its tokens read back. For every group the verdict is r = teacher share /
  own share of the pattern its children show. `practice`: the writer moves with weight r - 1 at the state that wrote;
  reader and teacher shares frozen (strictly offline), then Sleep alone. `flywheel`: the same with Sleep on the same
  samples and the stored teacher strings (the last 131,072 of Watching) read again to refresh the teacher shares.
  `readcredit`: weight r - 1 at the states the reader assigns (no writing state), reader frozen. `twin`: strings of a
  twin (other seed, same Watching) frozen at its checkpoint, credit by reading, r against the twin's shares.
  `twin_live`: the same with a twin that practices on its own strings meanwhile. `sleep`: own samples, no verdict.
  `teacher`: classic wake-sleep goes on with fresh teacher strings. `exact`: fresh teacher strings, exact posterior
  (sum-product), the stronger baseline. `relapse`: `flywheel` for half the budget, then `teacher`.
- Batches of 512, learning rate 3 on batch means, share counters with rate 0.02. Population loss = KL(world || writer)
  on 16,384 test strings (exact likelihoods by the upward pass).

## Theory (no free parameter)
- Classic wake-sleep treats read codes as data. At its fixed point the writer of level l is the world's rule seen
  through the reading channel of the level below: fidelity b_l = a_{l-1} lambda_{l-1}, with lambda_l = F(b_l) the
  fidelity of the class a posterior sample reads from three children of fidelity b_l, and lambda_0 = 1 (tokens are
  seen without doubt). The rule of level l is written at lambda_{l-1}^3 of its strength. Here lambda = (0.850,
  0.622, 0.259), strength written = (1, 0.615, 0.240), valid triples (0.861, 0.685, 0.471) against the world's
  (0.861, 0.905, 0.905), loss 0.513 nats. Level 1 is exact, so one latent level shows nothing.
- The reader at that fixed point is the exact posterior of a group given the read codes of its children.
- Practice with credit at the writing state is stochastic gradient descent on KL(teacher shares || own shares) of
  every group; the reader's bias is in both shares and cancels. With the levels below right, the world is a fixed
  point. Credit at the read states gives instead (wake step as stored in the teacher shares) minus (wake step on own
  strings): the same in expectation for any source with the same law of strings, so a twin with the same law does as
  well, and a frozen twin's strings push by a constant amount: no fixed point.
- A reader that takes over the world's fidelities in Sleep is sharper than calibrated: predicted fidelity of the
  class read from teacher strings (0.850, 0.651, 0.381), log score of the true class (-0.178, -0.498, -1.069)
  against (-0.178, -0.457, -0.854) before.

## Seen before this protocol was fixed
- One seed from the predicted fixed point (scratch script, not the driver): classic wake-sleep stays at loss 0.55,
  valid (0.86, 0.69, 0.46), read (0.85, 0.62, 0.25); `practice` 0.045 at 3.1M own strings; `flywheel` 0.055 at
  1.5M with read (0.85, 0.65, 0.38); `readcredit` 0.043 at 1.5M; `twin` 45; `exact` 0.011.
- Watching from a blank start, 8 seeds, 10.24M teacher strings: loss 0.75 to 0.99, valid1 0.85 to 0.86, valid2
  0.60 to 0.66, valid3 at chance in every seed. Six earlier runs at learning rates 1 and 3 looked the same.
- No arm from a blank-start checkpoint, no `twin_live`, no `relapse`, no mix run.

## Predictions
Run F: start at the predicted fixed point plus logit noise 0.05, 512,000 teacher strings of classic wake-sleep,
then arms for 2,048,000 strings. 32 seeds.
- F1. `teacher` ends with valid2 within 0.02 of 0.685, valid3 within 0.03 of 0.471, read within 0.02 of (0.850,
  0.622, 0.259), loss between 0.45 and 0.60, in every seed.
- F2. `practice` ends below 0.1 nats in at least 90 % of seeds; `sleep` ends within 0.03 of its start.
- F3. `twin` ends above its start in at least 90 % of seeds.
- F4 (new). `twin_live` and `readcredit` are within a factor 1.5 of each other in median loss at every count.
- F5. `readcredit` and `practice` are within a factor 1.5 in median loss at the end.
- F6. `exact` is the lowest median at every count.
- F7. `flywheel` and `practice` followed by Sleep end with read2 = 0.651 +- 0.02, read3 = 0.381 +- 0.03, log score
  (-0.498, -1.069) +- 0.04; `flywheel` within a factor 1.3 of `practice` in loss.
- F8 (new). `relapse`: after the switch to classic wake-sleep the loss rises again, above 0.4 at the end.

Run S: blank start, Watching for 10,240,000 teacher strings (as many dreams), arms for 3,072,000 strings
(`teacher` four times as long). 32 seeds.
- S1. At the checkpoint level 3 is at chance (valid3 < 0.40) in every seed.
- S2. `teacher` stays above 0.51 nats in every seed, valid2 below 0.72.
- S3. `practice`: valid2 above 0.85 at the end in at least 90 % of seeds, and below `teacher` in median loss from
  512,000 strings on. Unsure: valid3 above 0.6 in at least half the seeds.
- S4. `readcredit`: valid2 above 0.85, valid3 below 0.40 in at least 90 % of seeds (the reader does not read level
  3, so credit at read states has no direction there; the writing state is what a frontier level needs).
- S5. `flywheel` is at or above `practice` in valid3; where it reaches valid3 > 0.8, read3 ends above 0.2.
- S6. `twin` ends above its start in at least 90 % of seeds; `twin_live` ends with valid3 below 0.40.
- S7. `exact` is the lowest median from 512,000 strings on; `sleep` does not change the loss.

Run M: blank start, a share f of every batch of 1,024 own samples (Sleep; with `judged` also the verdict and the
three-factor step), the rest teacher strings (wake), f = 1/8, 1/4, 1/2, 3/4, 7/8, 16,384,000 samples in total,
16 seeds.
- M1. `judged` is at or below the classic learner in median loss at every f from 2M samples on, and ends below 0.3
  nats for some f while the classic learner ends above 0.5 for every f.
- M2 (unsure). The best f of `judged` at the end is 1/2 or 3/4.

## Known limits before running
- The verdict is a ratio of frequencies in the reader's codes: indirect inference (Gouriéroux, Monfort & Renault
  1993; Smith 1993) with the reader as the auxiliary model. It is not a new learning principle.
- `exact` should win everywhere: with exact credit a teacher string is worth at least as much as an own one.
- With credit at the read states, own strings and a live twin's strings should do the same.
- At levels the reader already reads, recognition can only sharpen (better accuracy, worse log score).
- Wiring is given; groups are softmax units, not a generic network.

## Changes after the pilots (11 Dec, 03:50 UK; 8 seeds per pilot, before any main run)
Seen in the pilots:
- From the predicted fixed point (no homeostasis yet): F1, F2, F3, F5, F6, F7 and F8 held in all 8 seeds (`teacher` 0.56,
  `practice` 0.048, `readcredit` 0.042, `flywheel` 0.051 with read (0.85, 0.65, 0.38), `exact` 0.015, `relapse` back at
  0.55). F4 failed: `twin_live` diverged like the frozen twin (loss 35). A twin that practices by the learner's own rule
  (`twin_shadow`, added after seeing this) diverged as well. Reason found afterwards: the step on a foreign string does
  not depend on the learner's own writer, so sampling noise and the error of the stored teacher shares add up with
  nothing to pull back; on own strings the own shares follow the writer and close the loop.
- From a blank start without homeostasis every learner was stuck: `teacher` for 12.3M more strings (0.82 to 0.86),
  `exact` (valid2 0.83, level 3 at chance in 7 of 8 seeds), and `practice` raised the median loss (0.82 to 0.91).
  Diagnosis from the tables: dead states. The root prior had collapsed onto one state in 8 of 8 seeds, and most level-2
  groups wrote 6 to 8 of their 9 codewords. Before a level differentiates, how often its states are used is tied to
  nothing (wake sets it to the read frequencies, Sleep sets the read frequencies to it) and drifts to a corner.

Changes:
- Homeostasis of the writer in every arm (`--homeo 0.5`): every state of a child group is used equally often, averaged
  over the states of its parent (a bias per child state, moved against the log of its use after every writer update);
  the root prior is uniform and not learned. It is silent at the world and at the predicted fixed point.
  First check, 2 seeds from a blank start: classic wake-sleep reaches valid (0.86, 0.69, 0.47), read (0.85, 0.62, 0.27),
  loss 0.56 to 0.59 by 7M teacher strings, level 2 by 2.5M, level 3 from 3.5M on.
- Run S is split. S-late: Watching for 10,240,000 teacher strings, all arms for 3,072,000. S-early: Watching for
  2,560,000 teacher strings (level 2 formed, level 3 not), arms `teacher`, `sleep`, `practice`, `flywheel`,
  `readcredit`, `exact` for 6,144,000.
- Run M: whole batches of one source; of every 8 batches 8 f are own (Sleep, and for `judged` the verdict), the rest
  teacher strings; f = 1/8 ... 7/8; 12,288,000 samples; 12 seeds. Seen in 2 seeds at f = 1/2 with every dream judged:
  the judged learner ends at 0.45 to 0.50, between classic wake-sleep (0.56 to 0.59) and the world, because the wake
  step keeps pulling back.

Predictions for the main runs (written now):
- F1 to F8 as above with homeostasis on, F4 replaced by: `twin`, `twin_live` and `twin_shadow` all end above their
  start in at least 90 % of seeds, and none is below `readcredit` in median loss at any count after 20,000 strings.
- L1 (S-late). Watching ends with loss between 0.45 and 0.70 and valid2 within 0.03 of 0.685 in at least 75 % of seeds.
- L2 (S-late). `practice` ends below 0.15 nats in at least 75 % of seeds, `teacher` above 0.45 in every seed, `relapse`
  above 0.4, the three twins above their start in at least 90 % of seeds.
- E1 (S-early). At the checkpoint level 3 is at chance (valid3 < 0.40) in at least 75 % of seeds.
- E2 (S-early, unsure). `practice` and `flywheel` bring valid3 above 0.6 in at least half the seeds; `readcredit`
  leaves valid3 below 0.40 in at least 75 % of the seeds that started at chance.
- E3 (S-early). `teacher` ends with valid3 within 0.05 of 0.47 in at least half the seeds and loss above 0.5 in every
  seed; `practice` is below `teacher` in median loss at equal count of phase-2 samples from 1M on.
- M1'. `judged` is at or below the classic learner in median loss at every f from 2M samples on; the classic learner
  ends above 0.5 for every f. Unsure: `judged` at f = 7/8 ends lowest and below 0.3.

## Additions after the main runs (11 Dec, 04:46 UK)
Runs F, S (watch, late, early) and M had finished and had been read when the following was added. None of it was
registered before those results were seen.
- Stand-in arms, in the S-late run from its start (added before S-late ran, after the pilots, not registered): `twin_iw`
  and `own_iw` weight a string by r instead of r - 1 with credit where it is read. In expectation that is a wake step
  on teacher strings replayed from the stored shares, so both should stay at the fixed point of classic wake-sleep.
- `surface`: for every S-late checkpoint, the squared distance between the frequencies of 200,000 own samples and of
  200,000 teacher strings, over the same distance between two sets of teacher strings, for single tokens, token pairs
  and the triples of classes read at levels 1 and 2.
- Why `practice` stops at 0.21 to 0.23 from a blank start (L2 failed) while it reaches 0.07 from the placed start:
  looked up in the checkpoints. With the tables of one level replaced by the world's (in the learner's labels), level 1
  carries 0.14 to 0.16 of the 0.19 to 0.22 nats that remain (3 seeds). The 54 rows of a level-1 group are fitted to the
  law of its own token triple (26 numbers), so 28 directions are free; along them the rows drift with the noise of the
  updates (variance of the row fidelity 0.0006, 0.0012, 0.0017 after 2.56M, 10.24M, 20.48M teacher strings, 8 seeds
  each; the token-triple law of every group stays within 0.0005 nats of the world's). Read-outs added to every score:
  `fix1..3` (loss with one level replaced by the world's table), `rowsd1` (spread of the fidelity of the token rows).
  Reruns with these read-outs: S-late (same seeds and streams, file `S_arms_r`), Watching to 20.48M (`Sr_watch`).
- Pilot, 8 seeds, S-late checkpoints (`--down 1`): the verdict of a group also credits the writing of every group below
  it (still the gradient of the same KL). Expected: the level-2 and level-3 verdicts pin the token rows. Seen: they do
  not (`rowsd1` 0.035 to 0.040, `fix1` gain unchanged); the loss ends higher (0.29 against 0.23), and with credit where
  read it rises again to 0.43. Reason, after the fact: the level above absorbs the mismatch in the reader's code, so
  nothing is left to push the token rows. Not pursued; the flag stays in the script, default off.
- Probe arms (new, registered now, one seed seen for 205,000 probe strings: `twin_probe` 0.30, `teacher_probe` 0.28,
  `rand_probe` 0.37, `readcredit` 0.27 from 0.57). A string of another source is read; the verdict of the pattern it
  shows is teacher share over the learner's own share (own samples are read back each batch only to keep the own
  shares current, no step on them); weight r - 1, credit where the probe is read. `twin_probe`: the frozen twin's
  strings; `teacher_probe`: fresh teacher strings; `rand_probe`: uniformly random tokens. In expectation the step is
  sum_pattern s (t - o) / o times the wake step of the pattern, which vanishes at o = t for any probe law s.
  - P1 (S-late, 32 seeds, 3,072,000 probe strings and as many own samples). The lowest median loss of `twin_probe`
    and of `teacher_probe` is below 0.30; `rand_probe` is above both at the end. Unsure: `rand_probe` below 0.45.
  - P2 (S-early, 6,144,000 probe strings). No probe arm brings valid3 above 0.6 in more than a quarter of the seeds
    (credit where read has no direction at a level the reader does not read); `practice` did in 32 of 32.
  - P3. Per probe string, no probe arm is more than 10 % below `readcredit` in median loss at any count from 100,000
    strings on.

## A control for the reader and for the stall: a sharpened code (11 Dec, 05:32 UK)

Found while checking the reader claim, before any of the runs below.

- Seen (evaluation only, no training, 32 S-late checkpoints, script in the session scratchpad): the reader after
  Watching alone, with its logits multiplied by (1, 1.56, 2.43) at the three levels (the factors that turn a reader
  calibrated for the fidelity at the stall into one that assumes the world's fidelity), reads teacher strings with
  fidelity 0.652 and 0.379 at levels 2 and 3 and information 0.134 nats at level 3. After Practice and Sleep the
  measured values were 0.647 to 0.650, 0.374 to 0.379 and 0.131 to 0.134. So where a level is already read, the
  reader's gain after Practice is a sharpening that a factor on the logits gives without any own sample. Taking the
  most probable state (factor 50) reads slightly better still (0.661, 0.395). At the frontier checkpoint the factor
  does not make level 3 readable (0.02 to 0.05; Practice and Sleep: 0.37).
- Theory (new function `sharp_theory`): if the reader hands up a state drawn from its posterior raised to a power, the
  posterior-sample lemma no longer holds, and the table of a level settles where it equals the law of the read children
  given the read state. For the factor 2 above level 1: written fidelity (0.925, 0.842, 0.743), rule strengths
  (1, 0.70, 0.48) of the world's instead of (1, 0.61, 0.24), reading fidelity (0.850, 0.652, 0.384), loss 0.327
  instead of 0.512. Factor 16 at every level: strengths (1.02, 0.71, 0.49), loss 0.314. Six levels, factor 2:
  (1, 0.70, 0.48, 0.36, 0.33, 0.33): hard assignments write a rule of a third of the world's strength at any depth,
  also where nothing is read. So the size of the stall depends on the code that is handed up, and a sharpened code
  is a competitor to Practice that needs no judge.
- New option `--sharp f1 f2 f3`: the reader's logits are multiplied by `f_l` whenever it reads (wake, judge, read-back
  of own samples). Sleep trains the unscaled logits. In `arms` the judge's shares are recomputed under the sharpened
  reader from the stored strings before the arm starts.
- Runs: (i) from the S-late checkpoints (32 seeds, 3,072,000 further samples per kind, as before), `--sharp 1 2 2`,
  arms `teacher`, `practice`, `flywheel`, `relapse`, file suffix `_sharp`; `--sharp 16 16 16`, arm `teacher`, suffix
  `_hard`. (ii) From a blank start, `--sharp 1 2 2`, tag `H`: Watching for 10,240,000 teacher strings, then the arms
  `teacher`, `practice`, `flywheel`, `relapse`, `exact`.
- Predictions.
  - H1 (S-late, `teacher`, factor 2 above level 1). The median loss falls from 0.58 to between 0.35 and 0.45 (theory
    0.327 plus the excess of the token rows, 0.01 to 0.08); strengths at levels 2 and 3 end at 0.70 and 0.48, each
    within 0.04; reading fidelity 0.652 and 0.384, each within 0.02; `fix1` between 0.32 and 0.38.
  - H2 (S-late, `teacher`, factor 16 everywhere). Strengths 0.71 and 0.49 within 0.05; loss within 0.04 of H1's.
  - H3 (S-late, `flywheel` and `practice`, factor 2). Lowest median loss at or below 0.23 and at least 0.1 below
    H1's end value; strengths at the end above 0.85 at both levels.
  - H4 (S-late, `relapse`, factor 2). After Practice, Watching returns the loss to H1's end value within 0.04.
  - H5 (blank start, factor 2). The loss passes the same plateaus and ends within 0.06 of H1's end value in at least
    28 of 32 seeds. Unsure: whether sharpening from the start costs some seeds a state.
- Added 05:51 UK, after the runs: the evaluation above is now the command `temper`, and the inspection of the tables
  that explains the outcome is `judged_wake_sleep_rows.py`. Outcome in the results file: H1, H2 and H5 failed (the
  symmetric fixed point of `sharp_theory` is unstable; a sharpened code moves the stall little, and from a blank start
  it keeps every seed at the first level); H3 and H4 held.

## One number per sample (11 Dec, 05:57 UK)

The README asks for a verdict that is a single number per sample. The Practice of this protocol gives one number per
group and uses the wiring that reader and writer share. New arms, registered before any run of them:
- `scalar`: R = product of the 13 group verdicts of the sample (capped at 20), weight R - 1 at every state that wrote.
  `scalar_fly`: the same with Sleep and the stored strings re-read, as `flywheel`.
- Theory. The world is a fixed point (all verdicts are 1 there). To first order in the verdicts, R - 1 is the sum of
  r_g - 1 over groups, and the expected step is the gradient of the sum of all KL(t_g || o_g) with respect to every
  table: the group's own term (as before), the terms of the groups above it (the `--down` pilot, which ended at 0.25 to
  0.29), and zero-mean noise from the other groups. At the fixed point of classic wake-sleep the variance of R is about
  0.3 (chi-square distances of 0.07 per level-2 group and 0.05 at the root).
- S1 (S-late, 32 seeds, 3,072,000 own samples). The lowest median loss of `scalar` is below 0.35 and not below that of
  `practice` (0.213); expected 0.25 to 0.32.
- S2 (S-early, 6,144,000 own samples). `scalar` brings valid3 above 0.6 in at least half of the seeds, later than
  `practice` (which crossed 0.6 after 2.55M). Unsure about the delay.

## Two checks on the reader (11 Dec, 06:16 UK)

Written after the scalar runs were read and before these two.

**The reader after Practice, with its most probable state.** The note claims that where a level is read already, the reader after Practice
ranks the states as the reader after Watching does and only draws more sharply. `temper` tested one half (the Watching reader with a factor on
its logits). The other half: read teacher strings with the most probable state at every level (logits x 50) in the readers after Practice.
Option `--argmax_end 1` adds two rows per arm at its end (`<arm>|drawn`, `<arm>|most probable`). Run: S-late, arms `flywheel`, `practice`
(followed by Sleep alone), `teacher`, `sleep`, 32 seeds, 1,388,032 samples (where the loss of Practice is lowest), suffix `_argmax`.

- A1. With the most probable state, the fidelity of the level-3 class is the same after Practice with Sleep, after Practice then Sleep, after
  more Watching and after Sleep only: every median within 0.02 of the 0.395 that `temper` gave for the Watching reader. With a drawn state the
  values are as before (0.37 to 0.38 after Practice, 0.26 otherwise). If the readers after Practice came out above 0.42, they would rank the
  states better and the claim would be wrong.

**The reader that follows, with fewer stored strings re-read.** `flywheel` re-reads one stored teacher string per own sample to keep the
judge's teacher shares current, which a count of all strings read would charge. Arm `flywheel_thin` re-reads one batch of stored strings for
every eight batches of own samples (same rate per batch, so the teacher shares follow the reader eight times more slowly). Run: S-early,
32 seeds, 6,144,000 own samples, suffix `_early_thin`.

- T1. The median share of valid level-3 triples crosses 0.6 before 2.27 million own samples, i.e. counted in strings read (own samples plus
  re-read stored strings, a factor 1.125) before the 2.55 million of Practice with the reader frozen. Expected 2.0 to 2.1 million (`flywheel`:
  1.97 million). Risk: the teacher shares lag behind the reader and bias the verdict.

## The cure from the literature: several readings per teacher string (11 Dec, 07:00 UK)

Reweighted wake-sleep (Bornschein and Bengio 2015) is the standard answer to a reader that biases the writer, and it uses teacher strings
only. It has to be on the table next to Practice. Arms, registered before any run of them (a unit check and a timing of 20 steps were run):
- `rwsP`, P = 4, 16, 64: every fresh teacher string is read P times by the same one-pass reader; each reading gets the weight
  p_W(x, z) / q_R(z | x), normalised over the P readings of the string; the writer takes the weighted wake step. The reader learns by
  Sleep as before. P = 1 is classic wake-sleep, P to infinity the exact posterior.
- `rwswwP`: the same, and the reader learns from the same weighted readings of teacher strings instead of Sleep (their wake-phase update of
  the reader): no own sample at all. This is the README's baseline of 15 Nov (a teacher-only reader).
- What the weight is here. With a reader that inverts the writer group by group, p_W(x, z) / q_R(z | x) is the product over groups of the
  writer's own marginal probability of the pattern the group's children were read into. A reading whose codes form valid triples under the
  writer's current rules counts more (by up to 4.4 per level-2 group and 1.8 at the root at the fixed point of classic wake-sleep). So the
  weight can only sharpen a rule the writer already writes in part. At the S-late checkpoint 3.1 of 4 and 10.5 of 16 readings are effective.
- Runs: S-late, all six arms, 32 seeds, 3,072,000 teacher strings (suffix `_rws`); S-early, `rws16`, 6,144,000 (suffix `_early_rws`).
- R1 (S-late). The loss at the end is ordered classic wake-sleep (0.58) > P = 4 > P = 16 > P = 64 > exact posterior (0.011). Expected:
  0.30 to 0.45, 0.15 to 0.30, 0.05 to 0.15. `rwswwP` within 0.05 of `rwsP`. If P = 4 ends at or below the 0.21 of Practice, a standard
  method on teacher strings alone, with four readings per string and one global weight per reading, does what Practice does, and the note
  has to say so. Counted in strings read, P = 4 uses four per teacher string.
- R2 (S-early, `rws16`). Level 3 is unwritten there, the weight carries nothing about it, and the level opens no faster than under classic
  wake-sleep: valid3 crosses 0.4 after at least 0.7 million teacher strings (`teacher`: 1.4 million). Once it is written in part the weight
  sharpens it, and valid3 ends above the 0.47 of classic wake-sleep.

## Offline without own samples: the stored strings read several times (11 Dec, 07:44 UK)

Registered after the first rows of R1 were in (13 of 32 seeds: `rws16` on fresh strings ends at 0.04, `rws4` at 0.20) and before any run of
the new arms (a unit check of 300 steps on one seed was run). `rws16` on fresh strings is not offline. But "Practice with Sleep" already keeps
the last 131,072 teacher strings of Watching, and a learner that keeps them can read them again several times:
- `rwsst16`: as `rws16`, but every string is drawn from the stored set, no fresh string. The reader learns by Sleep on own samples.
- `rwsstww16`: the same, and the reader learns from the same weighted readings: no fresh string and no own sample.
- Run: S-late, 32 seeds, 1,536,000 stored strings read (suffix `_rwsst`). Rows carry a new count `S` (stored strings read again).
- R3. Both arms end below 0.07 nats (the 0.21 of Practice is far above), within 0.02 of each other, and the median does not rise in the
  second half (end at most 0.01 above the value at half time). Reason: the finite set costs about (free parameters of the writer) / (2 N),
  roughly 1,400 / 262,144 = 0.005 nats. If this holds, offline improvement past the stall needs no own sample in a learner that keeps its
  strings and may read each several times; what is left for Practice is that it needs only the judge's tables, and fewer readings.

## Practice after Watching with four readings (11 Dec, 07:59 UK)

Registered after R3 was in (both stored-strings arms end at 0.049, 31 of 32 seeds below 0.07: R3 held) and with 20 of 32 seeds of `rws4`
(deep rules end at 81 % and 61 % of the world's strength, loss 0.20). A smoke run of two seeds and 204,800 samples was looked at (loss 0.34
after the four-reading half, 0.26 after the Practice half). Question: is Practice tied to the learner that reads a string once, or does it
lift any learner whose number of readings is bounded?
- Arm `rws4_practice`: from the S-late checkpoint, `rws4` for 1,536,000 fresh teacher strings, then the judge's two tables are counted
  again under the reader of that moment (stored strings and own samples, no learning), then `practice` (reader and teacher table frozen)
  for 1,536,000 own samples. 32 seeds, suffix `_rws4prac`.
- R4. At the end the deep rules are at or above 90 % and 85 % of the world's strength (at the switch about 80 % and 60 %), and the loss is
  between 0.07 and 0.15: below `rws4` that goes on (0.21 at the same number of samples) and below Practice after classic Watching (0.21),
  because four readings have already taken out most of the drift of the token rows. If the loss does not fall below 0.19, Practice adds
  nothing to a learner with four readings, and the note has to say that its gain is tied to the single reading.

## Practice after Watching with sixteen readings (11 Dec, 08:07 UK)

Registered after R4 was in (it held: after four-reading Watching, Practice takes the loss from 0.22 to 0.09, lowest 0.083, and the deep rules
from 80 % and 61 % to 99 % and 91 %; 31 of 32 seeds in the predicted range) and before any run of the new arm beyond a smoke run of one seed
and 204,800 samples. Question: does Practice still add to a learner that reads every teacher string sixteen times, or is it then of no use?
- Arm `rws16_practice`: from the S-late checkpoint, `rws16` for 1,024,000 fresh teacher strings (loss 0.04 by then), the judge's tables
  counted again, then `practice` for 1,024,000 own samples. 32 seeds, suffix `_rws16prac`.
- R5. I expect two effects of about equal size. Practice raises the deep rules further (from 93 % and 88 % to at least 96 % and 89 %), which
  is worth about 0.02 nats; and its verdict does not see the rows, which drift under its noise. Prediction: the loss at the end of the
  Practice half is within 0.015 of the loss at the switch (between 0.025 and 0.055). Below 0.025: Practice adds even to sixteen readings.
  Above 0.055: Practice harms a learner that reads well.

## A larger tree: does the number of readings have to grow, and does Practice stay local? (11 Dec, 08:24 UK)

Registered after R5 was in (it held: after sixteen readings Practice takes the loss from 0.041 to 0.030 at its lowest and 0.037 at the end, all
32 seeds within 0.015 of the switch; deep rules to 100 % and 94 %). Theory first. The weight of a reading is one number, the product of the
factors of all groups above level 1. A group's own factor corrects its children's codes; the factors of the other groups only spread the
weight. With independent two-valued factors the effective share of the readings is at least 0.5 for the 4 groups of depth 3 and 0.13 for
the 13 groups of depth 4. Measured before this registration on one learner placed at the fixed point of depth 4: 2.3 of 4, 5.5 of 16, 16.1
of 64 and 55 of 256 readings are effective (depth 3: 3.1 of 4, 10.6 of 16, 40 of 64). The group verdicts of Practice do not multiply.
Timing of ten steps per arm was also run. Nothing else.
- Run F4: depth 4, 81 tokens, 40 groups, fidelities 0.925, 0.95, 0.95, 0.95. Learners placed at the predicted fixed point of classic
  wake-sleep (rules written at 100, 61, 24 and 1.7 % of their strength) plus logit noise, as in run F; 2,048,000 teacher strings of
  Watching; then arms `teacher`, `sleep`, `practice`, `flywheel`, `rws4`, `rws16`, `rws64`, `exact` for 2,048,000 samples. 32 seeds.
  Reference, run F at depth 3 with the same start and budget: `practice` ends with the level-2 and level-3 rules at 100 % and 89 %.
- R6a. `practice` restores levels 2 and 3 as at depth 3: at the end above 93 % and above 80 %. Level 4 stays below 10 % (reader frozen,
  lambda^6 law).
- R6b. `rws16` at depth 4 does less than at depth 3 (93 % and 88 % at S-late) and more than `rws4` did there (81 % and 61 %): level 2
  between 83 % and 92 %, level 3 between 62 % and 83 %, and at least 8 points below `practice` at level 3.
- R6c. `rws64` at depth 4 does about what `rws16` did at depth 3: level 2 at or above 90 %, level 3 at or above 84 %.
- No prediction for level 4 under `rws64`, `flywheel` and for the loss (the rows at depth 4 are not characterised).
- If `rws16` ends within 5 points of `practice` at level 3, the number of groups does not matter at this size, and the note must not say
  that group verdicts scale better than one weight per reading.
- Run note (08:45 UK): the arms stage was split into two jobs before any arm had finished, `rws64` on its own (file `F4_arms_rws64`), the
  other seven arms in `F4_arms`. Same seeds, same random streams, nothing else changed. The Watching stage took 20 minutes.
  08:58 UK: both jobs were restarted on faster nodes (the first nodes were about five times slower than a timing on the workstation had
  suggested; 11 of 224 runs had finished, none looked at beyond the count). Same arguments.
