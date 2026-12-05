# Grown verifier: three learned levels, judged by memories of what teacher strings showed

5 December 2026, 19:30 GMT. Design, pilot record and locked plan, written before the main sweep (seeds 100-131).
Script: `experiments/grown_verifier.py`. Pilot data (seeds 0-15): `/ceph/scratch/jbauer/grown_verifier/` (scratch).

## Question
The tied-binding network (`tex/practice_identity.tex`, 28 Nov) is the best candidate so far, with two objections
(user, 4 Dec): its verifier is wired in, and verification is not easier than generation. Can a verifier grow from
teacher strings alone, on the learner's own units, run ahead of the writer, and carry practice up a stack of three
learned levels? And is its verdict what makes own samples useful?

## World (q = 3, sums mod 3, 18 tokens)
- Level 3: one class `t`, shared by the two nodes ("tied"). Control world "free": each node draws its own `t`.
- Level 2: a node with class `t` draws `s1`, sets `s2 = s1 - t`, `s3 = -s1 - s2` (9 of the 27 class triples).
- Level 1: a check with class `s` draws `a` and writes the tokens `(a, a - s, a + s)` (9 of the 27 token triples).
- Tokens and token pairs are uniform; so are check classes and pairs of them inside a node. 19,683 valid strings.
- Loss ladder (nats): 9.9 nothing, 3.3 level 1 right, 1.1 levels 1-2 right, 0 all three.

## Learner
Three layers of winner-take-all groups, each wired to every unit of the layer below: 6 groups x 9 states on the tokens,
2 groups x 9 states on the 6 level-1 groups, 1 group x 3 states. Tables `P[g, k, child, child state]`; separate reader
`R` and writer `G` with the same weak random start (amplitude 0.1). Writing: child state from the summed lifts
`log P - log mean_k P` of the groups above (Gumbel argmax). Reading: group state from the summed `log R`, bottom-up.
Rule: running-average Hebb step at the credited state (rate 0.003, batches of 64), a verdict as third factor.

## Verifier (nothing wired)
For every level `l` a familiarity memory `F_l` over ALL triples of that level's children (level 3: the pair of level-2
groups): 816 token triples x 27 patterns, 20 triples of level-1 groups x 729, 1 pair x 81. A teacher string stamps the
pattern it shows (tokens for `F_1`, the reader's states for `F_2`, `F_3`); a pattern is familiar if stamped within
the last `tau_l = 16 K^order` teacher strings. A child is ok if every triple containing it is familiar. `F_l` is
selective once some triple has at most half of its patterns familiar (after `tau_l / 4` strings); level `l` is plastic
and practised only while `F_l` is selective.

## Sources
- Teacher string: read bottom-up, stamps the memories, moves `R` and `G` of plastic levels toward what was read.
- Own sample, local practice at level `l` (1 or 2): level-`l` states drawn uniformly and independently, written down,
  tokens read back up to level `l - 1`. Sleep: `R_l` moves at the writing states. Verdict: `G_l` moves at the writing
  states for ok children (the string must pass every memory below). Verdict form (locked, see pilots): relative to the
  running pass rate `rbar` of the child: an accepted child counts `1 - rbar`, a refused one demotes the written value
  with weight `rbar`.
- Classic wake-sleep: teacher strings move `G` only, own full-stack samples move `R` only.

## Measures
- `loss` = sum over nodes of KL(uniform on the node's 243 valid configurations || writer's full-stack samples, n =
  16,384, floor 1/(2n)) + dependence between the nodes, `I_star - E_star[pmi_W(cell A; cell B)]` on the nodes' level-2
  cells (`I_star = log 3` tied, 0 free). Checked on hand-set writers: perfect 0.02, no tie 1.12, one group writing
  both nodes 4.4. Solved: loss < 0.2. (Pilots used `log 3 - MI(t_A; t_B)` for the second term; every pilot run counted
  as solved had one group per node, own-node control >= 0.99, other-node 0.00, so the counts below stand.)
- Validity at each level; reading of teacher strings (normalized MI of reader states with the true triple / cell /
  `t`, best assignment); what each writer group controls; `F_1`, `F_2`: share of teacher strings refused and of wrong
  strings passed; largest deviation of token-pair statistics from uniform.
- Learning curves for every run (60 marks, geometric).

## Pilots (seeds 0-15, own share 1/2) and what they changed
1. Verifier. `F_1` exact after a few hundred teacher strings; `F_2` exact (refuses 0 % of teacher strings, passes 0 %
   of level-2-wrong strings) 3,000-10,000 teacher strings after level 1 reads right; the level-2 writer needs
   3 x 10^5 - 7 x 10^5 samples.
2. Level 2 with level 1 given, 2 x 10^6 samples, solved of 16: watching 0, watching with the exact posterior above
   level 1 0, verdict without sleep 0, credit by reading 0, twin's samples 0; classic wake-sleep 8, practice without
   verdict ("sleep only") 9, practice 9-12 (plain verdict), 13 and 10 (verdict relative to pass rate, two runs: marks
   change the random stream, so 16 seeds resolve +-3). Median time to solve among solved seeds: practice
   2.7-5.0 x 10^5, without verdict 4.4-9.7 x 10^5, classic wake-sleep 7.3-7.9 x 10^5.
3. Own share: 1/8 and 1/4 solve 0 of 16 with or without verdict; 3/4: 10 vs 8; 7/8: 8 vs 4.
4. Depth control (free world, level 1 given): watching 0, exact posterior above level 1 15, without verdict 15,
   practice 15, classic wake-sleep 15.
5. Freeze at 5 x 10^4 samples (level 1 given): reader frozen 0, proposals from the frozen writer 0 (loss stays 3.3).
6. Full stack, 8 x 10^6 samples: watching 0 (loss 7.9), twin 0, credit by reading 0; without verdict 6 (level 1
   right in 16); classic wake-sleep 7; verdict at level 2 only 8 (plain) / 5 (relative); verdict at both levels 3
   (plain; level 1 right in only 5) / 7 (relative; level 1 right in 14). -> the relative verdict is locked: the plain
   one damages level 1.
7. Tried and dropped (no gain or worse, level 1 given): sleep only on accepted children; one verdict per sample;
   full-stack practice samples with a slow level 3 (level 2 right in up to 10 seeds, then lost); isolated groups
   during practice (0); unlearning refused children toward uniform; per-child competition between groups for credit,
   on own samples, teacher strings or both (0 in every arm); rates 0.001 / 0.01; start amplitude 0.01.
8. Stuck seeds. Without verdict: groups mixed across nodes. With verdict: one level-2 group controls nothing, the other
   holds both nodes half-way. Not cured by any of 7.
9. Offline phase (level 1 given, 10^5 teacher strings, then own samples only): validity of level 2 rises (0.62 ->
   0.98 plain, 0.85 relative), loss rises (2.3 -> 7.6 / 3.4), 0 solved: accept/reject narrows, as the README says.

## Locked configuration
Rate 0.003, batch 64, start amplitude 0.1, own share 1/2 from the first step (practice starts when a memory is
selective), local practice, per-child verdict relative to the running pass rate (`--rpe`), verdict rate 1.

## Main sweep (seeds 100-131, 32 per arm, `cpu_backfill`)
- `main_full` (8 x 10^6 samples, everything learned): watching; classic wake-sleep; practice without verdict;
  practice; practice, verdict at level 2 only; practice, verdict only; practice, credit by reading; twin's samples.
- `main_g1` (level 1 given, 2 x 10^6): watching; watching with the exact posterior above level 1; classic
  wake-sleep; without verdict; practice; verdict only; credit by reading; twin; reader frozen and proposals from the
  frozen writer (both at 5 x 10^4).
- `main_g1_mix`: practice and without verdict at own shares 1/8, 1/4, 3/4, 7/8.
- `main_free` (free world, level 1 given): watching; exact posterior above level 1; classic wake-sleep; without
  verdict; practice.
- `main_off` (level 1 given, 10^5 teacher strings, then own only): practice; twin; watching.

## Predictions
1. Watching, twin's samples, credit by reading, verdict without sleep, both freeze arms, exact posterior above level 1
   (tied world): 0 of 32 solved.
2. Practice, practice without verdict and classic wake-sleep each solve between 25 % and 70 % of seeds; no order
   predicted at the end. So the verdict is not expected to change where the learner ends.
3. With level 1 given, practice solves earlier than practice without verdict: ratio of median times to solve
   (solved seeds) between 1.2 and 3. No lead predicted on the full stack.
4. `F_2` is exact (passes < 1 % of level-2-wrong strings) at least 10x fewer samples before the writer has level 2
   (local validity >= 0.99), in every practice seed that gets there; levels arrive bottom-up.
5. Free world: exact posterior above level 1, practice and practice without verdict solve >= 80 %; watching 0.
6. Own shares 1/8 and 1/4 solve < 10 %.
7. Offline phase: level-2 validity up, loss up, 0 solved.

## Known limits, stated in advance
- The verdict buys time, not the end state; what own samples supply is their writing state (Sleep).
- The memories are tables of patterns. A learner that recruits one unit per familiar pattern of a selective triple
  needs no practice (recruiting baseline, not built here).
- The exact-posterior arm is exact only above level 1 and uses the writer's current model.

## 5 December 2026, 19:42 GMT. Amendment before a replication (main_full, main_free, main_off still running)
`main_g1` and `main_g1_mix` are in (seeds 100-131, level 1 given, 2 x 10^6 samples). Solved of 32: practice 28,
practice without verdict 17, classic wake-sleep 12, exact posterior above level 1 4, every other arm 0. Own shares
3/4 and 7/8: practice 17 and 21, without verdict 8 and 11; 1/4: 3 vs 1; 1/8: 0 vs 0.
- Prediction 2 failed for practice (88 %, predicted 25-70 %, and "no order at the end"): the verdict does change where
  the learner ends on these seeds. Pilot seeds had 13 and 10 of 16 against 9.
- Prediction 1 failed for the exact posterior above level 1 (4 of 32, predicted 0).
- Prediction 6 holds (0-9 %).
Replication, fixed now: seeds 200-263 (64 per arm), level 1 given, 6 x 10^6 samples (three times longer, to separate
"later" from "never"), arms practice, practice without verdict, classic wake-sleep, exact posterior above level 1,
file `rep_g1`. Prediction: practice ends with at least 15 percentage points more seeds solved than practice without
verdict, at 2 x 10^6 and at 6 x 10^6 samples.

## 5 December 2026, 19:47 GMT. Main sweep read; one more pilot on the full stack (seeds 0-15)
Main sweep, solved of 32 (seeds 100-131):
- Full stack: practice 12, without verdict 9, classic wake-sleep 9, verdict at level 2 only 8; watching, verdict
  only, credit by reading, twin 0. Level 1 right in 30 (practice arms), 19 (classic wake-sleep).
- Free world: watching 1, exact posterior above level 1 29, classic wake-sleep 30, without verdict 31, practice 31
  (prediction 5 holds).
- Offline phase: level-2 validity 0.62 -> 0.84, loss 2.05 -> 3.99, 0 solved (prediction 7 holds).
- Prediction 4 fails as stated on the full stack: memory 2 is exact only a factor ~2 in samples before the level-2
  writer, because both wait for level 1; the lead in samples is as in the pilots.
Why the full stack does worse than level 1 given (12 vs 28): in most seeds level 2 opens before level 1 reads right
(a memory is selective as soon as one node's checks are read), and level 2 gets only half of the own samples, i.e. an
own share of 1/4, where practice with level 1 given solves 3 of 32. Two changes that use only the running pass rates
`rbar` the learner already keeps, piloted now on seeds 0-15 (files `full_gate_need`, `full_gate`, `full_need`):
- `--passgate 0.9`: a level opens only once every child of the level below passes its own memory in 90 % of the
  learner's own samples ("move up when the level below can be written").
- `--need`: an own sample practises level `l` with probability proportional to `1 - mean rbar_l` (floor 0.05).
If the pilot helps, a confirmation on fresh seeds 300-331 follows with the same arms as `main_full`.

## 5 December 2026, 22:23 GMT. Replication and full-stack pilot read; one confirmation
- Replication `rep_g1` (seeds 200-263, level 1 given, 6 x 10^6 samples), solved of 64: practice 47, practice without
  verdict 47, classic wake-sleep 32, exact posterior above level 1 13. At 2 x 10^6 samples: 45 vs 43. Seeds solved by
  both arms: 35; practice earlier in 17, later in 11, same mark in 7; median ratio of times 1.0. The replication
  prediction (>= 15 points more with the verdict) fails at both sample counts. The 28 vs 17 of `main_g1` did not
  replicate. Pooled at 2 x 10^6 over main and replication: 73 vs 60 of 96. Conclusion: the verdict does not change
  where the learner ends and gives at most a small early lead; the original prediction 2 was right about the end.
  The two arms fail on different seeds (12 solved by one only, each way).
- Full-stack pilot (seeds 0-15), solved of 16: `--need` practice 9, without verdict 4; `--passgate 0.9 --need` 9 and 6
  (classic wake-sleep 2); `--passgate 0.9` alone 5 and 3. Locked configuration on the same seeds: 7 and 6. The gate is
  dropped. `--need` is tested once on fresh seeds: `conf_full_need`, seeds 300-331, 8 x 10^6 samples, arms practice,
  without verdict, classic wake-sleep, watching, twin, credit by reading. Predictions: practice with `--need` solves
  at least 16 of 32 (locked configuration: 12) and at least 15 points more than without verdict. If either fails,
  `--need` is reported as a pilot that did not hold and the note stays with the locked configuration.

## 5 December 2026, 22:25 GMT. One more replication: high own shares
On the first seed set the verdict's lead was largest where teacher strings are scarce (own shares 3/4 and 7/8:
practice 17 and 21 of 32, without verdict 8 and 11). Outcomes of the two arms are independent across seeds in both
sets (the start does not decide), so these are 38 vs 19 of 64 independent runs. Replication fixed now: `rep_g1_mix`,
seeds 200-263, level 1 given, 6 x 10^6 samples, own shares 3/4 and 7/8, practice and without verdict. Prediction: at
each share practice solves at least 15 points more seeds than without verdict at 2 x 10^6 samples; no prediction at
6 x 10^6.

## 5 December 2026, 23:23 GMT. Outcome of the confirmation and of the high-share replication
- `conf_full_need` (seeds 300-331, full stack, `--need`), solved of 32: practice 24, without verdict 19, classic
  wake-sleep 4, watching 0, twin 0, credit by reading 0. Both predictions hold (at least 16; 15.6 points more than
  without verdict), so `--need` is the configuration reported for the full stack; the locked configuration's 12 / 9 /
  9 of 32 is reported next to it. Over time practice / without verdict: 10 / 4 at 8.2 x 10^5, 16 / 7 at 1.3 x 10^6,
  20 / 11 at 2.0 x 10^6, 23 / 16 at 3.2 x 10^6.
- High own shares (seeds 200-263, files `rep_g1_mix_0.75`, `rep_g1_mix_0.875`), solved of 64, practice / without
  verdict: share 3/4: 40 / 27 at 2 x 10^6 samples, 40 / 29 at the end (prediction holds); share 7/8: 33 / 31 and
  33 / 35 (prediction fails).
- Pooled over shares 1/2, 3/4, 7/8 and both seed sets at 2 x 10^6 samples: practice 184 of 288, without verdict 137.
- Reading: the verdict gives a lead at fixed budgets that differs between seed sets and shares, and no difference at
  the end where the run was long (47 / 47 at share 1/2). Own samples are needed for their writing state (Sleep).
- Deviations from the plan: gpu-sr675-35 was reserved from 22:30, so `conf_full_need` and `rep_g1_mix_0.75` ran on
  gpu-xd670-30 (`cpu_backfill`), and `rep_g1_mix_0.875` on u435d. `rep_g1_mix` was split into one file per share.
- Data: `/nfs/gatsbystor/jbauer/generative-learning/results/grown_verifier/`. Note: `tex/grown_verifier.tex`.
