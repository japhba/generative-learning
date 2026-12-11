# Read-back contrast on the noisy Z_3 tree: results

11 Dec 2026. Protocol (written before the runs, with ten dated additions): `experiments/READBACK_CONTRAST_PROTOCOL.md`.
Scripts: `experiments/readback_contrast.py` (runs), `readback_contrast_gradient.py` (direction of the update),
`readback_contrast_theory.py` (rate law), `readback_contrast_verdicts.py` (this table), `readback_contrast_figure.py`
(figures, `numbers.json`), `readback_contrast_own_reading.py` and `readback_contrast_hebb_diag.py` (two checks after the runs). Data: `/nfs/gatsbystor/jbauer/generative-learning/results/readback_contrast/`.
Write-up: `tex/readback_contrast.tex`. World, learner and checkpoints are those of the judged wake-sleep study
(`experiments/judged_wake_sleep.py`), whose stored arms serve as references.

All numbers are medians over seeds unless stated (32 seeds from checkpoints, 16 from a blank start, 8 in the lag
scans). Loss = KL(world || writer) in nats on 16,384 test strings. Rule = strength of the written rule over the world's.
Samples count teacher strings and own samples alike; the stored average of the offline arm is not counted.

The rule under test: `dV = lr ( <wake step> on teacher strings as read  -  <wake step> on own samples as read )`,
both read by the same one-pass reader; nothing of an own sample is used but its tokens.

## Outcome of every registered prediction

Run C (checkpoint after 10.24M teacher strings of classic wake-sleep, depth 3; loss 0.581, rules 0.61 and 0.24):
| | prediction | outcome |
|---|---|---|
| C1 | `contrast` (reader frozen, stored average, no teacher string): level 2 above 0.85 by 0.2M own samples, level 3 above 0.8 by 0.6M; lowest loss in (0.17, 0.26); both rules above 0.90 at the end; end loss at most 0.08 above the lowest | held: 0.882 and 0.893; lowest 0.197 at 0.82M; rules 0.911 and 0.968; end 0.218 (mean 0.250, largest seed 0.786) |
| C2 | teacher strings in the second term: loss and rules stay within 0.05 | **failed**: no direction, as predicted, but no hold either: 19.8 nats at the end, rules 0.10 and -0.04 (seen in the pilot, noted before the main run) |
| C3 | frozen twin and stale own copy: fall first (below 0.5), then diverge; lowest loss within a factor 2 of each other in samples | held: 0.484 at 26,000 and 0.465 at 34,000; 43.8 and 39.4 nats at the end; above 1 nat in 32/32 |
| C4 | own samples 64 batches old: lowest loss within 0.03 of `contrast` | **failed**: lowest 0.312, then 13.6 nats (see L1, L2) |
| C5 | `cws` (fresh teacher strings, reader tied to the writer): rules above 0.90, lowest loss at most 0.03 above `contrast`, reads 0.651 and 0.381; `cws_sleep` within 0.03; `cws_frozen` within 0.03 of `contrast`; all below `teacher` from 0.1M on | held: rules 0.927 and 0.976, loss 0.162, reads 0.648 and 0.381; `cws_sleep` 0.179; `cws_frozen` lowest 0.193 |
| C6 | `em` (teacher strings only, reader tied) stays at the stall | held: 0.581 to 0.571, rules 0.615 and 0.241 |
| C7 | tied reader: equal to the Sleep-trained one at the checkpoint; after `contrast` reads 0.651 and 0.381, information at level 3 at least 1.8 times, log score lower | held: within 0.004; 0.648 and 0.378; 0.064 to 0.134 nats; log score -0.96 to -1.37 |
| C8 | rule as the reader finds it: teacher strings 0.53 and 0.21, own samples 0.32 and 0.02 at the start (each within 0.03); own within 0.02 of teacher at the end | **failed in one number**: own samples at level 2 start at 0.357 (teacher 0.529, 0.212; own level 3 0.026). End: own 0.527 and 0.200 against teacher 0.528 and 0.211, held |
| kill | `contrast` not below 0.35, or the stale copy as good as own | not triggered |
| W1 | second term at the states that wrote (`cws_wrote`): stays at the stall | held: 0.581 to 0.597, rules 0.616 and 0.233 |
| R1 | `cws_replay` (stored strings re-read, no fresh teacher string) within 0.03 of `cws`; rules above 0.90 | **failed narrowly**: lowest 0.193, end 0.199 against 0.162 (0.031 and 0.037 above); rules 0.921 and 0.932 |
| T1 | twin that practices alongside: lowest loss in (0.35, 0.55) before 0.2M and at least 0.15 above `contrast`; then above its start by 1M and above 1 nat at the end in at least 90 % | held: 0.485 at 34,000; 14.7 at 1.06M; 31.7 at the end, 32/32 |
| T2 | the same and the frozen twin at rate 0.3 (8 seeds): lowest loss in (0.40, 0.55) between 0.13M and 0.7M samples, above 1 nat at the end in at least 7 of 8 | **failed as stated by 0.001**: practicing twin 0.399 at 0.44M, 7.7 nats at the end (8/8); frozen twin 0.446 at 0.33M, 13.9 nats (8/8). The alternative written with it (within 0.08 of the own arm, 0.181, and below 0.35 at the end) is far from met: the twin fails by the mean flow, not by noise |
| L1 | rate 3, own samples 4, 8, 16 batches old: lowest loss within 0.03 of `contrast` (0.191 in these 8 seeds), no divergence | held: 0.189, 0.193, 0.209; largest end loss 0.31. 32 batches: lowest 0.373, then 6.9 nats |
| L2 | rate 0.3: 64 batches old as good as fresh (0.181); 1024 diverges | held: 0.182; 1024 batches: 24 nats. 256 batches: lowest 0.251, then 2.8 nats (8/8 above 1) |
| I1 | reader's level-3 table erased before `contrast`: level-3 rule within 0.05 of its start, level 2 above 0.85, end loss in (0.33, 0.50) | held: 0.233 to 0.234 (largest change 0.009); level 2 0.914; loss 0.401 |
| I2 | writer's level-3 table erased: rule from 0 to above 0.8 in at least 75 % of seeds; end loss within 0.08 of `contrast`; read state = writing state from chance to within 0.05 of `contrast` | **failed in the share**: above 0.8 in 71.9 % (median 0.929, mean 0.811); loss 0.224 against 0.217 (means 0.364 and 0.247); agreement 0.111 to 0.427 against 0.438 |
| I3 | reader's level-3 states renamed: rule first falls (mean below 0.15 before 0.5M), ends above 0.7 in at least 75 %; agreement from below 0.12 to within 0.08; loss within 0.15 | held: falls to 0.045 at 0.17M, above 0.7 in 81.2 % (median 0.938); agreement 0.090 to 0.428; loss 0.229 |

Run E (checkpoint after 2.56M teacher strings: level 3 not written; loss 0.659):
| | prediction | outcome |
|---|---|---|
| E1 | `contrast`: level 2 above 0.9; level 3 below 0.4 in at least 75 % of seeds; end loss below 0.55 | held: 0.961; 94 % (median 0.143); 0.510 (mean 0.576, lowest 0.402 at 1.9M: the loss creeps up afterwards) |
| E2 | `cws` and `cws_replay` write level 3 above 0.5 in at least 75 % of seeds, `contrast` does not | held: 100 %, 100 %, 0 %; losses 0.068 and 0.149 (lowest 0.107) |

Run D (depth 4, 81 tokens, checkpoint at the stall; loss 1.924, rules 0.61, 0.24, 0.00):
| | prediction | outcome |
|---|---|---|
| D1 | `contrast`: levels 2 and 3 above 0.95 and 0.90, level 4 below 0.10 | held: 0.969, 0.989, 0.004; loss lowest 0.558 at 0.6M, 0.831 at the end (creep) |
| D2 | `cws`: level 4 above 0.5 in at least 75 % of seeds; reads 0.651, 0.381 and above 0.08 at level 4 | held: 87.5 % (median 0.833, mean 0.754); 0.648, 0.380, 0.126; loss 0.212 |
| D3 | `cws_frozen`: level 4 below 0.10 in at least 90 %; `teacher` 0.00 | held: 100 % (0.007), loss 0.549; `teacher` 0.000, loss 1.982 |
| D4 | `cws_sleep` as `cws` | held: 93.8 % (median 0.829); loss 0.253 |
| kill | `cws` does not bring level 4 above `cws_frozen` | not triggered |
| R2 | `cws_replay` writes level 4 above 0.5 in at least 75 % | held: 90.6 % (median 0.796); loss 0.412 |
| D5 | `cws_wrote` and `em`: level 4 below 0.05, loss within 0.05 of the start | **failed for one loss**: level 4 0.000 and -0.001; `em` 1.899; `cws_wrote` 2.035 (0.11 above the start: noise without a signal) |

Runs B and B4 (blank start; 1,024 samples per step, a share f of them own):
| | prediction | outcome |
|---|---|---|
| B1 | classic wake-sleep ends at the stall | held, 16/16: rules 0.616 and 0.235, loss 0.576 |
| B2 | `em` (f = 0, reader tied) ends at the same stall in at least half the seeds | held, 16/16: 0.614 and 0.235, loss 0.527 |
| B3 | `cws` at f = 1/2: all rules above 0.85 in at least 75 %, loss below 0.30; f = 1/8 and 7/8 above f = 1/2 and below classic | held: 94 %; loss 0.073, 0.046, 0.038, 0.046, 0.073 for f = 1/8, 1/4, 1/2, 3/4, 7/8 |
| B4 | `cws_sleep` within 0.05 of `cws` at f = 1/2 | held: 0.061 against 0.038 |
| B5 | depth 4: `cws` writes level 4 above 0.5 in at least half the seeds, classic below 0.05 in all | held: 16/16 (median 0.960), loss 0.140; classic at most 0.011, loss 2.066 |

Run Y (seventh addition): the reader on weights of its own. `cws_sym`: its table takes the writer's step, its bias keeps every
state read equally often from own samples; never tied, never taught a state that wrote. `cws_hebb`: only the Hebb part of the
step. `cws_symi`: `cws_sym` from independent starts of the two tables. Seeds 0 and 1 of Y1 had been seen for their first 204,800
samples before registration (code check).
| | prediction | outcome |
|---|---|---|
| Y1 | late checkpoint: `cws_sym` within 0.03 of `cws` (0.162), rules at least 0.89 and 0.93, level-3 reading at least 0.35 | held: 0.167; rules 0.926 and 0.973; reading 0.259 to 0.381 |
| Y1 | the same for `cws_hebb` with loss at most 0.22 | **failed**: lowest 0.199 after 0.63M own samples, then diverges: 10.8 nats, rules 0.53 and 0.13, level-1 reading 0.85 to 0.50 |
| Y2 | early checkpoint: `cws_sym` writes level 3 above 0.8 in at least 75 %, loss at most 0.12 | held: 96.9 % (median 0.978), loss 0.074 (`cws` 0.068); level-3 reading 0.015 to 0.381 |
| Y3 | depth 4: `cws_sym` writes level 4 above 0.5 in at least 75 %, loss at most 0.30 | held: 93.8 % (median 0.832, mean 0.768), loss 0.233 (`cws` 0.212) |
| Y3 | `cws_hebb` above 0.5 in at least 50 % | **failed**: 0 %; lowest loss 0.564, then 45.5 nats |
| Y4 | blank start, depth 3: `cws_sym` at f = 1/2 all rules above 0.85 in at least 75 %, loss at most 0.08, every own share below `em` and classic | held: 87.5 % (14/16); loss 0.082, 0.052, 0.044, 0.051, 0.075 for f = 1/8, 1/4, 1/2, 3/4, 7/8 (`cws` 0.073, 0.046, 0.038, 0.046, 0.073; `em` 0.527, classic 0.576) |
| Y4 | the same for `cws_hebb` with loss at most 0.12 | **failed**: no seed learns the tree; 30.6 nats when the first seed was stopped (9.1M samples) |
| Y4 | `cws_symi`: all rules above 0.85 in at least half the seeds, loss above `cws_sym` | held: 87.5 % (14/16), loss 0.086 against 0.044 |
| Y5 | blank start, depth 4: `cws_sym` writes levels 2 to 4 above 0.85 in at least 75 %, loss at most 0.25 | held: 16/16 (0.993, 0.967, 0.946), loss 0.157 (`cws` 0.140) |
| kill | `cws_sym` above the classic continuation at the late checkpoint, or the tree unlearned from blank in most seeds | not triggered |

Run Z (eighth addition): the same reader offline. `cws_sym_replay`: the first term re-reads the stored 131,072 strings of
Watching with the reader as it is now; no teacher string after the checkpoint, no tie, no Sleep, no state that wrote.
| | prediction | outcome |
|---|---|---|
| Z1 | late checkpoint: lowest loss within 0.03 of `cws_replay` (0.193), at most 0.25 at the end | held: 0.194 after 1.06M own samples, 0.204 at the end; rules 0.919 and 0.933; level-3 reading 0.258 to 0.379 |
| Z2 | early checkpoint: level 3 above 0.8 in at least 75 %, lowest loss at most 0.15 | held: 96.9 % (median 0.906); lowest 0.109, end 0.156 |
| Z3 | depth 4: level 4 above 0.5 in at least 75 %, loss at most 0.50 | held: 87.5 % (median 0.800); loss 0.428 (`cws_replay` 0.412; classic wake-sleep on as many fresh strings 1.98) |

Run X (ninth addition): a twin's samples in the second term of the reader on weights of its own. The twin is another seed that
runs `cws_sym` on its own samples alongside; it is scored at the same counts.
| | prediction | outcome |
|---|---|---|
| X1 | late checkpoint: lowest loss at least 0.25, above 1 nat at the end in at least 75 %; the twin itself within 0.03 of `cws_sym` (0.167) | held: lowest 0.501 after 45,000 samples, 6.67 nats at the end (32/32 above 1 nat); twin 0.169. Token rows of the learner spread from 0.035 to 0.18 |
| X2 | blank start, own half replaced by the twin's samples: the learner is carried along at first (median loss below 1.0 at some count) but ends above 0.13 and above the own arm's median (0.044) in at least 75 %; the twin within 0.02 of 0.044 | **failed in its first clause**: the learner is never carried along. Lowest median loss 3.57 after 0.27M samples (per seed 2.9 to 4.2), 13.3 nats at the end (16/16 above the own arm; least 10.1); rules 0.61, 0.17, -0.01. The twin itself: 0.042 |

Run N (tenth addition): does the gain need depth? Trees of one and two levels from a blank start, with the learner, rates
and counts of runs B and B4 (16 seeds, 16,384,000 samples; `B1_mix.jsonl`, `B2_mix.jsonl`). Before the run, by enumeration of
the 27 strings of depth 1: the tied reader is the writer's posterior (difference 3e-16) and the own-sample term has zero mean (3e-17).
| | prediction | outcome |
|---|---|---|
| N1a | depth 1: every arm ends below 0.005 nats at every own share | held: `em` 0.00006, `ws` 0.00019, `cws` 0.0002 to 0.0005, `cws_sym` 0.00015 to 0.0005 (start 0.595) |
| N1b | depth 1: no own share of `cws` ends more than 0.001 nats below `em`; expected order: `em` lowest, own shares above it by the variance of the step, 1/(1 - f) + 1/f | held: `em` is lowest; `cws` ends 8.9, 4.1, 4.1, 5.5 and 9.1 times higher at shares 1/8 to 7/8 (variance factors 9.1, 5.3, 4, 5.3, 9.1) |
| N1c | depth 1 (unsure): `cws` at f = 1/2 falls below 0.06 nats within a factor 1.6 of `em` | held: both at the same evaluation, 152,576 samples, as `cws` at every other share; `ws` at 403,456 |
| N1d | depth 1 (unsure): `cws_sym` ends within 0.002 nats of `cws` at every share | held: largest difference 0.0001 |
| N2a | depth 2, teacher strings only (`em`, `ws`): level-2 rule at 0.55 to 0.68 of the world's (stall law 0.615), loss 0.05 to 0.12 nats (estimate 0.08) | held: rule 0.611 and 0.618 (every seed 0.60 to 0.64); loss 0.086 and 0.098 |
| N2b | depth 2 at f = 1/2: `cws` and `cws_sym` write level 2 above 0.85 in at least 14 of 16 seeds and end below 0.03 nats | held: 16 of 16 each (medians 0.993 and 0.992, every seed at least 0.98); loss 0.0082 and 0.0094 |
| N2c | depth 2: every own share of `cws` ends below `em` | held: 0.015, 0.010, 0.008, 0.011, 0.013 against 0.086 (`cws_sym`: 0.017, 0.012, 0.009, 0.011, 0.017) |
| N2d | gain of half own samples at the end, `em` minus `cws`, ordered with depth: abs(gain(1)) <= 0.001 < gain(2) < 0.2 < gain(3) < gain(4) | held: -0.0002, 0.078, 0.489, 1.926 nats (depth 4 against `ws`) |
| kill N | at depth 1 an own share ends more than 0.005 nats below `em`, or `cws` at f = 1/2 is more than a factor 2 earlier | not triggered |

Failed: C2, C4, C8 (one number), R1 (narrowly), T2 (band edge; its substance held), D5 (one loss), I2 (share of seeds), and the
three predictions for `cws_hebb` (Y1, Y3, Y4), and X2 (first clause; own against twin came out stronger than predicted): 11 of 52.

## What the runs show

1. **Own samples read back, with a minus sign, remove the stall; nothing else in the second term does.** From the late
   checkpoint, without a teacher string: 0.581 to 0.197 in 0.82M own samples, rules from 61 and 24 % to 91 and 97 %.
   As many fresh teacher strings: 0.587 (classic wake-sleep) and 0.571 (reader tied). Own samples at the states that
   wrote them: 0.597. A frozen twin's samples, the samples of a twin that practices alongside, samples of the own writer
   as it was at the checkpoint, fresh teacher strings: all end above 19 nats.
2. **The update is the likelihood gradient at the deep levels** (run G, 8 checkpoints per family, 262,144 strings per
   estimate, exact gradient by sum-product). Cosine at the late checkpoint: level 2 0.973, level 3 0.971 (two
   independent estimates of the exact gradient: 0.986 and 0.993); projection 0.88 and 0.73 of the gradient's length.
   Classic wake step: 0.38 and 0.14. Minus the own term alone: 0.77 and 0.72. Depth 4: 0.977 and 0.971 at levels 2 and
   3; level 4 0.15 (ceiling 0.55; no trace, gradient tiny). Level 1 (token rows): 0.41 to 0.51, projection 0.21 to 0.31.
   The own term at the states that wrote has length 0.003 to 0.009 (sampling noise) against 0.02 to 0.06 as read.
3. **Practice ends when own samples read like teacher strings.** Rule as the reader finds it at levels 2 and 3: teacher
   strings 0.529 and 0.212 throughout; own samples 0.357 and 0.026 at the start, 0.527 and 0.200 at the end. The written
   rule follows the rate law `d theta = lr [as read from teacher - as read from own] D(trace) / 81` per batch during the
   rise (level 2: 0.846 predicted against 0.860 at 128,000 samples; level 3: 0.629 against 0.633, 0.758 against 0.737 at
   218,000) and saturates below it afterwards.
   Own samples are read better than teacher strings at level 1 only (`readback_contrast_own_reading.py`, seeds 0 to 7 of
   the late checkpoint; the class read equals the class that wrote with fidelity 0.876, against 0.851 for the class
   behind a teacher string). At levels 2 and 3 they are read worse: 0.506 against 0.625 and 0.112 against 0.258. The
   level-1 difference puts the end of Practice at (0.851 / 0.876)^3 = 0.915 of the level-2 rule (measured 0.911).
4. **The reader's trace decides what is written** (run T). Reader's level-3 table erased: the level-3 rule does not move
   in 3M samples (0.233 to 0.234), although the writer still writes it at 24 % and level 2 opens as usual. Writer's
   table erased: the rule regrows from the reader's trace (0 to 0.93; 0.81 in the mean, 72 % of seeds above 0.8).
   Reader's states renamed: the writer first unlearns its rule (0.045 at 0.17M) and then writes it under the reader's
   names (0.94; read state = writing state in 43 % of samples, chance 11 %).
5. **A reader that follows the writer opens levels that Watching leaves closed.** Depth 4, level 4 (trace 1.7 %, written
   0.2 to 0.4 %): reader frozen 0.007; reader tied to the writer 0.83 (88 % of seeds above 0.5), by Sleep 0.83 (94 %), tied with
   the stored strings re-read instead of fresh ones 0.80 (91 %). Loss 0.549 against 0.212, 0.253, 0.412. Classic
   wake-sleep 1.98, teacher strings with a tied reader 1.90. Early checkpoint, level 3: frozen 0.14, tied 0.97, tied
   with stored strings 0.90; loss 0.51 against 0.068 and 0.149. Reading of teacher strings follows: 0.26 to 0.38 at
   level 3, 0.00 to 0.13 at level 4, and the rule the top level gets to see in teacher strings rises from 0.015 to 0.049.
6. **From a blank start the whole tree is learned at any own share between 1/8 and 7/8.** Depth 3, 16.4M samples: 0.038
   to 0.073 against 0.527 (all teacher, reader tied) and 0.576 (classic wake-sleep); rules 0.99 and 0.98. The loss is
   below 0.1 from 4.2M total samples on at every own share: the pace is set by the number of steps, not by the number of
   teacher strings. Depth 4, 32.8M samples: 0.140 against 2.066; rules 0.995, 0.971, 0.960 against 0.617, 0.240, 0.00.
   Levels appear bottom-up (half of the final strength after 0.13M, 1.3M, 3.9M, 17M samples at depth 4).
   A reader on weights of its own that takes the writer's step (`cws_sym`, run Y) does the same without being set equal
   to the writer and without Sleep: level 4 at 0.83 (94 % of seeds above 0.5), loss 0.233; early checkpoint, level 3 at
   0.98, loss 0.074; late checkpoint 0.167 against 0.162; blank start 0.044 at half own samples and 0.157 at depth 4
   (16/16 learners write every level). Offline, with the stored strings read again in place of fresh ones
   (`cws_sym_replay`, run Z): 0.581 to 0.194 at the late checkpoint, level 3 to 0.91 and loss 0.109 from the early one,
   level 4 to 0.80 (88 % of seeds above 0.5) and loss 0.428 at depth 4. Drawn independently of the writer's table it still learns the tree (14/16, loss
   0.086). With the Hebb part of the step alone (`cws_hebb`) the loop diverges in every setting. Post hoc, one learner
   (seed 0 of the late checkpoint, `readback_contrast_hebb_diag.py`, output `hebb_diag_*.jsonl`; not a registered run): the two steps differ by lr (m_T - m_O) G,
   with m the share of strings read into a state in the two phases; that difference is zero within the error of 8,192
   strings, but its batch noise adds up in the reader's table (spread of the per-state bias 3.4 and of the row sums 1.8
   at level 1 after 1.2M own samples) and reading falls (level 1: 0.85 to 0.80, level 3: 0.36 to 0.30) before the loss
   moves. Removing the row sum of the Hebb part does not help (0.85 to 0.80 as well).
   A twin's samples do not serve this learner either (run X). At the late checkpoint the learner fed with the samples of
   a twin that runs the same loop reaches 0.50 and then rises to 6.7 nats, while the twin ends at 0.169 (own arm 0.167).
   From a blank start, with the own half of the samples replaced by the twin's, the first level is never completed: 3.6
   nats at best, 13.3 at the end, the twin at 0.042 and the own arm at 0.044. In two learners opened at 6.1M samples
   (seeds 0 and 5, first group of level 1) the row maxima lie between 0.67 and 1.00 where the twin has 0.95 in every row,
   and in seed 0 four of nine states sit on triples the rule does not allow. Once the twin is good its samples are
   teacher strings, and teacher strings in the second term cancel the first.
7. **How old an own sample may be.** Rate 3: 16 batches (8,192 samples) are harmless, 32 diverge. Rate 0.3: 64 batches
   are harmless, 256 diverge. The tolerable age scales as 1 / rate: the sample must come from the writer as it is now.
8. **Recognition.** With the reader tied, trained by Sleep, or on weights of its own with the writer's step, the class read from a teacher string gains fidelity and
   information and loses log score where the level was read before (late checkpoint, level 3: fidelity 0.260 to 0.381,
   information 0.065 to 0.135 nats, log score -0.95 to -1.11). Where the level was not read (early checkpoint, level
   3): 0.017 to 0.380, 0.001 to 0.135 nats, -1.24 to -1.10. Depth 4, level 4: 0.003 to 0.126, 0.0004 to 0.016 nats,
   log score -1.25 to -1.64. Frozen reader and classic wake-sleep: no change.
9. **Depth (run N, `readback_depth`).** With one level the one-pass reader is the writer's posterior, the own-sample
   term has zero mean, and Practice is the likelihood gradient plus noise. Measured: the loss falls below a tenth of
   its start at the same count for every own share from 0 to 7/8 (152,576 samples, reader tied) and ends 4 to 9 times
   higher with own samples than without (0.0002 to 0.0005 against 0.00006 nats), as the variance of the step says.
   Classic wake-sleep needs 2.6 times as many samples there (403,456): its reader has to be taught first.
   With two levels, teacher strings alone stop with the top rule at 0.61 of the world's, the value of the stall law,
   and 0.086 nats; every own share from 1/8 to 7/8 writes it to 0.99 and ends at 0.008 to 0.015 nats. The top rule
   also starts a little earlier with own samples (0.31 of the world's after 1.07M samples at f = 1/2, against 0.10
   with teacher strings only and 0.00 with classic wake-sleep).
   Half own samples at the end, against teacher strings alone, with one to four levels: 0.0002 nats worse, then 0.078,
   0.49 and 1.93 nats better. The gain is the removal of the reader's error, and one level has none.

## Against the stored references (same checkpoints, earlier study)
The weighted-reading arms use as many own samples for Sleep as teacher strings, so their budgets are those of `cws`.
- Late checkpoint, depth 3, lowest loss: `contrast` 0.197 (0.82M own samples); verdict from counters credited where
  read (`readcredit`) 0.207 (1.06M); verdict credited at the writing state (`practice`) 0.213 (1.39M); `cws` 0.162
  (3.07M own samples and as many teacher strings). At 0.13M samples of either kind: `contrast` 0.257, `practice` 0.370,
  16 weighted readings 0.295, 64 weighted readings 0.250, exact posterior 0.083. At 0.63M: 0.197, 0.232, 0.080, 0.031,
  0.013. At the end the stronger baselines are far ahead: 16 readings 0.039, 64 readings 0.015 (3.07M teacher strings
  and as many own samples each), exact posterior 0.011 (3.07M teacher strings).
- Depth 4: `cws` 0.212 with level 4 at 0.83, after 4.19M own samples and as many teacher strings (8.4M samples). The
  weighted readings were run for 2.05M teacher strings and as many own samples (4.1M samples): 64 readings 0.215 (level
  4 at 0.67, nearly flat over the last 1.6M samples), 16 readings 0.536 (0.39); exact posterior 0.037 (1.00) after
  2.05M teacher strings; `practice` 0.650 (0.00). At equal samples (4.1M) `cws` is at about 0.46 with level 4 at 0.10:
  behind 64 readings, ahead of 16 in loss and behind in level 4. Counted in strings read, `cws` has used 8.4M
  readings, the 64-reading arm 133M, the 16-reading arm 35M.
- Early checkpoint: `cws` 0.068 (6.14M own samples and as many teacher strings) against `practice` 0.171 (lowest),
  `flywheel` 0.148, 16 readings 0.039 (same budget as `cws`), exact 0.011.

## Where the remaining loss sits
- From the late checkpoint the loss stays near 0.2 because of the token rows. With the token rows replaced by the
  world's: `contrast` 0.056, `cws` 0.046. The spread of the token rows' fidelity (0.036 after classic Watching) is not
  reduced by `contrast` and little by `cws` (0.032); it never builds up from a blank start with the tied reader (0.007).
- With that spread the reader reads own samples more reliably at level 1 than teacher strings (fidelity 0.877 against
  0.851: the reader is matched to the writer's own rows). Equal readings then mean a written level-2 rule of
  (0.851 / 0.877)^3 = 0.914 of the world's; measured 0.911. The same effect explains the miss in C8 (0.324 x 1.10 = 0.356).
- `contrast` creeps up when practiced past its lowest loss (depth 4: 0.558 to 0.831; early checkpoint 0.402 to 0.510):
  the stored average is a fixed finite sample, and directions the frozen reader does not read have no restoring force.

## Not run
- A network learner (tables of softmax groups with given wiring here). Small stored sets, where the posterior mode is
  not the world. A second world. For the reader on weights of its own: a decay on both tables (which would also remove
  an initial difference), and the frozen twin, stale-writer and sample-age controls (those used the frozen reader; the
  practicing twin was run). Re-reading the stored strings without own samples (fresh strings without own samples do
  nothing). A twin's samples used as further teacher strings, with a plus sign.
