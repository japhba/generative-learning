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

# 12 Dec 2026: stored teacher sets, and the learner as a network (protocol additions 11 to 18)

The user's go-ahead of 11 Dec, 23:50 UK ("3 is ok, 4: yes"): build the network version, then use a stored set small
enough that the posterior mode differs from the world. Scripts: `experiments/readback_net.py` (network learner),
`experiments/readback_contrast.py mix --N` (stored sets, tree learner), `experiments/readback_contrast_stored_laws.py`
(distances between the laws at the end), `experiments/readback_contrast_twin_reading.py` (how the learner reads a twin's samples),
`experiments/readback_net_figure.py` (figures; marks of S, J, K and Q). Data:
`/nfs/gatsbystor/jbauer/generative-learning/results/readback_net/` (one `<run>_mix.jsonl` per run, kept weights in
`finals_<run>.tar.gz`, `verdicts.json`, `numbers.json`) and, for the stored sets,
`/nfs/gatsbystor/jbauer/generative-learning/results/readback_contrast/` (`S<N>_mix.jsonl`, `S0_mix.jsonl`,
`stored_laws.json`, `stored_finals.tar.zst`).

Numbers are medians over seeds at the end of a run (16 seeds; 8 where stated). The network runs have two losses. The
counted loss has the writer's law counted from 2,097,152 own samples over all 19,683 strings (depth 2; no reader
involved; 0.005 nats at the world itself). The importance-sampled loss uses the reader as proposal and is valid only
where the reader's weights carry no noise: it agrees with the counted loss to 0.02 nats for `ws` and `wake` and is up to
14 times too high for `cws_sym` without the averaged statistic. Depth 3 has no counted loss of the whole string; there
I give the importance-sampled loss (1,024 strings x 512 readings), the counted loss of the blocks of 9 tokens, and the
rule strengths, which are counted from own samples as well.

## Outcome of every registered prediction (additions 11 to 19)

Stored teacher sets (run S: tree learner with the wiring given, depth 3, blank start, N stored strings read again and
again, 16.4M presentations, Gaussian prior of width 3 on the writer's logits; `exact` is likelihood ascent with the
exact posterior and ends in the posterior mode):
| | prediction | outcome |
|---|---|---|
| S1 | `exact`: 0.015 to 0.05 at N = 65,536; 0.04 to 0.09 at 16,384; 0.15 to 0.35 at 4,096; above 0.6 at 1,024; above 1.5 at 256; below 0.03 with fresh strings | held: 0.034, 0.083, 0.222, 1.166, 3.128; fresh 0.006 |
| S2 | `cws_sym` at own share 1/2: 0.045 to 0.10, 0.07 to 0.20, 0.2 to 0.7 at N = 65,536, 16,384, 4,096; at every N at or above `exact` and at most three times `exact` plus 0.05 | **failed**: 0.202, 0.364, 0.538 (and 1.152, 2.810 at N = 1,024 and 256); below `exact` at 1,024 and 256; above three times `exact` plus 0.05 at 16,384 and 65,536 |
| S3 | `em`, `ws`: 0.5 to 0.7 at N = 65,536 and 16,384 with the level-2 rule at 0.55 to 0.68; above 0.6 at 4,096 | held: `em` 0.574, 0.637, 0.756; `ws` 0.593, 0.639, 0.754; level-2 rule 0.57 to 0.61 |
| S4 | `cws_sym` below `em` and `ws` on the same set at N = 4,096 to 65,536, and below `em` with fresh strings (0.527) at 16,384 and 65,536 | held |
| S5 | (unsure) N = 256: `cws_sym` not more than 10 % below `em` | held: 2.810 against 2.247 (`ws` 2.289, `exact` 3.128) |
| S6 | (unsure) N = 4,096: KL(mode ‖ `cws_sym`) below 0.6 KL(world ‖ `cws_sym`) | **failed**: 0.437 against 0.541. Nearer to the mode than to the world in 94 to 100 % of seeds at every N, but near neither |
| S7 | loss on the stored strings minus the world's negative for `exact` and `cws_sym` at N up to 4,096, more so for smaller N | **failed**: `exact` -0.569, +0.261, -0.002 and `cws_sym` -0.078, +0.491, +0.390 at N = 256, 1,024, 4,096 (the prior and the unfinished runs keep both above the world's fit except at 256) |
| kill S | `cws_sym` above `em` at N = 16,384 | not triggered: 0.364 against 0.637 |

Dense layers (runs F: one level, three triples side by side; D: depth 2; 8 seeds; `g`: gains per bundle; `w`: two or
three times the groups). Losses exact by enumeration, except with spare groups (importance-sampled, 64 readings):
| | prediction | outcome |
|---|---|---|
| E1 | depth 2: `wake` and `ws` above 0.3 nats in at least 6 of 8 seeds at step sizes 1 and 0.3 | held: `wake` 7 of 8 and `ws` 8 of 8 at both (medians 0.76 and 0.81; 0.81 and 0.69) |
| E2 | (unsure) `exact` below 0.1 nats in at most 2 of 8 seeds at depth 2 | held: 0 of 8 (0.56 and 0.49) |
| E3 | (unsure) `cws_sym` does not end above its start and lies between `wake` and `exact` | **failed**: above the start in 8 and 6 of 8 seeds at depth 2 (medians 61 and 9.6 nats), in 1 and 2 of 8 on one level (1.01 and 0.88); the worst arm in the median |
| E4 | one level: `wake` above 0.15 nats in at least 6 of 8 seeds | held (median 0.64 and 0.55) |
| G1 | (unsure) gains of width 1.5, one level: `exact` below 0.05 in at least 3 of 8 seeds; without gains in at most 1 | **failed**: 1 of 8 |
| G2 | (unsure) gains of width 1.5: `wake` has every triple on a group of its own in at least 3 of 8 seeds; without gains in at most 1 | **failed**: 2 of 8, and 3 of 8 without gains |
| G3 | (unsure) `cws_sym` at step size 3 still diverges with gains in at least half of the seeds | **failed**: no divergence with gains and as many groups as triples (it does diverge with spare groups) |
| W1 | (unsure) spare groups, one level: all triples taken in at least 6 of 8 seeds with 9 groups, at least 4 of 8 with 6 | **failed** for 9 groups (4 of 8), held for 6 (6 of 8) |
| W2 | (unsure) depth 2, 9 groups: where all triples are taken, `wake` has the level-2 rule at 0.5 to 0.7 and `cws_sym` above 0.85 | **failed**: with gains the level-2 rule of `wake` is -0.02 to 0.03 and that of `cws_sym` at most 0.21 (the top group needs three bundles and the gains leave two of them weak: a flaw of the design) |
| kill E/G | no dense variant reaches the tree learner's losses in a majority of seeds | **met** |
| X1 | writer's contrast step with a reader trained by classic Sleep (`cws_sleep`), spare groups: above its start in at most 1 of 8 seeds in each of three settings (`cws_sym`: 3, 5 and 6 of 8) | held: 0, 0 and 1 of 8 |
| X2 | (unsure) its median loss at most that of `ws` plus 0.05 | **failed** in one setting: 0.067 against 0.049, 0.497 against 0.458, 0.736 against 0.447 |
| X3 | (unsure) depth 2: it does not complete the level-2 rule either (gains) | held |

Local receptive fields, first round (runs L2 at step sizes 3 and 1, L3 at depth 3; statistic at the drawn unit;
**marked by the importance-sampled loss, which later proved invalid for `cws_sym`**, see "Read-out" below):
| | prediction | outcome |
|---|---|---|
| H1 | `wake`, depth 2: the three aligned first-layer groups take their triples in at least 14 of 16 seeds, the others stay blank | held: 16 of 16; share of weight outside the tree 0.12 |
| H2 | (unsure) `wake` ends at the stall law: level-2 rule 0.50 to 0.72 in at least 12 of 16 seeds, loss 0.07 to 0.16 | **failed**: level-2 rule 0.00 in 16 of 16 at both step sizes, loss 0.52 and 0.46: the dense top group copies the state of one child |
| H3 | (unsure) `cws_sym` at 1/2, step size 3: below 0.3 in at least 14 of 16 seeds, level-2 rule above 0.9 in at least 12, median at most 0.05 | **failed**: by the kept weights of four seeds the counted loss is 1.4 to 1.9 with the level-2 rule at 0.10 to 0.23 (importance-sampled: 35) |
| H4 | every own share from 1/8 to 7/8 ends below `wake` | **failed** at step size 3 |
| H5 | the learner fed by a practicing twin ends above `wake` and above 0.3 in at least 12 of 16 seeds | held in the letter and without weight: the learner on its own samples failed as well |
| H6 | `ws` within 0.05 nats of `wake`, level-2 rule 0.50 to 0.72 | **failed** in one half: `ws` is at the stall law (0.62 in 16 of 16; 0.113 and 0.099) and far below `wake` |
| H7 | (unsure) depth 3, step size 3: `wake` ends with rules near 1, 0.50 to 0.72 and 0.10 to 0.40; `cws_sym` with the level-3 rule above 0.7 | **failed** in both halves: `wake` 0.75, 0.62, -0.02; `cws_sym` 1.00, 0.91, 0.00; no arm writes the level-3 rule (`ws` -0.01) |
| H8 | at step size 1 the order of the arms is that of step size 3 with the same thresholds | **failed** as marked (importance-sampled 0.99 for `cws_sym`). By the counted loss of the same setting (run M0) `cws_sym` ends at 0.056 with the level-2 rule above 0.9 in 15 of 16 seeds and below `ws` (0.095) and `wake` (0.447) in 16 of 16: the order of the arms holds and only the threshold on the median (0.05) is missed |
| kill L | `cws_sym` above 0.3 in more than 4 of 16 seeds at both step sizes, or not below `wake` | **met as marked**; I went on for one round and said why in the fifteenth addition |

Local receptive fields, diagnosis round (runs M0 to M6: depth 2, 16 seeds, step size 1 and 32.8M samples except M4;
`--rb`: the statistic averaged over the unit of the upper group; marked by the counted loss):
| run | setting | `cws_sym` at 1/2 | `ws` | `wake` | level-2 rule of `cws_sym` (above 0.9 in) | `junk1`, `junk2` of `cws_sym` |
|---|---|---|---|---|---|---|
| M0 | dense top, statistic at the drawn unit | 0.056 (importance-sampled 0.767; lowest 0.028 at 9.1M) | 0.095 | 0.447 | 0.94 (15 of 16) | 0.56, 1.51 |
| M1 | dense top, `--rb` | 0.014 [0.013, 0.015] | 0.094 | 0.444 | 0.99 (16) | 0.17, 0.95 |
| M2 | dense top, decay 3e-4 | 0.023 | 0.458 | 0.177 | 0.90 (5) | 0.10, 0.15 |
| M3 | dense top, `--rb`, decay 3e-4 | 0.022 (upper quartile 0.448) | 0.457 | 0.448 | 0.90 (below 0.3 in 5) | 0.00, 0.13 |
| M4 | as M3 at step size 0.3, 98.3M samples | 0.235 [0.020, 0.448] | 0.458 | 0.448 | 0.45 (above 0.9 in 5, below 0.3 in 8) | 0.00, 0.03 |
| M5 | local top, `--rb` | 0.013 [0.012, 0.014] | 0.094 | 0.093 | 0.99 (16) | 0.16, - |
| M6 | local top, statistic at the drawn unit | 0.048 (lowest 0.022 at 4.8M) | 0.095 | 0.106 | 0.94 (13) | 0.54, - |

`junk1`, `junk2`: rms weight in the bundles outside the tree (first layer: the four windows that straddle two groups;
top layer: the top group's bundles to those four groups); the bundles of the tree have 1.75 to 2.0. Level-2 rule of
`ws` without decay: 0.61 to 0.62, the stall law, in 16 of 16 seeds of every run; of `wake` with the dense top: 0.00;
with the local top: 0.61 (M5), 0.62 (M6).
| | prediction | outcome |
|---|---|---|
| J1 | M0 (statistic at the drawn unit, as run L2 at step size 1): the importance-sampled loss of `cws_sym` is real, counted loss above 0.5 and within a factor 1.5 of it; `junk2` above 1, `junk1` above 0.3 | **failed** in its first half: counted 0.056 against 0.767 importance-sampled; second half held (`junk2` 1.51, `junk1` 0.56) |
| J2 | M1 (`--rb`): `junk1` less than half of M0's, `junk2` within a factor 1.5 of M0's, and the counted loss still above 0.3 in at least 12 of 16 seeds | **failed**: `junk1` 0.17 (held), `junk2` 0.95 against 1.51 (a factor 1.6), counted loss above 0.3 in 0 of 16 seeds (0.014) |
| J3 | M5 (`--rb`, local top): level-2 rule above 0.9 in at least 14 of 16 seeds, counted loss at most 0.06 and at least 0.03 below `ws`, `junk1` below 0.2 | held: 16 of 16; 0.013 against 0.094; 0.16 |
| J4 | M6 (local top, statistic at the drawn unit): `junk1` above 0.3 and counted loss above 0.15 | **failed** in its second half: `junk1` 0.54, counted loss 0.048 |
| J5 | decay with `--rb` keeps `junk2` small: below 0.6 in M3 and below 0.35 in M4; M4: level-2 rule above 0.9 in at least 12 of 16 seeds, counted loss at most 0.08 and below `ws` | **failed**: `junk2` is small (0.13 in M3, 0.03 in M4), but in M4 the level-2 rule is above 0.9 in 5 of 16 seeds and below 0.3 in 8, and the counted loss is 0.235 (`ws` 0.458, without its level-2 rule) |
| J6 | `wake` with the dense top ends with the level-2 rule below 0.3 in at least 12 of 16 seeds in every run | **failed** in M2 (7 of 16; with decay and the statistic at the drawn unit `wake` reaches the stall law in 8 of 16); held in M0, M1, M3 (16, 15, 14 of 16) and M4 (13 of 16) |
| kill M | `cws_sym` not below `ws` by the counted loss in at least 12 of 16 seeds in any run | not met: 16, 16, 16, 16, 16 and 15 of 16 in M0, M1, M2, M3, M5 and M6 (in M3 only because decay removes the level-2 rule of `ws`; against `ws` without decay, 11 of 16); M4: 16 of 16, for the same reason |

Local receptive fields, follow-up runs with the averaged statistic and without decay (P2: depth 2, dense top, 16 seeds,
32.8M samples; P3l, P3d: depth 3 with the top group wired to its three children / dense on all 19 groups below, 8 seeds,
65.5M samples; step size 1). P2, counted loss at the end, median [quartiles], and the level-2 rule:
| arm | own share | counted loss | level-2 rule (above 0.9 in) | lowest median along the run | `junk1`, `junk2` |
|---|---|---|---|---|---|
| `cws_sym` | 1/8 | 0.030 [0.028, 0.031] | 0.98 (16 of 16) | 0.024 at 9.1M | 0.17, 1.54 |
| `cws_sym` | 1/4 | 0.018 [0.017, 0.021] | 0.98 (16) | 0.016 at 11.3M | 0.17, 1.11 |
| `cws_sym` | 1/2 | 0.014 [0.013, 0.015] | 0.99 (16) | 0.013 at 9.1M | 0.17, 0.95 |
| `cws_sym` | 3/4 | 0.014 [0.013, 0.015] | 0.98 (16) | 0.013 at 11.3M | 0.17, 1.09 |
| `cws_sym` | 7/8 | 0.016 [0.015, 0.018] | 0.98 (16) | 0.014 at 7.4M | 0.16, 1.48 |
| `cws_symi` (independent start) | 1/2 | 0.025 [0.023, 0.028] | 0.99 (16) | 0.023 at 7.4M | 0.24, 1.08 |
| `cws_sym_twin` (fed by a practicing twin) | 1/2 | 1.804 [1.567, 2.063] | 0.32 (1; below 0.3 in 7); level 1 at 0.67 | 1.110 at 4.8M | 0.14, 0.61 |
| the twin itself | 1/2 | 0.013 [0.013, 0.015] | 0.99 (16) | 0.012 at 9.1M | 0.15, 0.98 |
| `ws` | 1/2 (dreams) | 0.094 [0.093, 0.094] | 0.62 (0; at 0.50 to 0.72 in 16) | 0.093 | 0.01, 0.03 |
| `wake` | 0 | 0.444 [0.444, 0.445] | 0.00 (0; below 0.3 in 15) | 0.444 | 0.16, 0.50 |

The counted loss of the world itself is 0.005 (bias of the count); without the top rule the loss is 0.438 + 0.005, at
the stall law 0.085 + 0.005. Time course (medians): level 1 is written by 0.7M samples in `cws_sym` and `wake` and by
2.6M in `ws`; the level-2 rule passes 0.5 between 3.9M and 4.8M samples in `cws_sym` at every own share and between
9.1M and 17.3M in `ws`. `junk2` of `cws_sym` keeps growing (0.33, 0.62, 0.95 at 9.1M, 17.3M and 32.8M samples at share
1/2); the counted loss creeps only at share 1/8 (0.024 to 0.030).

P3l and P3d at the end (8 seeds, medians; block: counted loss of the blocks of 9 tokens, which holds the rules of
levels 1 and 2 only; IS: importance-sampled loss of the whole string, 1,024 strings x 512 readings, an upper bound
for `cws_sym`). References: at the stall law (rules 1, 0.61, 0.24) 0.514 nats; with the rules of levels 1 and 2
complete and no top rule 0.379:
| run | arm | rules 1, 2, 3 | level-3 rule above 0.8 in (below 0.3 in) | block | IS |
|---|---|---|---|---|---|
| P3l (top wired) | `cws_sym` at 1/2 | 1.00, 0.99, 0.98 | 8 of 8 (0) | 0.018 | 0.072 [0.065, 0.086] (an eighth of the readings: 0.226) |
| | `ws` | 1.00, 0.62, 0.24 | 0 (8) | 0.099 | 0.517 |
| | `wake` | 0.99, 0.61, 0.25 | 0 (8) | 0.102 | 0.520 |
| P3d (dense top) | `cws_sym` at 1/2 | 1.00, 0.99, 0.97 | 7 (0) | 0.019 | invalid: 0.16 at 20.3M samples, 2.93 at the end, at unchanged rules |
| | `ws` | 1.00, 0.61, 0.02 | 0 (8) | 0.099 | 0.621 |
| | `wake` | 0.99, 0.62, -0.01 | 0 (8) | 0.100 | 0.621 |

Time course of `cws_sym` (medians; the grid of evaluations has a factor 1.5 per step): the rules of levels 1, 2, 3 pass
0.5 at the grid points 0.41M, 4.25M, 13.73M samples with the wired top and 0.41M, 4.25M, 20.29M with the dense top.
Level-3 rule by seed at the end: P3l 0.968 to 1.000; P3d 0.541, 0.944, 1.005, 0.959, 0.976, 0.976, 0.996, 0.967.
| | prediction | outcome |
|---|---|---|
| K1 | `cws_sym` at every own share: level-2 rule above 0.9 in at least 14 of 16 seeds, counted loss at least 0.03 below `ws` in at least 14 of 16 | held: cws_sym by own share: 1/8: loss 0.030, rule above 0.9 in 16, 0.03 below ws in 16 of 16; 1/4: loss 0.018, rule above 0.9 in 16, 0.03 below ws in 16 of 16; 1/2: loss 0.014, rule above 0.9 in 16, 0.03 below ws in 16 of 16; 3/4: loss 0.014, rule above 0.9 in 16, 0.03 below ws in 16 of 16; 7/8: loss 0.016, rule above 0.9 in 16, 0.03 below ws in 16 of 16; ws 0.094 |
| K2 | the pace does not depend on the own share: samples at which the median level-2 rule passes 0.5 differ by at most a factor 2 between shares 1/4, 1/2, 3/4; in teacher strings 3/4 is at least 1.5 times faster than 1/4 | held: samples at which the median level-2 rule passes 0.5: 1/8 4.83M, 1/4 4.83M, 1/2 4.83M, 3/4 4.83M, 7/8 4.83M; in teacher strings 1/4 against 3/4: 3.62M against 1.21M |
| K3 | (unsure) `cws_symi`: level-2 rule above 0.9 in at least 12 of 16 seeds, counted loss within 0.03 of `cws_sym` at 1/2 | held: cws_symi: level-2 rule above 0.9 in 16 of 16, counted loss 0.025 (cws_sym 0.014) |
| K4 | the learner fed by a practicing twin ends above `cws_sym` in at least 14 of 16 seeds and above 0.06 in at least 12; the twin itself within 0.01 of `cws_sym` | held: fed by a practicing twin: counted loss 1.804 (level-2 rule 0.32, level 1 0.67), above cws_sym in 16 and above 0.06 in 16 of 16; the twin 0.013, cws_sym 0.014 |
| K5 | P3l `cws_sym`: rules above 0.95, 0.9, 0.8 in at least 6 of 8 seeds, block loss at most 0.04, importance-sampled loss at most 0.10 | held: P3l cws_sym: rules 1.00, 0.99, 0.98, all three above 0.95, 0.9, 0.8 in 8 of 8; block loss 0.018; importance-sampled 0.072 (an eighth of the readings: 0.226) |
| K6 | P3l `ws`: level-2 rule 0.50 to 0.72 and level-3 rule below 0.45 in at least 6 of 8 seeds; importance-sampled loss 0.45 to 0.75 | held: P3l ws: rules 1.00, 0.62, 0.24; level 2 at 0.50 to 0.72 and level 3 below 0.45 in 8 of 8; importance-sampled loss 0.517, block loss 0.099 |
| K7 | (unsure) P3l `wake` ends like `ws` by the same criteria on the rules | held: P3l wake: rules 0.99, 0.61, 0.25; level 2 at 0.50 to 0.72 and level 3 below 0.45 in 8 of 8; importance-sampled loss 0.520, block loss 0.102 |
| K8 | (unsure) P3d: `cws_sym` with the level-3 rule above 0.8 in at least 5 of 8 seeds; `wake` and `ws` with it below 0.3 in at least 6 of 8 | held: P3d (dense top): cws_sym: rules 1.00, 0.99, 0.97, level 3 above 0.8 in 7, below 0.3 in 0 of 8; loss 2.932 (block 0.019); ws: rules 1.00, 0.61, 0.02, level 3 above 0.8 in 0, below 0.3 in 8 of 8; loss 0.621 (block 0.099); wake: rules 0.99, 0.62, -0.01, level 3 above 0.8 in 0, below 0.3 in 8 of 8; loss 0.621 (block 0.100) |
| K9 | `cws_sym`: the median rule passes 0.5 at level 1, then 2, then 3, and level 3 within 4 times the samples of level 2 | held: cws_sym, samples at which the median rule passes 0.5 at levels 1, 2, 3: P3l 0.41M, 4.25M, 13.73M; P3d 0.41M, 4.25M, 20.29M |
| kill P | `cws_sym` with the level-3 rule above 0.8 in fewer than 5 of 8 seeds in both P3 runs | not met: cws_sym with the level-3 rule above 0.8: P3l 8, P3d 7 of 8 (kill if below 5 in both) |

Weighted readings (R2: depth 2, dense top, 16 seeds, 32.8M samples; R3l: depth 3, top wired, 8 seeds, 65.5M samples;
samples count teacher strings and dreams alike: half of each in `rwsP`, teacher strings only in `rwswwP`;
`rwsP`: P readings of every teacher string by the reader, the writer's wake step weighted by their likelihood weights,
the reader trained on dreams as in classic wake-sleep; `rwswwP`: the reader trained on the same weighted readings, no
dreams, so no own sample at all). R2, counted loss at the end, median [quartiles]:
| arm | counted loss | level-2 rule (above 0.9 in) | median rule passes 0.5 at | share of the readings that count | `junk1`, `junk2` |
|---|---|---|---|---|---|
| `rws4` | 0.028 [0.027, 0.029] | 0.83 (0 of 16) | 7.39M | 0.86 | 0.03, 0.03 |
| `rws16` | 0.009 [0.008, 0.010] | 0.97 (16) | 5.98M | 0.77 | 0.03, 0.03 |
| `rwsww4` | 0.026 [0.026, 0.026] | 0.84 (0) | 9.15M | 0.87 | 0.02, 0.02 |
| `rwsww16` | 0.007 [0.007, 0.007] | 0.97 (16) | 5.98M | 0.78 | 0.02, 0.02 |
| `cws_sym` at 1/2 (run P2) | 0.014 [0.013, 0.015] | 0.99 (16) | 4.83M | | 0.17, 0.95 |
| `ws` (run P2) | 0.094 [0.093, 0.094] | 0.62 (0) | 17.31M | | 0.01, 0.03 |

`rws16` is below `cws_sym` at 1/2 in 16 of 16 seeds. R3l, `rws4`: rules 1.01, 0.81, 0.61 (flat from 20M samples on),
IS 0.186 (an eighth of the readings: 0.209), block loss 0.038; one seed ends at 0.76, 0.50, 0.36.
| | prediction | outcome |
|---|---|---|
| Q1 | `rws16`: level-2 rule above 0.9 in at least 12 of 16 seeds, counted loss at most 0.03 | held: rws16: level-2 rule above 0.9 in 16 of 16 (median 0.97), counted loss 0.009; cws_sym at 1/2 0.014, ws 0.094 |
| Q2 | `rws4` between `ws` and `rws16`: level-2 rule 0.75 to 0.95, counted loss above that of `rws16` and below 0.09 | held: rws4: level-2 rule 0.83, counted loss 0.028 |
| Q3 | (unsure) `rwswwP` within 0.01 of `rwsP` in the counted loss for both P | held: 4 readings: reader from the readings 0.026 (level-2 rule 0.84), from dreams 0.028; 16 readings: reader from the readings 0.007 (level-2 rule 0.97), from dreams 0.009 |
| Q4 | (unsure) the median level-2 rule of `rws16` passes 0.5 no later than that of `cws_sym` at 1/2 and at least twice as early as that of `ws` | **failed**: samples at which the median level-2 rule passes 0.5: rws4 7.39M, rws16 5.98M, rwsww4 9.15M, rwsww16 5.98M; cws_sym at 1/2 4.83M, ws 17.31M |
| Q5 | no creep: `junk1` of `rws16` below 0.3, counted loss at the end within 0.01 of its lowest value | held: rws16: junk1 0.03, junk2 0.03; counted loss at the end 0.009, lowest 0.008; share of the readings that count at the end 0.77 (rws4 0.86) |
| Q6 | (unsure) R3l `rws4`: level-2 rule 0.7 to 0.9, level-3 rule 0.4 to 0.75, importance-sampled loss 0.1 to 0.35 | held: R3l rws4: rules 1.01, 0.81, 0.61; importance-sampled loss 0.186 (an eighth of the readings 0.209), block loss 0.038 |

| Q7 | (eighteenth addition) R3l16 `rws16` at depth 3, top wired: level-2 rule above 0.9 and level-3 rule above 0.8 in at least 6 of 8 seeds, block loss at most 0.025, importance-sampled loss at most 0.08 | held: rules 1.01, 0.93, 0.88; level-2 rule above 0.9 in 8, level-3 rule above 0.8 in 8, both in 8 of 8; block loss 0.016, importance-sampled loss 0.039 (an eighth of the readings 0.077); the median rule passes 0.5 at 0.62M, 5.40M, 11.11M samples (`cws_sym` in P3l: 0.41M, 4.25M, 13.73M); share of the readings that count 0.40 |

R3l16 (8 seeds, 32.8M samples, done 12 Dec 06:26 UK), against `cws_sym` in P3l, by seed: importance-sampled loss 0.027
to 0.048 against 0.056 to 0.121, block loss 0.015 to 0.016 against 0.017 to 0.021 (lower in 8 of 8 for both), level-2
rule 0.930 to 0.936 against 0.972 to 0.996, level-3 rule 0.863 to 0.891 against 0.968 to 1.000 (lower in 8 of 8),
`junk1` 0.03 against 0.17. Rules flat from 16M samples on. The block loss is counted from 2^20 own samples with half a
count per string, so 3^9 / 2^21 = 0.009 of it is the bias of the count. A tree with the world's tables and rules at
0.935 and 0.875 of the world's strengths has a loss of 0.027 nats (0.013 from level 2, 0.009 from level 3; rules at
0.81, 0.61: 0.174, the importance-sampled loss of `rws4` is 0.186). Estimate of the whole loss, three times the block
loss net of the bias plus the cost of the measured top rule: 0.029 for `rws16`, 0.027 for `cws_sym`.

Tally of additions 11 to 19: 54 predictions (with Q7 and V1 to V5, the latter in "Is the reader ahead of the writer?"
below), 24 failed (E3, G1, G2, G3, H2, H3, H4, H6, H7, H8, J1, J2, J4, J5, J6, Q4, S2, S6, S7, V1, V2, W1, W2, X2); kill lines: S not triggered, E/G met (dense layers given up), L met as marked by the
invalid estimate (one more round, announced in the fifteenth addition), M and P not met.

## What the runs show (12 Dec)

**Stored sets (tree learner).**
- Practice on a stored set is not the posterior mode. Its lowest loss along the run is 2.02, 1.11, 0.43, 0.16, 0.084 at
  N = 256, 1,024, 4,096, 16,384, 65,536 (mode: 3.13, 1.17, 0.22, 0.083, 0.034): 1.9 to 2.5 times the mode's loss from
  4,096 strings on, and below it on the two smallest sets, where the mode overfits.
- It does not stay at its lowest point. At N = 65,536 the median loss goes 0.084 (4.2M presentations), 0.091, 0.101,
  0.110, 0.128, 0.145, 0.170, 0.202 (16.4M) and is still rising; at 16,384: 0.164 to 0.364. Meanwhile the loss on the
  stored strings, relative to the world's, rises from +0.071 to +0.185, the spread of the token rows grows from 0.011
  to 0.021 (0.007 with fresh strings) and the valid shares of levels 2 and 3 fall from 0.891, 0.860 to 0.865, 0.831.
  Likelihood ascent with the exact posterior rises as well after its lowest point and levels off (0.025 to 0.034).
  My reading: the root of the estimating equation is displaced by C^-1 xi_X, far where the reader reads weakly, and
  those directions are slow; where the reader does not read at all there is no root and the fluctuation of the stored
  set is a constant push. With fresh strings (0.044) that push averages out.
- 2N x (loss - loss with fresh strings) is 1,416 to 20,609 at the end and 3,200 to 5,200 at the lowest point (the
  writer has 1,350 free numbers): the excess is not that of an efficient estimator at either point.
- It is not memorizing: the stored strings are fitted worse than the world fits them at every N above 256 (+0.49,
  +0.39, +0.32, +0.18 at 1,024 to 65,536). KL from the mode to the practiced learner 0.44, from the world 0.54 at
  N = 4,096 (mode to world 0.22): nearer to the mode in 94 to 100 % of seeds, near neither.
- Against the teacher-only one-pass learners on the same set it is ahead from N = 4,096 on (0.54 against 0.75; 0.36
  against 0.64; 0.20 against 0.57 to 0.59) and behind on the smallest (2.81 against 2.25 to 2.29 at 256), where the
  stall acts as shrinkage; at 256 the mode (3.13) is the worst of the four.

**Dense layers.**
- Two things go wrong. (a) Binding, in every learner, the exact likelihood gradient included (depth 2: 0.49 to 0.56
  nats; `wake` 0.76 to 0.81; `ws` 0.69 to 0.81): units of one group settle on different triples, or two groups on one.
  Gains per bundle and spare groups do not cure it. (b) Where two groups can write the same tokens, the read-back
  contrast has an instability of its own (above its start in 6 to 8 of 8 seeds at depth 2; with spare groups in 3 to 6
  of 8): two groups that read a teacher string alike are drawn independently when writing, the own sample is a
  compromise, it is read back as one pattern written too weakly, and the minus sign sharpens both. A reader trained
  by classic Sleep on the units that wrote removes (b) (above the start in 0, 0 and 1 of 8 seeds), not (a), and breaks
  the constraint of 11 Dec.
- A dense seed that happens to bind shows the tree learner's result (one seed each: `wake` 0.11 nats with the level-2
  rule at 0.63; `cws_sym` 0.03 with the rule at 0.97).

**Local receptive fields, two levels.**
- With a group at every offset and the averaged statistic, `cws_sym` writes the top rule in 16 of 16 seeds at every
  own share and ends at 0.014 to 0.030 nats; `ws` ends at the stall law (0.094, rule 0.62, 16 of 16). The aligned
  first-layer groups take their triples and the straddling ones stay blank in every arm.
- The pace does not depend on the own share: the median level-2 rule passes 0.5 between 3.9M and 4.8M samples at
  every share (`ws`: between 9.1M and 17.3M). The loss at the end is lowest at shares 1/2 and 3/4 and highest at 1/8.
- Reader and writer started independently: 0.025 nats, 16 of 16.
- A practicing twin's samples in the second term: the learner ends at 1.80 nats with the level-1 rule at 0.67 (it
  reaches 0.77 and falls again; the weights of the first layer overshoot, rms 2.5 against 1.75) and the level-2 rule
  at 0.32. The twin itself: 0.013.
- `wake` (reader on the writer's weights) with the dense top never writes the top rule (0.444, 15 of 16; one seed ends
  at 0.18). In three learners I opened, the top group shares 0.17 to 0.22 of ln 9 with the read state of the middle
  first-layer group, at most 0.09 with any other, and nothing with the world's top class. With the top group wired to
  its three children `wake` reaches the stall law (run M5: 0.093, rule 0.61, 16 of 16).
- The top group's weights to the four blank groups keep growing in `cws_sym` (`junk2` 0.33, 0.62, 0.95 at 9.1M, 17.3M,
  32.8M samples at share 1/2; 1.5 at shares 1/8 and 7/8): a random walk that starts when the top level turns on.
  Blank groups write nothing, so the writer's law is not touched within the run; the reader as a proposal is.

**Three levels.**
- With the top group wired to its three children `cws_sym` writes all three rules in 8 of 8 seeds, level by level, and
  `ws` and `wake` end at the stall law of the tree (1, 0.61, 0.24). The block loss of `cws_sym` is 0.018 against 0.099.
- With the top group dense on all 19 groups below, `cws_sym` writes the top rule in 7 of 8 seeds, one grid point later
  (20.3M against 13.7M samples), and `ws` and `wake` do not write it within 65.5M samples (0.02 and -0.01).
- Dense top, the eighth seed (seed 0, level-3 rule 0.54): two of the nine top units write nearly flat distributions
  over their children's states, the other seven are sharper than the world's; in a seed that works every top unit
  writes one class per child (three states at about 0.32 each).
- Dense top, weights to blank groups: `junk3` (rms weight of the top group's bundles to the 16 groups outside the
  tree) is 0.19, 0.40, 0.66, 1.03, 1.33 at 13.7M, 20.3M, 30M, 44M, 65.5M samples in the median (seed 0: 4.64), with
  1.9 to 2.0 in the three bundles of the tree. At the end the 16 blank groups hold about 70 % of the top group's
  squared weight and the three aligned ones about 10 % each. The median level-3 rule goes 0.975 (20.3M), 0.991 (30M),
  0.980 (44M), 0.972 (65.5M). The block loss stays at 0.017 to 0.019 from 6M samples on. `ws` has `junk3` flat at 0.12.
  My reading: on a blank group the expected step of the contrast is zero in both phases, so the weights from an active
  group to it do a random walk whose variance grows with the number of samples; a teacher-only learner has one phase,
  which pulls them back. Averaging the statistic over the units of the upper group removes the walk only where the
  upper group itself is blank. Not cured in these runs.
- With the wired top the second layer's weights outside the tree grow slowly as well (`junk2` 0.26 to 0.38 over the
  run), without a change in the block loss.

**Weighted readings (the cure from the literature, in the network).**
- Two levels: sixteen readings end below Practice (0.009 against 0.014, 16 of 16 seeds) with no own sample in the
  writer's step, and with the reader trained on the weighted readings (0.007) with no own sample at all. Four readings
  are not enough (0.028, rule 0.83). No creep, no weights outside the tree.
- The top rule turns on later than in Practice: 5.98M against 4.83M samples (grid points), 17.31M for `ws`.
- Three levels, four readings: between the stall law and Practice (rules 0.81 and 0.61 at levels 2 and 3, flat from 20M
  samples). Sixteen readings: all three rules in 8 of 8 learners, at 0.93 and 0.88 (Practice 0.99, 0.98), level 3 on at
  about the same sample count (11.1M against 13.7M). The two end about level: an estimated 0.029 against 0.027 nats.
  Sixteen readings leave the rules weaker, by the same amount in every seed (the estimate with 16 readings is biased
  toward the stall law); Practice leaves weight on blank groups.
- So in the network as in the tree learner, the gain of Practice over a teacher-only learner is a gain over the
  one-pass reader. What differs is the cost: one reading per string and of one own sample, against 16 weighted readings
  per teacher string at two and three levels (in the tree learner 16 were not enough at four).

**How a twin's samples read** (tree learner, late checkpoint of depth 3, 16 pairs of a learner and a twin, i.e. another
seed after the same Watching; `experiments/readback_contrast_twin_reading.py`; not registered, asked by the user on
12 Dec; the writing states serve to score, no learner sees them). Medians over pairs:
| read by the learner | fidelity of the class read, levels 1, 2, 3 | entropy of the reading, levels 1, 2, 3 | rule among the classes read, levels 2, 3 | log-probability under the learner |
|---|---|---|---|---|
| own samples | 0.877, 0.509, 0.102 | 0.166, 0.633, 1.156 | 0.357, 0.027 | -23.73 |
| a twin's samples | 0.851, 0.454, 0.055 | 0.166, 0.656, 1.160 | 0.325, 0.018 | -23.85 |
| teacher strings | 0.851, 0.625, 0.259 | 0.166, 0.514, 1.081 | 0.528, 0.208 | -23.15 |

- Own is above twin in fidelity in 16 of 16 pairs at every level. At level 1 a twin's samples read like teacher
  strings; the gap grows upward (level 3: about half). KL from the twin's law to the learner's: 0.116 nats per string.
- The reader is about as sure of its reading on a twin's samples as on own ones (entropy 0.166 at level 1 for both,
  0.656 against 0.633 at level 2, 1.160 against 1.156 at level 3).
- Above level 1 teacher strings read best: they hold more of the rule.

**Read-out.** The importance-sampled loss uses the reader as proposal. For `cws_sym` it is far too high wherever the
reader's weights carry noise (M0: 0.767 against a counted 0.056; P2: 0.09 to 0.39 against 0.014 to 0.030; KL2 at step
size 3: 27 to 42 against 1.4 to 1.9; P3d: it jumps between 0.3 and 4 at unchanged rule strengths). A copy of the reader
tuned by Sleep on the writer's samples or a mixture of tempered readers does not repair it. For `ws`, `wake` and the
weighted readings it agrees with the count to 0.02 nats. All depth-2 marks from the sixteenth addition on use the
count; the marks of H3, H4, H8 and kill line L were made with the invalid estimate.

**What the diagnosis round changed.** The statistic at the drawn unit lets the weights of blank groups random-walk
(`junk1` 0.56 against 0.17 with the average; loss 0.028 to 0.056 between 9M and 33M samples; at step size 3 the top
rule is lost). The averaged statistic removes it. Decay is a poor cure: it biases the rules (0.90), removes the
level-2 rule of `ws`, and with the averaged statistic leaves `cws_sym` flat at the top in 5 of 16 seeds at step size 1
and 8 of 16 at step size 0.3 (run M4: 0.020 where the rule is written, 0.448 where not).

**Literature (12 Dec).** In the terms of forward-forward (Hinton 2022) the rule has the goodness
G_l = log p_W(code read below | code read above) and the network's own samples as negative data; the estimation
principle is indirect inference, published for amortized variational inference in July 2026 (Balke, Bonhomme and
Lamadon, arXiv:2607.15168). The comparison, the lists of what is new and what is not, and the references are in
`tex/readback_contrast.tex`, Section "Prior work"; the papers are in `tex/notes/pdf/`.

## Is the reader ahead of the writer? (12 Dec: analysis of the runs above, and run V with a frozen writer)

Question of 12 Dec, 05:29 UK: is recognition ahead of generation, and do the two improve in lockstep toward the deeper
layers? For the half times, ceilings and the price of depth no new run and no prediction: the numbers are read off `B4_mix_sym`, `B4_mix`, `B_mix_sym`, `B_mix`
(tree learner, blank start) and `P3l`, `P3d`, `P2`, `M5` (network). Scripts: `readback_lead_figure.py` (figures
`tex/figures/readback_lead{,_net}`, numbers `results/readback_contrast/lead_numbers.json`),
`readback_reading_ceiling.py`, `readback_depth_cost.py`. Half time of a curve: the last sample count at which it is
below half of its own end value (mean of the last three evaluations), per seed, interpolated in the log of the sample
count; medians over seeds below.

**Answer: in lockstep, yes; ahead, no.**

Tree learner, four levels, `cws_sym` at half own samples, 16 seeds:

| level | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| half time of `tread_l` (the rule in teacher strings as read), M samples | | 0.134 | 1.19 | 3.29 |
| half time of `read_l` (class read from teacher strings) | 0.099 | 0.995 | 2.93 | 12.1 |
| half time of the written rule | 0.126 | 1.14 | 3.32 | 13.5 |
| written rule / reading (half times) | 1.27 | 1.14 | 1.10 | 1.12 |
| written rule / `tread_l` (half times) | | 8.6 | 2.8 | 4.2 |
| end: rule / the world's | 1.00 | 0.99 | 0.97 | 0.94 |
| end: `read_l` | 0.849 | 0.649 | 0.379 | 0.130 |
| end: `tread_l`, `oread_l` | | 0.525, 0.527 | 0.234, 0.235 | 0.049, 0.045 |

- Classic wake-sleep (`ws`, same world): half times of the rule 0.28, 2.35, 7.9 M (level 4 never); rule / reading
  1.17, 1.06, 1.01; rule / `tread_l` 7.7, 3.1; end `tread_l` 0.527, 0.208, 0.016 and `oread_l` 0.362, 0.028, 0.001
  (the difference stays open: 31, 87, 94 % of `tread_l`); end `read_l` 0.850, 0.623, 0.258, 0.002.
- Other readers, written rule / reading (half times): reader set to the inverse of the writer's tables (`cws`, four
  levels) 1.26, 1.14, 1.10, 1.12; reader that learns from dreams only (`cws_sleep`, three levels) 1.15, 1.09, 1.07;
  reader and writer started apart (`cws_symi`, three levels) 1.29, 1.15, 1.10.
- Network, three levels, top group wired (`P3l`, 8 seeds): half times of the rule 0.386, 3.46, 10.4 M for `cws_sym`
  (rule / `info_l` 1.29, 1.14, 1.17; rule / `cinfo_l` 1.15, 1.06, 1.09) and 1.16, 9.95, 26.3 M for `ws` (1.12, 1.09,
  1.05). End `info_l`: `cws_sym` 0.766, 0.537, 0.287; `ws` 0.765, 0.501, 0.165.

What this says:
- In every learner the levels come in bottom-up, and reading and writing of a level rise in the same window.
- The level-l rule shows in the reader's codes of teacher strings as soon as level l-1 is read (half time of `tread_l`
  = 1.1 to 1.3 times that of `read_{l-1}`), a factor 3 to 9 in samples before the writer writes it. This is the
  staircase: the reading of level l-1 precedes the writing of level l. `tread_l` and `oread_l` share their read-out
  noise (correlation over the grid 0.66 to 0.93), so the figure shows their difference.
- Within a level the reading passes half 10 to 27 % before the written rule, also for a reader that is the exact
  inverse of the writer: the rule needs three children right, the class is read by a vote. No knowledge is ahead.
  From the stall checkpoint S (three levels, 32 seeds, half time of the gain between start and end, per seed): reading
  0.048 M and 0.068 M at levels 2 and 3, written rule 0.088 M and 0.163 M: the rule passes half 1.78 [1.42, 2.07] and
  2.34 [2.17, 2.59] times later (`cws_sym`); with the reader set to the inverse of the writer (`cws`) 1.47 and 2.29;
  with a reader from dreams (`cws_sleep`) 0.42 and 1.22; with a frozen reader the rules are written (0.20 to 0.83 at
  level 3) and the reading does not move (0.257 to 0.259).
- Reader and writer of a level take the same step at the same rate (`cws_sym`): tied by construction. The step is a
  reader-side statistic; by the rate law a writer with a smaller rate would be led by its reader (not run; the limit of
  a frozen writer is run V below).

**What a teacher string allows** (`readback_reading_ceiling.py`, the world's own tables, 40,000 strings):

| | level 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| class fidelity, exact posterior, whole string (four levels) | 0.964 | 0.935 | 0.891 | 0.795 |
| class fidelity, exact posterior, tokens below the group | 0.855 | 0.844 | 0.820 | 0.795 |
| class fidelity, one drawn state handed up, the world's rules (theory) | 0.850 | 0.651 | 0.381 | 0.131 |
| class fidelity, the reader of classic wake-sleep (theory) | 0.850 | 0.622 | 0.259 | 0.011 |
| three levels: information of the most probable state / ln 9, whole string | 0.913 | 0.844 | 0.728 | |
| three levels: the same, tokens below the group | 0.787 | 0.759 | 0.728 | |

- At the end of Practice the reader has the values of "one drawn state handed up, the world's rules" to the second
  digit: the tables are right, the hand-up loses the rest. The writer's rules are at 94 to 100 % of the world's. At
  depth the writer is the better half.
- Practice needs the reader to read teacher strings and own samples alike, not to read well: the reader's error is in
  both phases.

**Price of depth** (`readback_depth_cost.py`). Time from the half time of `tread_l` to that of the written rule, times
the end value of `tread_l`: 0.531, 0.494, 0.503 M at levels 2, 3, 4 (`cws_sym`, four levels; quartiles 0.52 to 0.54,
0.47 to 0.55, 0.45 to 0.58); 0.52, 0.51 M at three levels; classic wake-sleep 1.08, 1.10 M. Network `cws_sym`:
(t3 - t2) / (t2 - t1) of the rules' half times is 2.22 [2.11, 2.39]; the strengths in the tree differ by 2.24.
`tread_l` at the end is (0.95 x `read_{l-1}`)^3: 0.525, 0.234, 0.047 against the measured 0.525, 0.234, 0.049. A fifth
level: 0.0019, about 270 M samples.

**A dense top group loses its reading.** `P3d`, `cws_sym`: `info3` 0.271 (20.3 M), 0.152 (44 M), 0.099 (65.5 M; every
seed between 0.08 and 0.11); `cinfo3` 0.115, 0.044, 0.020; `rule3` 0.975, 0.980, 0.972; `junk3` 0.40, 1.03, 1.33.
`P3l` (wired): `info3` 0.288 to 0.284, `junk3` 0. `P2` (two levels, dense top), `cws_sym`: `info2` 0.549 (9.15 M) to
0.504 (32.8 M), `junk2` 0.33 to 0.95; `ws` ends at 0.512 with `junk2` 0.026. The decay goes with the random walk of the
top group's weights onto blank groups; not tested by clamping those weights.

**The reader on a frozen writer's samples** (run V, nineteenth addition; `cws_sym_wfrozen`, tree learner, three levels,
from the stall checkpoint S, 32 seeds, 6.1 M samples; `readback_frozen_writer.py`, figure
`tex/figures/readback_frozen_writer`, numbers `results/readback_contrast/frozen_writer.json`). Medians over seeds:

| | checkpoint | frozen writer, best | frozen writer, end | writer and reader move, end |
|---|---|---|---|---|
| `read2` | 0.624 | 0.651 (0.26 M) | 0.481 | 0.649 |
| `read3` | 0.257 | 0.383 (0.44 M) | 0.209 | 0.381 |
| `ll2`, nats | -0.497 | | -3.406 | -0.515 |
| `ll3`, nats | -0.959 | | -4.281 | -1.112 |
| `tread2 - oread2` | 0.172 | | 0.064 | 0.000 |
| `tread3 - oread3` | 0.185 | | 0.082 | 0.002 |
| the same as a share of `tread_l` (levels 2, 3) | 0.33, 0.87 | | 0.34, 0.90 | |

| | prediction | outcome |
|---|---|---|
| V1 | the reader improves on its own: `read2` at least 0.639 and `read3` at least 0.37 at the end, `read3` at least 0.33 at 0.15 M samples | **failed**: 0.481 and 0.209 at the end (0.362 at 0.15 M, the moving writer 0.351). The reading rises as fast as with the moving writer, peaks, and is lost: below its start from 1.6 M samples (level 2) and 3.6 M (level 3); at the end below the checkpoint in 32 of 32 seeds at level 2 and 23 of 32 at level 3 |
| V2 | the difference stays open: `tread2 - oread2` at least 0.085, `tread3 - oread3` at least 0.09 at the end | **failed** as marked: 0.064, 0.082, because the rule as read fades for both sources (`tread2` 0.528 to 0.194, `tread3` 0.211 to 0.095). As a share of `tread_l` it is unchanged |
| V3 | the log score runs away: `ll2` at most -0.60, `ll3` at most -1.40 at the end | held: -3.406, -4.281 |
| V4 | from 0.3 M samples on `ll3` with the frozen writer is below `ll3` with the moving writer at every evaluation | held: 12 of 12 |
| V5 | the writer is unchanged | held: `valid2` 0.683 to 0.686, `valid3` 0.467 to 0.468, loss 0.581 |

- The reader's first gain is the teacher strings' doing and does not wait for the writer: at 0.44 M samples `read3` is
  0.383 with the frozen writer and 0.374 with the moving one.
- Nothing ends the step: the writer's samples never come to show what the teacher's show. With the moving writer the
  reader ends at the world's tables (`ll2`, `ll3` -0.515, -1.112; the world's tables give -0.498, -1.069); with the
  frozen writer its log score passes these values and runs away, and the reading ends below the checkpoint. I had
  predicted saturation at the reading of the most probable state (0.653, 0.384); that was wrong. The tables were not
  opened, so how the reading is lost is not known.
- This half of the Must-show holds by the form of the rule: the reader's step is zero only where the writer's samples
  read like teacher strings.
- With the result of 11 Dec (a frozen reader opens no level that Watching left without a trace) both halves of
  "reader and writer improve each other" hold: the writer needs the reader's trace to open a level, the reader needs
  the writer to stop.

## Not run (12 Dec)
- The exact likelihood gradient in the network with local receptive fields. Depth 4 in the network. More than 8 seeds
  at three levels. At three levels: the scan over the own share, the independent start, the twin control, and weighted
  readings with a dense top.
- Blocks of plus-only and minus-only steps with a reader that follows the writer (the tree learner has the stored
  average with a frozen reader; in the network both phases were in every step).
- A cure for the random walk of a dense top group's weights to blank groups.
- Stored sets in the network; a stopping rule for stored sets.
- A second world. A twin's samples used as further teacher strings, with a plus sign. For the reader on weights of its
  own in the tree learner: the frozen twin, stale-writer and sample-age controls (those used the frozen reader).
- A writer with a smaller rate than its reader. The reader's tables on a frozen writer, to see how its reading is lost.
  Clamping the dense top group's weights to blank groups, to test what makes its reading decay. Own samples read back
  with a reader that hands up more than one state. More than sixteen weighted readings at three levels, and weighted
  readings at four levels in the network.

## Own-form credit: how much of a rule a twin's sample carries, relative to an own sample (12 Dec, analysis of `twin_reading.json`)

Asked by the user's new README section on validation (on-policy samples are better examples once verified, because the
learner can make sense of them). No run and no registered prediction: the numbers are per-pair ratios from the
twin-reading data above (stall of depth 3, 16 pairs of a learner and a twin of equal quality).

| | level 1 | level 2 | level 3 |
|---|---|---|---|
| fidelity of the class read, twin / own (median [quartiles] over pairs) | 0.970 [0.968, 0.972] | 0.892 [0.886, 0.898] | 0.583 [0.540, 0.631] |
| strength of the level's rule among the classes read, twin / own | | 0.913 [0.909, 0.917] | 0.74 [0.56, 0.82] |
| cube law 0.970^(3^(l-1)) | | 0.913 | 0.760 |

- A rule is read as a conjunction of three children, so the level-1 deficit of 3 % cubes per level. Extrapolated (not
  measured): 0.44 at a fourth level, 0.09 at a fifth.
- Own above twin in 16 of 16 pairs in every entry. Against teacher strings the same ratio is above 1 only at level 1
  (own / teacher fidelity 1.03, 0.81, 0.37): teacher strings hold the deep rules that own samples lack.
- This is credit, not information. With an exact verdict and tokens only, E_own[(p_star / p_W) f] = E_teacher[f] for
  any f of the string, so verified own samples are teacher strings in the mean. With a pass / fail on the deep rules the
  identities of 8-9 Dec apply (`own_twin_identity_check.py`, `signed_verdict_check.py`): own passes raise the pass rate,
  foreign passes bring coverage. Verified positives were not run in this learner.
- Note: Section "On-policy samples and practice in context" of `tex/readback_contrast.tex`.

## Passed strings as positives (12 Dec, protocol: twentieth addition; `verified_positives.py`, files `S_eval`, `S_eval_b`, `S_train`, `S_train_self2`, `Searly_train`)

Asked by the user (12:07 UK): can a toy match the README's two validation bullets better (own generations as positives
in weights, practice samples in context), possibly dropping read-back contrast? This runs the plainest positives rule
in the existing world: a wake step, weight 1, on strings that pass a pass/fail verdict, credited at the states the
learner's reader draws (tokens only, no minus phase). Medians, ranges over seeds in brackets. Data:
`/nfs/gatsbystor/jbauer/generative-learning/results/verified_positives/`. Figure: `tex/figures/verified_positives.png`
(`verified_positives_figure.py`).

Part A, evaluation only (stall checkpoint, 32 seeds):

| | prediction | outcome |
|---|---|---|
| A1 | pass rate of own samples 0.03 to 0.05, of teacher strings 0.15 to 0.19 | held: 0.038 [0.033, 0.043] and 0.169 [0.159, 0.175]; valid groups by level 0.861, 0.552, 0.349 (theory 0.861, 0.554, 0.349) |
| A2 | writer logits x 4 at levels 2 and 3: `valid2` >= 0.99, `valid3` >= 0.95, pass rate >= 0.22; x 4 at every level: pass rate >= 0.9 | held: 0.999, 0.966, 0.240; 0.964 [0.773, 0.979] |
| A3 | own check "sure": precision >= 0.9, recall >= 0.6; the twin's samples within 0.05 | **failed**: precision 0.178 [0.119, 0.249], recall 0.923 (twin's samples: 0.177, 0.919). The reader is sure of 20 % of own samples; it knows which state wrote most broken triples |
| A3' (added after A3) | second own check `agree`: precision >= 0.95, recall >= 0.9; the twin's samples within 0.03 | held: 1.000 [0.916, 1.000] and 1.000 [0.880, 1.000]; twin's samples 1.000 and 1.000 (own minus twin: +0.001 +- 0.0005, +0.002 +- 0.004) |
| A4 | best of P own samples by the score passes at >= 0.4 (P = 16) and >= 0.85 (P = 64); twin's samples within 0.05; teacher strings >= 0.9 at P = 16; random tokens <= 0.01 at P = 128 | P = 16 held (0.410); **P = 64 failed by 0.009** (0.841; 0.926 at P = 128); twin 0.405, 0.825 (own minus twin +0.006 +- 0.006, +0.004 +- 0.005); teacher 0.922; random 0.000 |
| A5 | one sample with logits x 4 at every level passes more often than the best of 64 | held: 0.964 against 0.841 |
| A6 | lowest loss with one factor on the logits of levels 2 and 3: below 0.35 | held: 0.288 at x 1.5 (0.372, 0.288, 0.336, 0.611, 0.835 at x 1.25, 1.5, 2, 3, 4) |
| A7 (added after A6) | one factor per deep level: lowest loss <= 0.25 | held: 0.241 at (1.5, 2.5); 0.244 at (1.5, 2) |

Part B, training from the stall (16 seeds, 768,000 accepted strings; strength at levels 2, 3):

| arm | at 25,000 | at 100,000 | at the end | pass rate at the end | loss: lowest (at accepted strings), end |
|---|---|---|---|---|---|
| `acc_own` (own samples, token verdict) | 0.937, 0.702 | 1.081, 1.019 | 1.138, 1.132 | 0.236 | 0.457 [0.426, 0.486] (9,600), 9.96 [8.93, 11.13] |
| `acc_self2` (own samples, second own check) | 0.935, 0.705 | 1.082, 1.022 | 1.138, 1.131 | 0.232 | 0.449 [0.431, 0.490] (8,400), 9.92 [9.24, 10.62] |
| `acc_twin` (a frozen twin's samples that pass) | 0.930, 0.691 | 1.067, 0.986 | 1.126, 1.088 | 0.224 | 0.203 [0.184, 0.235] (56,600), 0.410 |
| `acc_teacher` (teacher strings that pass) | 0.928, 0.692 | 1.071, 0.995 | 1.136, 1.112 | 0.234 | 0.198 [0.175, 0.224] (56,600), 0.426 |
| `acc_clean` (strings of the noise-free world) | 0.928, 0.692 | 1.069, 0.995 | 1.136, 1.112 | 0.231 | 0.196 [0.176, 0.225] (56,600), 0.422 |
| `acc_own_mix` (`acc_own` plus classic wake on teacher strings) | 0.814, 0.496 | 0.860, 0.634 | 0.873, 0.655 | 0.101 | 0.273 [0.259, 0.302] (297,000), 0.317 |
| `acc_self` (own samples the reader is "sure" of) | 0.661, 0.188 | 0.508, 0.073 | 0.037, 0.007 | 0.004 | 0.580 (start), 3.34 |

| | prediction | outcome |
|---|---|---|
| B1 | own, twin, clean, teacher: strength >= 0.95 at both levels after 100,000 accepted strings; pass rate >= 0.2 at the end | held for all four |
| B2 | the four arms' strengths within 0.05 of each other at 25,000 and 100,000 accepted strings | held (largest spread 0.033, own highest) |
| B3 | `acc_self`: strength >= 0.9 at the end, precision >= 0.9 | **failed** (as expected once A3 had failed): the rules are unlearned, strength 0.04 and 0.01, loss 3.34 |
| B3' (added) | `acc_self2`: strength >= 0.95 after 100,000 accepted strings, precision >= 0.95 throughout | held: 1.082, 1.022; precision 1.000 at every evaluation |
| B4 | loss lowest between 0.10 and 0.35 before 150,000 accepted strings, ending >= 0.2 above it | held for twin, teacher, clean; **failed for `acc_own`** (and `acc_self2`): lowest 0.457, then 3.0 at 100,000 and 9.96 at the end |
| B5 | `acc_own_mix`: strength 0.75 to 0.92 and 0.45 to 0.75, loss 0.25 to 0.50, end within 0.03 of the lowest | strengths and loss held (0.873, 0.655; 0.317); the late rise is 0.044, outside the margin |
| B6 | `acc_own` about 25 draws per accepted string at the start, at most 5 at the end; `acc_teacher` about 6 | held by the pass rates (1 / 0.037 = 27, 1 / 0.236 = 4.2; 1 / 0.169 = 5.9). The counter `G` counts whole chunks of 4,096 draws and cannot show it |

Part C, the frontier (S-early, level 3 unwritten; 16 seeds):

| | prediction | outcome |
|---|---|---|
| C1 | `valid3` above 0.6 within 768,000 accepted strings in at least half the seeds, both arms | held, 16 of 16 each: `acc_own` after 115,000, `acc_clean` after 185,000 accepted strings (strength at the end 1.13 and 1.11) |
| C2 | where level 3 opens the loss stays above 0.25 | **failed for `acc_clean`**: lowest 0.170 [0.153, 0.226] after 235,000, end 0.283 (Practice with credit where written: 0.171 lowest). `acc_own`: 0.593 lowest, 10.9 at the end |

What it shows:
- Passed strings credited where read leave the stall and open an unwritten level, and it does not matter whose they
  are: own, a twin's, the teacher's and noise-free strings give the same rule strength per accepted string (within
  0.03). The earlier statement "positives alone are the stalled learner" holds for the ratio verdict (`own_iw`,
  `twin_iw`: 0.66, 0.65), which makes own samples into noisy teacher strings; a pass/fail verdict makes them
  noise-free, and noise-free strings are read almost exactly.
- The learner can check what it cannot write: it writes a passing string 3.8 % of the time and tells a passing from a
  failing string with precision and recall 1.00 (second check), for a twin's samples as for its own. Its confidence
  alone is not such a check (precision 0.18), and using it as one unlearns the rules.
- On-policy positives alone narrow: the writer keeps the rules (strength 1.13, pass rate 0.236 of a possible 0.26)
  and loses the free choices among valid strings (entropy of a child's form given its class, one seed: 1.098 -> 0.68
  and 0.58 nats at levels 2 and 3 after 384,000 accepted strings; 1.097 with noise-free strings), so the population loss
  rises to 10 nats. A fixed source of passed strings (twin, teacher, noise-free world) does not: 0.20 at its lowest,
  as good as Practice (0.21) and read-back contrast (0.20), then 0.41 to 0.43 because the rules end sharper than the
  world's. With teacher strings interleaved the own-sample arm settles at 0.27 to 0.32.
- In context the best of 64 own candidates passes at 0.84 (0.04 for one); a twin's candidates do as well (difference
  0.005 +- 0.005); one sample of a writer with its logits x 4 passes at 0.96.
- One factor on the writer's logits per deep level, no sample at all: loss 0.58 -> 0.24. In this world the stall is
  mostly a lack of confidence in rules whose ranking is already right.
- For the README's validation section: the form of both bullets is there (positives; own check; practice in context),
  the content is not (no difference between own and foreign; in the population loss on-policy alone is the worst
  source). What is missing is a reason for a valid foreign string to be read worse than a valid own one; here every
  learner reads every valid string.

## Whose passed strings open an unwritten level (12 Dec, protocol: twenty-first addition; file `Searly_train_f`)

From S-early (level 3 unwritten), 16 seeds, 3,000 steps of 256 accepted strings. `acc_own` and `acc_clean` are the
Part C runs. "Crossing": accepted strings until `valid3` is above 0.6 (geometric evaluation grid, so ratios per seed
are 1.27, 1.61, 2.04, ...).

| arm | crossed | median crossing [range] | later than `acc_own` | strength at level 3, end | loss: lowest, end |
|---|---|---|---|---|---|
| `acc_own` | 16 / 16 | 115,200 [90,880, 146,176] | | 1.13 | 0.593, 10.9 |
| `acc_twin` (a twin frozen at its S-early) | 16 / 16 | 146,176 [115,200, 234,752] | 16 / 16 | 1.09 | 0.174 [0.145, 0.310], 0.280 |
| `acc_teacher` | 16 / 16 | 185,088 [115,200, 234,752] | 16 / 16 | 1.11 | 0.176 [0.145, 0.235], 0.280 |
| `acc_clean` | 16 / 16 | 185,088 [115,200, 234,752] | 16 / 16 | 1.11 | 0.170 [0.153, 0.226], 0.283 |
| `acc_own_mix` (plus classic wake on teacher strings) | 16 / 16 | 234,752 [185,088, 297,472] | 16 / 16 | 0.64 [0.61, 0.66] | 0.235 [0.217, 0.295], 0.257 [0.24, 0.31] |
| `acc_self2` (own check in place of the verdict) | 5 / 16 | none | 13 / 16 | 0.21 [0.00, 0.58] | 0.607, 10.8 |

| | prediction | outcome |
|---|---|---|
| F1 | `acc_twin`: opens level 3 in at least 12 of 16 seeds, median crossing between 150,000 and 235,000, later than `acc_own` in at least 13 of 16; loss lowest 0.15 to 0.30, end below 0.6 | held except the interval: the median crossing is 146,176, one grid point below it. Later than `acc_own` in 16 of 16 (median ratio 1.27) |
| F2 | `acc_teacher`: as F1 | held: 185,088, later in 16 of 16 (median ratio 1.61) |
| F3 | `acc_own_mix`: opens level 3 in at least 12 of 16, median crossing at most 235,000, strength at level 3 at the end 0.45 to 0.8, loss at the end 0.25 to 0.45 | held: 16 of 16, 234,752, 0.64, 0.257 |
| F4 | `acc_self2`: precision of the own check at most 0.5 at the start, `valid3` at most 0.5 at the end in at least 12 of 16 seeds, loss ends above its start | **failed in two parts**: the precision at the start is 0.63 (the most probable triples of the root states are valid more often than the 1/3 of chance, although the rows are nearly flat: the rule is ranked before it is written); `valid3` is at most 0.5 in 9 of 16 seeds and above 0.6 in 5. The loss ends at 10.8 (held) |

What it shows:
- At a level the learner has not written, its own passed samples open the level after fewer accepted strings than a
  twin's passed samples, the teacher's passed strings or noise-free world strings, in 16 of 16 seeds each (median
  factor 1.27 against the twin, 1.61 against the other two). At the stall (Part B) there was no such difference. The
  learner still has to choose which state stands for which rule, and its own passed samples follow its choices.
- The lead is per accepted string. Per drawn string it is the other way round: 2.7 % of own samples pass at the start,
  17 % of teacher strings, every noise-free string.
- It is paid for in coverage as in Part B: the loss of `acc_own` ends at 10.9, the three foreign arms at 0.28 after a
  lowest value of 0.17. Interleaved with teacher strings the level opens later (factor 2) and the loss ends at 0.26.
- The learner's own check cannot stand in for the verdict here as it did at the stall: it opens the level in 5 of 16
  seeds and fixes a wrong top in most of the others.

## The positives arms scored per problem (12 Dec, protocol: twenty-third addition; `verified_positives_problems.py`, file `S_problems`)

A problem is a top-level rule (9 of them), a solution any passing string that shows it. From the stall, 8 seeds,
200,000 own samples per measurement. Entropy of solutions: of the forms of the three level-2 groups among the passing
samples of a problem (ln 27 = 3.30 in the world).

| accepted strings | `acc_own`: pass rate, lowest over the problems, entropy of solutions | `acc_clean`: the same |
|---|---|---|
| 0 | 0.037, 0.035, 3.28 | 0.037, 0.034, 3.28 |
| 25,600 | 0.116, 0.109, 3.19 | 0.113, 0.109, 3.29 |
| 102,400 | 0.193, 0.187, 2.72 | 0.185, 0.181, 3.29 |
| 384,000 | 0.230, 0.221, 1.71 | 0.224, 0.220, 3.29 |
| 768,000 | 0.236, 0.223 [0.216, 0.227], 1.30 [1.09, 1.60] | 0.233, 0.229 [0.226, 0.233], 3.29 |

| | prediction | outcome |
|---|---|---|
| R1 | `acc_own` at the end: lowest pass rate over the problems at least 0.18, all 9 rules shown (entropy at least 2.1), entropy of solutions at most 2.0 | held: 0.223, 9 rules in 8 of 8 seeds (entropy 2.197), 1.30 |
| R2 | `acc_clean`: lowest pass rate at least 0.18, 9 rules, entropy of solutions at least 3.2 | held: 0.229, 9, 3.29 |

What it shows: scored per problem, own passed samples do as well as noise-free strings at every count (the pass rate
is 0.003 to 0.008 higher), and no problem is lost. The 10 nats of population loss are fewer different solutions per
problem: about 4 of 27 at the level measured.

## A top code smaller than the world's set of rules (12 Dec, protocol: twenty-second addition; `dialect_positives.py`, files `k6_*`, `k3_*`)

The learner of `judged_wake_sleep.py` with 6 or 3 states in the root group (the world has 9 top-level rules); levels 1
and 2 keep 9 states. 16 seeds per size. Exact maximum-likelihood fit of one noise-free group with K states (EM, 400
starts; mass on the 9 valid triples): 0.444 (K = 3: every state spread over three rules), 0.75 (K = 6: three states
on one rule each, three spread over two rules that share a child), 1 (K = 9). `valid3`: share of top-level triples
in own samples that are a rule (1/3 for a flat top).

Watching (classic wake-sleep, 10,240,000 teacher strings):

| | 6 root states | 3 root states |
|---|---|---|
| loss | 0.627 [0.620, 0.649] | 0.683 [0.676, 0.691] |
| `valid2` | 0.684 [0.679, 0.689] | 0.685 [0.677, 0.692] |
| `valid3` | 0.410 [0.377, 0.422] | 0.336 [0.329, 0.345] |
| root states on one rule (`top_committed`) | 3 (per seed 2, 2, 3 x 10, 4, 4, 4, 5) | 0 in 16 of 16 |
| own samples that pass | 0.032 | 0.027 |
| second own check: precision, recall | 1.00, 0.68 | 0.31, 0.07 |

Practice from that checkpoint (3,000 steps of 256 accepted strings, credit where read at levels 2 and 3, then Sleep):

| root states | arm | `valid3` at the end | states on one rule, distinct rules | own samples that pass | loss: lowest, end |
|---|---|---|---|---|---|
| 6 | `acc_own` | 0.922 [0.722, 0.979]; at least 0.9 in 8 of 16 | 6, 6 | 0.222 [0.169, 0.242] | 0.550, 11.05 |
| 6 | `acc_own_free` (no homeostasis in practice) | 0.994 [0.992, 0.996] | 6, 6 (one seed 5) | 0.264 | 0.581, 18.7 |
| 6 | `acc_twin` (frozen at its W) | 0.606 [0.564, 0.707] | 4 [3, 5] | 0.142 | 0.396, 0.571 |
| 6 | `acc_clean` | 0.608 [0.539, 0.719] | 4 [3, 4] | 0.145 | 0.388, 0.586 |
| 6 | `acc_teacher` | 0.617 [0.529, 0.718] | 4 [3, 4] | 0.146 | 0.387, 0.586 |
| 3 | `acc_own` | 0.971 [0.958, 0.978] | 3, 3 (the three rules of one class in 16 of 16) | 0.233 | 0.634, 10.2 |
| 3 | `acc_own_free` | 0.998 [0.995, 1.000] | 3, 2 [1, 3] | 0.269 | 0.663, 22.4 |
| 3 | `acc_twin` | 0.420 [0.329, 0.438] | 0 | 0.096 | 0.524, 0.689 |
| 3 | `acc_clean` | 0.405 [0.397, 0.446] | 0 | 0.100 | 0.519, 0.703 |
| 3 | `acc_teacher` | 0.410 [0.332, 0.445] | 0 | 0.102 | 0.520, 0.702 |

`acc_own` crosses `valid3` = 0.6 after 31,616 (6 states) and 64,128 (3 states) accepted strings in the median; with 3
states nothing moves for the first 28,000 accepted strings, then the three states commit within the next 30,000.

`cross`: the learner against its twin (seed ^ 1) at the same checkpoint. Own check: share of passing strings that the
second own check accepts. Best of P: the candidate with the best reader score passes.

| root states, checkpoint | own check accepts: own, twin's, noise-free world | world strings inside / outside the learner's rules | best of 1, 16, 64, 128 own candidates | the same, a twin's candidates | own minus twin at 64 (seeds above 0) |
|---|---|---|---|---|---|
| 3, W | 0.085, 0.081, 0.084 | (no rules) | 0.02, 0.24, 0.33, 0.32 | 0.03, 0.24, 0.32, 0.34 | -0.002 (7) |
| 3, after 25,600 | 0.153, 0.139, 0.139 | (no rules) | 0.06, 0.32, 0.37, 0.39 | 0.06, 0.32, 0.38, 0.37 | +0.004 (8) |
| 3, after 76,800 | 0.995, 0.105, 0.332 | 1.000, 0.000 | 0.17, 0.94, 1.00, 1.00 | 0.16, 0.67, 0.71, 0.75 | +0.263 (11) |
| 3, P (768,000) | 1.000, 0.000 [0.00, 1.00], 0.332 | 1.000, 0.000 | 0.23, 0.98, 1.00, 1.00 | 0.24, 0.71, 0.62, 0.54 | +0.383 (14) |
| 6, W | 0.691, 0.656, 0.664 | 1.000, 0.450 | 0.03, 0.30, 0.58, 0.68 | 0.03, 0.29, 0.55, 0.64 | +0.037 (14) |
| 6, after 25,600 | 0.913, 0.652, 0.664 | 1.000, 0.000 | 0.09, 0.72, 0.96, 0.98 | 0.10, 0.64, 0.90, 0.93 | +0.052 (16) |
| 6, after 76,800 | 0.982, 0.637, 0.654 | 0.987, 0.000 | 0.16, 0.88, 0.99, 0.99 | 0.16, 0.78, 0.93, 0.95 | +0.053 (14) |
| 6, P | 1.000, 0.556 [0.45, 0.80], 0.629 | 0.941, 0.000 | 0.21, 0.96, 0.99, 1.00 | 0.21, 0.89, 0.96, 0.97 | +0.033 (13) |

Twins share 0 of 3 rules in 12 of 16 seeds (all 3 in the other 4) and 4 of 6 in the median. The precision of the own
check is 1.000 on every source once the top is committed.

Stage 2, from P, 1,000 steps (256,000 accepted strings):

| root states | arm | lowest `valid3` on the way | `valid3` at the end | states on one rule at the end |
|---|---|---|---|---|
| 6 | `acc_own` | 0.913 | 0.920 [0.722, 0.982] | 6 in 16 of 16 |
| 6 | `acc_clean` | 0.490 [0.368, 0.599] | 0.518 [0.387, 0.719] | 3 [0, 6] |
| 6 | `acc_twin` (frozen at its P; another set of rules in 16 of 16) | 0.534 [0.406, 0.701] | 0.730 [0.557, 0.976]; at least 0.9 in 4 | 6 [4, 6] |
| 3 | `acc_own` | 0.964 | 0.972 [0.963, 0.977] | 3 in 16 of 16 |
| 3 | `acc_clean` | 0.335 [0.329, 0.359] | 0.395 [0.329, 0.437] | 0 in 16 of 16 |
| 3 | `acc_twin` (another set of rules in 12 of 16) | 0.352 [0.309, 0.368] | 0.961 [0.947, 0.976] | 3 in 12 of 12 |

| | prediction | outcome |
|---|---|---|
| S1 | Watching: `valid2` within 0.03 of 0.685 in at least 12 of 16 seeds, both sizes | held: 16 of 16, both |
| S2 | Watching: `valid3` 0.37 to 0.45 (6 states) and 0.33 to 0.39 (3 states); 2 to 4 of 6 states on one rule (median 3), at most 1 of 3 | held: 0.410 (all 16 seeds inside), 0.336 (14 of 16 inside, two at 0.329); 3 (15 of 16 between 2 and 4), 0 |
| P1 | every source: strength at level 2 at least 0.95 after 100,000 accepted strings | held: 1.07 to 1.16 in every arm |
| P2 | `acc_own`: `valid3` at least 0.9 and `top_share` at least 0.9 at the end in at least 12 of 16 seeds, both sizes; `acc_own_free` at least as often | **failed for `acc_own` with 6 states**: every state is on one rule (`top_share` at least 0.9 in 16 of 16) but `valid3` is at least 0.9 in 8 of 16 seeds only (homeostasis asks for equal use of the children's states, which six arbitrary rules do not give; the 8 seeds whose rules lie in two classes are the ones above 0.9). Held with 3 states (16 of 16) and for `acc_own_free` (16 of 16, both sizes) |
| P3 | `acc_clean`, `acc_teacher`, `acc_twin`: `valid3` at the end at most 0.80 (6) and 0.50 (3) in at least 12 of 16; at most 4 of 6 and 1 of 3 states on one rule | held: 16 of 16 for every arm and size; states on one rule at most 4 in 12 to 16 of 16 seeds (6 states), 0 (3 states) |
| P4 | pass rate at the end: `acc_own` at least 0.2, foreign arms at most 0.21 (6) and 0.13 (3); loss of `acc_own` ends above its start in at least 12 of 16, foreign arms have their lowest loss below their start | held: 0.222 and 0.233; 0.142 to 0.146 and 0.096 to 0.102; 16 of 16; lowest loss 0.39 (6) and 0.52 (3) against 0.63 and 0.68 at the start |
| X1 | at P the own check accepts at least 0.9 of own passing samples, at least 0.8 of passing foreign strings inside the learner's rules, at most 0.2 of those outside; accepted share of world strings within 0.1 of rules / 9 | held: 1.000; 0.92 to 0.94 (6) and 1.000 (3); 0.000. The share of world strings is within 0.1 of rules / 9 in 16 of 16 seeds (3 states: 0.332) and 10 of 16 (6 states: 0.629 against 0.667) |
| X2 | best of 64: at W own and twin within 0.03; at M100 or M300 own above twin by at least 0.05 in the median and in at least 12 of 16 seeds; at P at most 0.05 | **failed in three parts**. At W with 6 states the difference is +0.037 (three states are already on one rule). With 3 states the difference after 76,800 strings is +0.263 but in 11 of 16 seeds (after 25,600 the top is not committed yet and the difference is +0.004). At P with 3 states the difference has not gone: +0.383 at 64 candidates and +0.457 at 128. Held: 3 states at W (-0.002), 6 states mid-practice (+0.052 in 16 of 16) and at P (+0.033) |
| Q1 | stage 2: `acc_own` keeps `valid3` at least 0.9; `acc_clean` and a twin with other rules bring it below 0.85 (6) and 0.6 (3) within 1,000 steps in at least 12 of 16 seeds | held: `acc_own` 0.920 and 0.972 (with 6 states the 8 seeds that started below 0.9 stay there); `acc_clean` below in 16 of 16, both sizes; `acc_twin` below in 16 of 16 and 12 of 12. Not predicted: with a practiced twin's samples `valid3` comes back, to 0.961 in 12 of 12 seeds (3 states) and to 0.730 (6 states) |

What it shows:
- Watching leaves a small top where maximum likelihood puts it: spread over several rules per state, so that the
  learner writes mixtures of rules that are no rule (0.41 and 0.34 of its top-level triples are rules; with the
  token noise removed the best fit is 0.75 and 0.44). This is the best any learner that fits teacher strings by
  likelihood can do with these states, whatever its reader.
- Passed own samples take every root state to one rule (0.92 and 0.97 of top-level triples are rules, 0.99 and 1.00
  without homeostasis), in 16 of 16 seeds for both sizes. The same number of passed strings from the teacher, from
  the noise-free world or from a twin of equal stage leaves the top spread out (0.61 and 0.41), in 16 of 16 seeds.
  Own samples then pass 7 to 9 times as often as after Watching; with a foreign source about 4 times.
- The committed learner reads valid strings by its own rules: its own check accepts all of its own passing samples,
  the share of valid world strings that show one of its rules (rules / 9), and of a twin's passing samples those that
  share a rule (none for most twins with 3 states). It never accepts a failing string.
- In context: with its own candidates the best of 64 passes always; with a twin's candidates 0.62 (3 states) and
  0.96 (6 states). With 3 states more twin candidates make it worse beyond 16: the learner's score prefers twin
  strings whose top looks like its own rules, and for a twin with other rules those are the twin's errors.
- The price. The committed learner writes 6 or 3 of the 9 top-level rules and nothing else (with 3 states one class
  of the three): population loss 10 to 22 nats. Counted per top-level rule it covers 6/9 x 0.92 = 0.61 and
  3/9 x 0.97 = 0.32 of the world's rules, no more than the spread-out learner (0.61, 0.41). What own samples buy is
  the share of the learner's samples that are valid, not the number of things it can write.
- Foreign positives undo the commitment: 256,000 noise-free world strings bring the top back to the spread-out fit.
  A practiced twin's passing samples first undo it (down to chance with 3 states) and then build a top of their own.

## Problems, and the own check on the small top (12 Dec, protocol: twenty-fourth addition; files `k3c_W_watch`, `k3c_W_train`, `k{6,3}_W_train_self2`)

(a) With problems. The problem is the class of the root (3 problems), given with every string; the root has one state
per problem and is never read; the verdict also asks that a string shows the class of its problem. The world has three
rules per problem. `top_right`: the root's mass on the three rules of the problem's class (1/9 for a flat row);
`solve`: an own sample passes every check and shows its problem's class (at most 0.26, the limit set by the token
rows); `solve_min`: the lowest of the three problems. 16 seeds.

| | `top_right` | `solve` | `solve_min` | loss: lowest, end |
|---|---|---|---|---|
| after Watching (10,240,000 teacher strings) | 0.111 [0.111, 0.111] | 0.009 [0.008, 0.010] | 0.009 | 0.683 |
| `acc_own` | 0.982 [0.648, 0.988]; at least 0.9 in 11 of 16 | 0.235 [0.156, 0.242] | 0.219 [0.000, 0.232]; at least 0.2 in 10 | 0.642, 17.2 |
| `acc_own_free` (no homeostasis in practice) | 0.997 [0.996, 0.998] | 0.264 [0.255, 0.273] | 0.257 [0.251, 0.270] | 0.671, 21.1 |
| `acc_twin` (frozen at its W) | 0.112 [0.111, 0.112] | 0.026 | 0.025 | 0.527, 0.706 |
| `acc_clean` | 0.111 [0.111, 0.112] | 0.027 | 0.026 | 0.523, 0.717 |
| `acc_teacher` | 0.111 [0.111, 0.111] | 0.026 | 0.026 | 0.522, 0.714 |

`acc_own_free` has `top_right` above 0.9 after 28,000 accepted strings in the median. With homeostasis the median
learner has two of its three problems committed from 115,000 to 478,000 accepted strings and the third only at the
end; in 5 of 16 seeds one problem is still unsolved.

(b) The second own check in place of the verdict (`acc_self2` from W, 16 seeds, 768,000 accepted strings):

| root states | `valid3` at the end | states on one triple (`top_share` at least 0.9) | precision of the check: start, end | lowest precision at least 0.9 |
|---|---|---|---|---|
| 6 | 0.727 [0.604, 0.876] | 16 of 16 | 1.00, 0.86 [0.64, 1.00] | 6 of 16 seeds |
| 3 | 0.337 [0.004, 0.661] | 11 of 16 | 0.47, 0.25 [0.00, 0.67] | 0 of 16 |

| | prediction | outcome |
|---|---|---|
| L1 | Watching with problems: `top_right` within 0.03 of 0.111, `valid3` within 0.03 of 0.333, `solve` below 0.015, in at least 14 of 16 seeds | held: 16 of 16 (0.111, 0.333, 0.009) |
| L2 | at the end `top_right` at least 0.9 in at least 12 of 16 seeds; `solve_min` at least 0.2 (`acc_own_free`, at least 14 of 16) and at least 0.15 (`acc_own`, at least 12 of 16) | held for `acc_own_free` (16 of 16, 16 of 16). **Failed for `acc_own` by one seed each**: 11 of 16 and 11 of 16. One rule per class cannot use the children's states equally (no choice of one form per class makes the classes of all three children uniform), so homeostasis works against the commitment, as the prediction said it might |
| L3 | `acc_clean`, `acc_teacher`, `acc_twin`: `top_right` at most 0.2 and `solve` at most 0.05 at the end in at least 14 of 16 seeds | held: 16 of 16 each (0.111, 0.026) |
| L4 | population loss: the own arms end above their start; the foreign arms have their lowest loss below their start | held: 16 of 16 in every arm |
| T1 | `acc_self2`, 6 states: precision of the check at least 0.9 at every evaluation, `top_share` at least 0.9 and `valid3` at least 0.8 at the end, each in at least 12 of 16 seeds | **failed in two parts**: every state goes to one triple (16 of 16), but the precision stays above 0.9 in 6 of 16 seeds and `valid3` is at least 0.8 in 2 of 16 (0.727). A state spread over two rules that share a child has four most probable combinations of its other two children, two of them no rule; the check accepts whichever the state's most probable choices give, so part of the states commit to a triple that is no rule |
| T2 | `acc_self2`, 3 states: `valid3` at most 0.6 at the end in at least 10 of 16 seeds | held: 11 of 16 (6 of them at or below 0.1: the top commits to triples that are no rule) |

What it shows:
- With the problem given, teacher strings leave the top exactly flat however many there are: for one state that
  writes its children independently, the best fit to three rules is the product of their marginals, which is uniform.
  The learner then solves a problem 0.9 % of the time, and 2.6 % after 768,000 passed foreign strings of any kind
  (level 2 sharpens, the top stays flat).
- Its own passed samples commit every problem to one rule: 26 % solved, the limit set by the token rows, for every
  problem in 16 of 16 seeds without homeostasis. No problem is lost: the choice is among ways of solving it. The
  population loss ends at 17 to 21 nats (two of the three rules per problem are no longer written).
- The learner's own check cannot make the choice. It keeps a commitment once made (precision 1.000 after practice,
  twenty-second addition), but where a state is undecided it accepts combinations that are no rule. The verdict has
  to come from outside the learner, or from a level of the learner that is already right.

## What in a passed own sample is special (12 Dec, protocol: twenty-fifth addition; files `k{6,3}_W_train_controls`, `k3c_W_train_controls`, `k{6,3}_P_train_forms`)

On paper (protocol): the step on passed own samples is the step on passed foreign strings weighted by the learner's
own probability of them. Two foreign sources that have one of the two properties of the learner's own law each, given
to the learner at W (768,000 accepted strings, 16 seeds):
- `acc_twin_P`: the passed samples of a twin that has practiced (frozen at its P). Narrow, but not the learner's choices.
- `acc_teacher_self`: teacher strings that pass the verdict and the learner's second own check. Broad, but selected by
  the learner.

The rows of `acc_own` and `acc_teacher` are those of the twenty-second addition. Crossing: accepted strings until
`valid3` is above 0.6.

| root states | arm | `valid3` at the end | states on one rule | crossing | crossing relative to `acc_own` of the seed | loss: lowest, end |
|---|---|---|---|---|---|---|
| 6 | `acc_own` | 0.922 [0.722, 0.979] | 6 | 31,616 [22,016, 35,328] | | 0.550, 11.05 |
| 6 | `acc_twin_P` | 0.909 [0.701, 0.972]; at least 0.9 in 8 of 16 | 6 (one seed 4) | 12,160 [5,376, 90,880] | 0.38; earlier in 12, later in 2 | 0.627, 11.01 |
| 6 | `acc_teacher_self` | 0.685 [0.672, 0.975]; at least 0.8 in 5 | 6 in 16 of 16 | 17,408 [8,448, 56,576] | 0.62; earlier in 15 | 0.540, 0.952 |
| 6 | `acc_teacher` | 0.617 [0.529, 0.718] | 4 [3, 4] | (0.6 is where it ends) | | 0.387, 0.586 |
| 3 | `acc_own` | 0.971 [0.958, 0.978] | 3 | 64,128 [22,016, 115,200] | | 0.634, 10.2 |
| 3 | `acc_twin_P` | 0.963 [0.954, 0.969] | 3 in 16 of 16 | 10,752 [5,376, 35,328] | 0.17; earlier in 16 of 16 | 0.683, 9.95 |
| 3 | `acc_teacher_self` | 0.762 [0.330, 0.982]; at least 0.9 in 6 | 3 in 9 seeds; in the other 7 no string was ever accepted | 71,680 [8,448, never] | earlier in 6, later or never in 9 | 0.682, 3.66 |
| 3 | `acc_teacher` | 0.410 [0.332, 0.445] | 0 | never | | 0.520, 0.702 |

The rules the learner ends on with `acc_twin_P` are the twin's: all three in 16 of 16 seeds (3 states), all six in
15 of 16 (6 states; the last seed has four states on a rule, all four the twin's). With 6 states the seeds are
again split by the classes of the rules: with `acc_twin_P` the 8 seeds whose rules lie in two classes end at 0.96 to
0.97 and the 8 with three classes at 0.70 to 0.86 (as their twins do); with `acc_teacher_self` the rules lie in three
classes in 15 of 16 seeds (0.67 to 0.85) and in two in one (0.97). `acc_teacher_self` was not run without
homeostasis.

With problems (16 seeds; the twin is the learner of `acc_own` at its P, which has every problem committed in 11 of
16 seeds). Accepted strings until `top_right` is above 0.9: median over all seeds, a seed that never gets there
counted as never.

| arm | `top_right` at the end | `solve_min` at the end | accepted strings until `top_right` > 0.9 |
|---|---|---|---|
| `acc_own` | 0.982 [0.648, 0.988]; at least 0.9 in 11 of 16 | 0.219 [0.000, 0.232] | 686,976 (never in 5) |
| `acc_own_free` | 0.997 [0.996, 0.998] | 0.257 [0.251, 0.270] | 22,016 [17,408, 56,576] |
| `acc_twin_P` | 0.974 [0.647, 0.984]; at least 0.9 in 11 of 16, the 11 seeds whose twin is | 0.229 [0.000, 0.238]; at least 0.2 in 11 | 71,680 (never in 3); earlier than `acc_own` in 13 of 16 |
| `acc_teacher_self` | 0.111 [0.111, 0.657] | 0.008 [0.000, 0.024] | never |

`acc_teacher_self` with problems: in 9 of 16 seeds no teacher string was ever accepted and the top stays flat; in
the other 7 one row (2 seeds) or two rows (5 seeds) commit to a rule and the third never does.

Stage 2 with the rules stored (`acc_twin` from P, as in the twenty-second addition; the rerun gives the stored run's
`valid3` in 16 of 16 seeds): the rules the learner ends on are the twin's. 3 states: all three in 16 of 16 seeds (in
4 of them the twin had the learner's rules to begin with). 6 states: all six in 11 seeds, four or five in the other 5.

Draws per accepted string. The training rows count draws in whole chunks of 4,096, so the rates are taken from the
`cross` files (the learner after own practice) instead. At P an own sample passes with probability 0.220 (6 states)
and 0.234 (3 states); a teacher string passes the verdict and the own check with probability 0.165 x 0.616 = 0.102
and 0.165 x 0.335 = 0.055. At W with 6 states: 0.033 for own samples, 0.109 for teacher strings.

| | prediction | outcome |
|---|---|---|
| N1 | `acc_twin_P`. 3 states: `valid3` at least 0.9 at the end and the three rules the twin's in at least 12 of 16 seeds; median crossing at most 1.3 times that of `acc_own`. 6 states: `valid3` above `acc_teacher` of the seed in at least 12 of 16 and at least 0.8 in at least 8 | held: 16 of 16 and 16 of 16; crossing 10,752 against 64,128 (ratio 0.17). 6 states: 16 of 16 and 9 of 16 |
| N2 | `acc_teacher_self`. 6 states: `top_share` at least 0.9 in at least 12 of 16 seeds, `valid3` at least 0.8 in the median and above `acc_teacher` of the seed in at least 12 of 16. 3 states: at least one state committed in at least 12 of 16, `valid3` above `acc_teacher` of the seed in at least 12 of 16, at least 0.9 in fewer than 8 | **failed in three parts**. 6 states: every state goes to one rule (16 of 16) and `valid3` is above `acc_teacher` in 16 of 16, but its median is 0.685. 3 states: states commit in 9 of 16 seeds and `valid3` is above `acc_teacher` in 9 of 16; in the other 7 the own check never accepts a teacher string (the case the protocol names: the most probable triple of every state is no rule). Held: at least 0.9 in 6 |
| N3 | at the end `acc_own` accepts at least 0.2 of its draws, `acc_teacher_self` at most 0.13 (6 states) and 0.07 (3); in the first 100 steps the other way round for 6 states (own below 0.06, teacher strings above 0.08) | first part held as evaluated at P of own practice (0.220 against 0.102; 0.234 against 0.055: own samples are 2.2 and 4.3 times cheaper per accepted string). **Second part failed as stated**: at W own samples pass at 0.033 against 0.109, but own practice has reached 0.092 after 100 steps |
| N4 | stage 2 with a practiced twin's passed samples: the rules at the end are the twin's, all three in at least 12 of 16 seeds (3 states), at least 4 of 6 in at least 12 of 16 (6 states) | held: 16 of 16 and 16 of 16 |
| N5 | with problems. `acc_twin_P`: `top_right` at least 0.9 and `solve_min` at least 0.2 at the end in at least 12 of 16 seeds. `acc_teacher_self`: `top_right` at most 0.5 in at least 12 of 16 | **failed by one seed in both parts**: 11 of 16 (the learner copies its twin, and the twin has every problem committed in 11 seeds: L2), and 11 of 16 (5 seeds have two of three rows on a rule, 0.54 to 0.66) |

What it shows:
- Nothing in a passed own sample is special except the law it is drawn from. A source that sits on one rule per state
  commits a blank top whoever it comes from: a twin that has already practiced does it with a sixth of the accepted
  strings own practice needs (3 states, 16 of 16 seeds; 0.38 with 6 states), and the learner then writes the twin's
  rules, not rules of its own. Own samples are slower because their law is flat at first and narrows only as the
  learner commits.
- The teacher's strings commit the top as well once the learner selects among them by its own check, but only where
  the check has a preference to select by: with 6 states (three are on a rule after Watching) every state commits in
  16 of 16 seeds; from a flat row (3 states, or one row per problem) it starts in 9 and 7 of 16 seeds only, because a
  row whose most probable triple is no rule accepts nothing. Own practice starts in 16 of 16.
- So own sampling is one way to a narrow source of valid strings, and the one that needs neither another learner
  that has already practiced nor a second look at every teacher string. Once the learner has committed it is also
  the cheapest per accepted string (2.2 and 4.3 times fewer draws than selected teacher strings).
- Where the learner has already made its choices, a practiced twin's passed samples are the worst source for a
  while: they take the top down (to chance with 3 states) and then replace the learner's rules by the twin's.

## The own share at which a state commits (12 Dec, protocol: twenty-sixth addition; file `k3c_W_train_mix`)

The learner with problems from W; 3,000 steps of 512 strings, a share of them own samples that pass the verdict and
show their problem's class (as many per problem), the rest teacher strings with their problems; no homeostasis during
practice; 8 seeds. On paper: `w <- alpha w^m / sum_b w_b^m + (1 - alpha) / n` for a state with m children and n rules
for its problem, flat below alpha = 1/m. Loss after Watching: 0.682.

| own share | `top_right` at the end | on paper (m = n = 3) | `solve_min` | loss at the end |
|---|---|---|---|---|
| 0.125 | 0.112 [0.111, 0.112] | 0.111 | 0.010 [0.009, 0.011] | 0.663 |
| 0.25 | 0.111 [0.111, 0.112] | 0.111 | 0.012 [0.011, 0.013] | 0.618 |
| 0.375 | 0.140 [0.135, 0.142] | 0.171 | 0.019 [0.018, 0.020] | 0.656 |
| 0.5 | 0.241 [0.236, 0.253] | 0.282 | 0.040 [0.035, 0.043] | 0.803 |
| 0.75 | 0.568 [0.562, 0.576] | 0.577 | 0.110 [0.105, 0.116] | 1.499 |
| 1 | 0.997 [0.996, 0.998] | 1 | 0.262 [0.252, 0.273] | 23.3 |

Every share is within 0.03 of its end value after about 56,000 strings (share 1: 0.85 after 13,000).

| | prediction | outcome |
|---|---|---|
| M1 | `top_right` at the end within 0.05 of 0.111 for shares 0.125 and 0.25, at least 0.95 for share 1, each in at least 7 of 8 seeds | held: 8 of 8 each |
| M2 | medians within 0.06 of 0.171, 0.282, 0.577 for shares 0.375, 0.5, 0.75; increasing with the share from 0.25 on in at least 7 of 8 seeds | held: 0.140, 0.241, 0.568 (0.031, 0.041 and 0.009 below the curve); 8 of 8 |
| M3 | `solve_min` at least 0.2 for share 1 in at least 7 of 8 seeds, at most 0.05 for shares 0.125 and 0.25, increasing in the median in between | held: 8 of 8; 0.010 and 0.012; 0.019, 0.040, 0.110 |
| M4 | loss at the end within 0.25 of its value after Watching for shares 0.125 and 0.25; increasing with the share from 0.375 on; above 5 nats only for share 1 | held |

What it shows:
- There is a threshold in the own share, at one over the number of children that have to agree, as on paper: with a
  quarter of the positives the learner's own the top is flat at the end of the run (1.5 million strings); from three
  eighths on it commits in part, by about the amount the fixed point gives. The measured values lie 0.03 to 0.04 below the curve at
  0.375 and 0.5 (a guess, not measured: where the teacher's share keeps level 2 blurred, a few percent of the
  children of an own sample are misread).
- No share in the scan has both: the problems solved grow with the share (0.04, 0.11, 0.26 per problem at 0.5, 0.75,
  1) and so does the population loss (0.80, 1.50, 23 nats). The loss jumps between 0.75 and 1, where the last teacher
  strings go; shares between were not run.

## A verdict the learner has learned: a memory of the triples it has read in teacher strings (12 Dec, protocol: twenty-seventh addition; files `k{3,6}_W_train_mem`, `k3c_W_train_mem`)

Arm `acc_own_mem`: own samples under a verdict from memory in place of the token verdict. At W the learner reads
200,000 teacher strings with its most probable states and counts the triple of child states of every group (per
problem at the root, where problems are given); a triple is known if it was read more often than a uniform draw of
triples would give; a string passes if the triple of every group is known. The memory is kept through practice; no
homeostasis during practice; 16 seeds; 768,000 accepted strings. Precision: of the strings the memory passes, the
share that passes the token verdict (and shows the class of its problem); recall: of those, the share the memory
passes.

| | 3 root states | 6 root states | with problems |
|---|---|---|---|
| known triples per table at W, levels 1, 2 (valid: 9, 243) | 9, 243 in 16 of 16 | 9, 243 in 16 of 16 | 9, 243 in 16 of 16 |
| known triples at the top at W (valid: 243; 81 per problem) | 274 [260, 295] | 280 [250, 307] | 136 [123, 156] |
| own samples at W: precision, recall | 0.884 [0.829, 0.933], 1.000 | 0.904 [0.820, 0.975], 1.000 | 0.589 [0.533, 0.655], 1.000 |
| teacher strings at W: precision, recall | 0.993, 1.000 | 0.992, 1.000 | 0.988, 1.000 |
| accepted strings until the precision on own samples is below 0.5 | 7,552 (never in 2 seeds) | 221,824 (never in 4) | 2,048 (16 of 16) |
| end of practice: `valid3` (problems: `top_right`) | 0.001 [0.000, 0.999]; at least 0.9 in 2 of 16 | 0.487 [0.173, 0.989]; at least 0.9 in 2 | 0.000 [0.000, 0.333]; at least 0.9 in 0 |
| end: own samples that pass the memory, that pass the token verdict | 0.267, 0.0002 | 0.265, 0.127 | 0.267, 0.000 |
| end: noise-free world strings the memory passes | 0.41 [0.18, 0.61] | 0.10 [0.07, 0.23] | 0.30 [0.09, 0.50] |
| end: population loss | 21.6 | 18.6 | 21.7 |

With 3 states `valid3` ends at 0, 1/3, 2/3 or 1: every root state has gone to one triple the memory knows, a rule or
not (all three on rules in 2 seeds, none in 9). The two seeds with 6 states that end above 0.9 are the two whose
memory was most precise at W (0.975 and 0.956). `valid2` ends at 0.997 in every arm: levels 1 and 2, where the memory
is exact, are written right.

Looked at after the fact (seeds 0 and 5): the invalid triples the memory knows sit on a few states of each child (for
3 states, seed 0: 30 of 32 on three of the nine states of the first child), the states the reader gives most often
when it misreads. And the memory itself does not go stale in ordinary practice where the committed learner keeps
writing every state: read by the reader after practice under the token verdict, the memory of W has precision 0.997
and recall 1.000 on that learner's own samples (3 states). With problems, where the committed learner stops writing
part of the children's states, the same memory passes only 0.27 to 0.29 of noise-free world strings after practice:
the reader no longer reads the states the writer has stopped writing.

| | prediction | outcome |
|---|---|---|
| K1 | at W, on own samples and on teacher strings: precision at least 0.95 and recall at least 0.8 in at least 12 of 16 seeds, for 3 and 6 states and with problems | **failed for own samples**: precision at least 0.95 in 0, 2 and 0 of 16 seeds (0.884, 0.904, 0.589); recall 1.000. Held for teacher strings (16 of 16 each) and at levels 1 and 2, where the memory is exact. At the top the reader after Watching puts only half of the teacher's triples on valid ones (0.857 if it read without error), and single invalid triples come out above the uniform rate: the risk the protocol named |
| K2 | practice with the memory: `valid3` at least 0.9 at the end in at least 12 of 16 seeds (3 and 6 states); with problems `top_right` at least 0.9 and `solve_min` at least 0.2 in at least 12 of 16; precision on own samples at least 0.9 at every evaluation in at least 12 of 16 | **failed in every part**: 2, 2 and 0 of 16 seeds; the precision stays above 0.9 in 0, 2 and 0. My argument on paper, that a state on a rule no longer writes the triples the memory gets wrong and so a leaky memory corrects itself, was wrong: the root goes to the wrong triples themselves |
| K3 | at the end the memory still passes at least 0.8 of noise-free world strings | **failed**: 0.41, 0.10 and 0.30. The reader has followed the writer, and the memory, which is in the reader's states of W, no longer fits what it reads |

What it shows:
- A verdict the learner has learned by counting what it reads in teacher strings is exact where it reads well (levels
  1 and 2) and wrong on about a tenth of the top-level triples it knows, where it reads worst.
- Practice does not average over those errors, it finds them. Within 8,000 accepted strings (3 states) most of what
  the memory passes is no rule, and at the end the learner writes strings its memory passes as often as the token
  rows allow (0.27) and the token verdict almost never. A verdict that is right on 88 % of what it passes at the
  start is not enough; in the two seeds where it was right on 96 and 98 % the learner did commit to rules.
- So the commitment by own passed samples needs a verdict that is exact where the choice is made. The outside verdict
  is; the learner's own check is not (T1, T2); this memory is not.

## The memory with another threshold (12 Dec, protocol: twenty-eighth addition, a repair after K1 to K3 had failed; files `k{3,6}_W_train_mem2`, `k3c_W_train_mem2`)

Arm `acc_own_mem2`: as `acc_own_mem`, with a triple known if it was read at least half as often as the most frequent
triple of its table. The threshold was chosen after looking at the top tables of seeds 0 and 5, so the other 14
seeds are the test. 16 seeds, 768,000 accepted strings, no homeostasis during practice.

| | with problems | 3 root states | 6 root states |
|---|---|---|---|
| known triples at the top at W (valid: 81 per problem; 243) | 81 in 16 of 16 seeds | 276 [259, 311] | 285 [250, 316] |
| own samples at W: precision, recall | 1.000, 1.000 in 16 of 16 | 0.880 [0.776, 0.939], 1.000 | 0.886 [0.814, 0.944], 1.000 |
| end of practice: `top_right` (`valid3` without problems) | 0.997 [0.995, 0.998]; at least 0.9 in 16 of 16 | 0.001; below 0.6 in 12 of 16, at least 0.9 in 2 | 0.335 [0.025, 0.502]; below 0.6 in 16 of 16 |
| `solve_min` at the end | 0.260 [0.248, 0.267]; at least 0.2 in 16 of 16 | | |
| accepted strings until `top_right` > 0.9 | 22,016 [17,408, 44,544] (token verdict, `acc_own_free`: 22,016 [17,408, 56,576]) | | |
| lowest precision on own samples over practice | 0.977 [0.975, 0.984] | 0.000 | 0.322 |
| end: own samples that pass the memory, that pass the token verdict | 0.270, 0.264 | 0.267, 0.000 | 0.266, 0.085 |
| end: noise-free world strings the memory passes | 0.023 [0.010, 0.044] | 0.36 | 0.09 |
| end: population loss | 20.6 | 21.5 | 18.9 |

| | prediction | outcome |
|---|---|---|
| K4 | at W with problems: precision at least 0.98 and recall at least 0.9 on own samples in at least 14 of 16 seeds; without problems precision below 0.95 in at least 12 of 16 seeds for 3 and for 6 states | held: 16 of 16 (1.000, 1.000; exactly the 81 valid triples per problem in every seed); 16 of 16 and 16 of 16 (0.880, 0.886) |
| K5 | with problems: `top_right` at least 0.9 and `solve_min` at least 0.2 at the end in at least 12 of 16 seeds | held: 16 of 16 (0.997, 0.260), after as many accepted strings as under the token verdict |
| K6 | without problems `valid3` below 0.6 at the end in at least 10 of 16 seeds, for 3 and for 6 states | held: 12 of 16 and 16 of 16 |

What it shows:
- With the problem given, the learner's count of what it has read in teacher strings is an exact verdict at the top
  (the label puts the valid mass of a table on 81 triples, 2.8 to 4.9 times the uniform rate, against at most 1.7
  for an invalid one), and practice under it commits every problem in 16 of 16 seeds, as fast and as far as under the
  token verdict. No outside judge and no teacher string is used during practice. This is the case in which the
  learner recognizes its own passing samples by itself and improves on them.
- Without problems no threshold makes the memory exact, and practice again goes to triples the memory wrongly knows.
  The learned verdict works where it is exact and is exploited where it is not.
- The memory is in the reader's states, and the reader follows the writer. At the end it passes the learner's own
  valid samples (0.270 against 0.264 by the token verdict) and 2 % of noise-free world strings: the committed learner
  has stopped writing most states of the children, and its reader has stopped reading them. Its precision on own
  samples falls slowly (1.000 to 0.978 over 768,000 strings); the run does not say where that ends.

## Reading of teacher strings over practice (12 Dec, analysis of the stored rows; nothing was predicted)

`read_l`: fidelity of the class the learner reads at level l from held-out teacher strings (1: always right, 0:
chance), at the checkpoint and at the end of practice; medians over 16 seeds. The top level is left out for the small
tops (a top with fewer states than rules reads no class).

| learner, checkpoint | positives | `read1` | `read2` | `read3` |
|---|---|---|---|---|
| complete code, stall | own samples | 0.850 -> 0.850 | 0.624 -> 0.631 | 0.261 -> 0.332 |
| complete code, stall | teacher strings that pass (twin's, noise-free: the same) | 0.850 -> 0.850 | 0.624 -> 0.652 | 0.260 -> 0.385 |
| complete code, unwritten level | own samples | 0.850 -> 0.850 | 0.621 -> 0.628 | 0.013 -> 0.130 |
| complete code, unwritten level | teacher strings that pass | 0.850 -> 0.850 | 0.621 -> 0.651 | 0.014 -> 0.383 |
| 3 root states | own samples, homeostasis | 0.850 -> 0.850 | 0.624 -> 0.630 | |
| 3 root states | own samples, no homeostasis | 0.850 -> 0.229 | 0.624 -> 0.035 | |
| 3 root states | teacher strings that pass | 0.850 -> 0.850 | 0.625 -> 0.652 | |
| 6 root states | own samples, homeostasis | 0.850 -> 0.850 | 0.624 -> 0.628 | |
| 6 root states | own samples, no homeostasis | 0.850 -> 0.495 | 0.624 -> 0.153 | |
| with problems | own samples, homeostasis | 0.850 -> 0.850 | 0.624 -> 0.189 | |
| with problems | own samples, no homeostasis | 0.850 -> 0.306 | 0.622 -> 0.049 | |
| with problems | own samples under the memory (second threshold), no homeostasis | 0.851 -> 0.361 | 0.624 -> 0.076 | |
| with problems | teacher strings that pass | 0.850 -> 0.851 | 0.624 -> 0.653 | |

What it shows:
- Own passed samples do not improve the reading of teacher strings where the learner has to choose. With homeostasis
  it stays where it was at level 2 (with problems it falls to 0.19); passed teacher strings raise it a little.
- Without homeostasis the learner narrows at every level: it ends writing few states of every group, its reader
  follows it in Sleep, and teacher strings are read near chance at level 2 and badly at level 1. The arms without
  homeostasis are the ones in which every seed commits, so the cleanest commitment comes with the loss of the
  reader. The runs under the learned verdict are of this kind.
- With the complete code own samples improve the reading of the top level less than passed foreign strings do (0.33
  against 0.38 at the stall, 0.13 against 0.38 at the unwritten level).

## Are the samples of the practiced learner still like teacher strings on the surface? (12 Dec, protocol: twenty-ninth addition; `dialect_surface.py`, files `*_surface*`, `k*_W_train_end*`, folder `dialect_positives_b10`)

Statistic, as in the earlier note: the squared distance between the frequency vectors of N = 200,000 own samples and
N teacher strings, over the same distance between two sets of N teacher strings (1: not told apart at this N), for
single tokens and for all 351 pairs of tokens. For the positives of the arms: 50,000 passed strings per set.
Distance of a pair table: total-variation distance between the own and the teacher's joint frequencies of two
tokens; two sets of teacher strings give 0.0035 in the mean over the pairs and 0.0064 for the largest. Medians
[quartiles] over 16 seeds. Checkpoints of `acc_own` (homeostasis) after 100, 300 and 3,000 steps of 256 accepted
strings; the last row of each learner is the end of `acc_own_free`.

| learner | practice on own passed samples | single tokens | pairs of tokens | pairs, passed own against passed teacher strings | pairs, a twin's samples against own | distance of a pair table, mean | largest |
|---|---|---|---|---|---|---|---|
| 3 root states | after Watching | 1.62 [1.35, 1.77] | 1.40 [1.27, 1.45] | 1.47 [1.25, 1.65] | 1.73 [1.63, 1.95] | 0.0037 [0.0036, 0.0038] | 0.0083 [0.0077, 0.0093] |
| 3 root states | 100 steps | 2.73 [2.49, 3.39] | 3.41 [3.11, 4.03] | 2.51 [2.23, 2.85] | 6.13 [5.29, 7.45] | 0.0060 [0.0057, 0.0063] | 0.019 [0.019, 0.022] |
| 3 root states | 300 steps | 4.34 [3.80, 4.69] | 36.7 [29.3, 44.1] | 17.7 [15.6, 22.3] | 68.6 [58.9, 88.8] | 0.019 [0.017, 0.021] | 0.065 [0.060, 0.078] |
| 3 root states | 3,000 steps | 6.29 [5.20, 11.0] | 601 [575, 684] | 214 [207, 248] | 1,247 [1,156, 1,296] | 0.077 [0.076, 0.082] | 0.237 [0.220, 0.264] |
| 3 root states | 3,000 steps, no homeostasis | 73,072 [61,079, 78,955] | 56,021 [52,803, 68,326] | 16,897 [15,010, 19,214] | 112,756 [101,410, 145,821] | 0.734 [0.710, 0.749] | 0.848 [0.839, 0.854] |
| 6 root states | after Watching | 1.64 [1.34, 1.77] | 1.36 [1.27, 1.46] | 1.45 [1.33, 1.51] | 1.75 [1.66, 1.86] | 0.0037 [0.0036, 0.0038] | 0.0081 [0.0074, 0.0092] |
| 6 root states | 100 steps | 3.39 [2.84, 3.68] | 4.29 [3.95, 4.63] | 10.1 [7.43, 11.6] | 7.83 [6.77, 8.37] | 0.0066 [0.0064, 0.0068] | 0.022 [0.019, 0.025] |
| 6 root states | 300 steps | 7.59 [3.68, 13.1] | 48.8 [45.0, 57.9] | 41.9 [31.0, 52.0] | 93.3 [81.2, 117] | 0.022 [0.021, 0.025] | 0.077 [0.067, 0.088] |
| 6 root states | 3,000 steps | 20.3 [4.83, 57.2] | 754 [700, 836] | 307 [266, 437] | 1,547 [1,345, 1,591] | 0.092 [0.089, 0.096] | 0.263 [0.244, 0.275] |
| 6 root states | 3,000 steps, no homeostasis | 42,607 [39,262, 47,874] | 32,385 [29,156, 35,018] | 8,901 [8,102, 9,705] | 57,995 [51,684, 68,149] | 0.594 [0.573, 0.618] | 0.808 [0.798, 0.823] |
| with problems | after Watching | 1.54 [1.42, 1.93] | 1.34 [1.29, 1.53] | 1.40 [1.27, 1.47] | 1.79 [1.58, 1.90] | 0.0036 [0.0035, 0.0038] | 0.0078 [0.0074, 0.0090] |
| with problems | 100 steps | 35.0 [17.9, 44.6] | 24.9 [15.9, 31.9] | 173 [164, 219] | 43.2 [40.4, 45.0] | 0.015 [0.013, 0.017] | 0.044 [0.039, 0.052] |
| with problems | 300 steps | 106 [76.1, 121] | 190 [152, 226] | 759 [544, 836] | 370 [295, 448] | 0.044 [0.038, 0.048] | 0.129 [0.119, 0.144] |
| with problems | 3,000 steps | 9.73 [8.34, 12.3] | 1,270 [1,128, 1,392] | 535 [479, 1,049] | 2,690 [2,326, 2,885] | 0.103 [0.096, 0.111] | 0.375 [0.361, 0.407] |
| with problems | 3,000 steps, no homeostasis | 52,929 [43,428, 57,644] | 42,352 [37,496, 44,721] | 12,031 [10,809, 13,053] | 82,634 [77,574, 93,582] | 0.677 [0.668, 0.683] | 0.829 [0.824, 0.834] |

Which pairs (statistic for pairs inside a level-1 group, inside a level-2 group from two level-1 groups, across
level-2 groups), after 3,000 steps with homeostasis: 3 root states: 8.20, 1,101, 512; 6 root states: 19.9, 1,340, 623; with problems: 11.0, 3,171, 812.

Teacher strings interleaved, and credited at every level (no homeostasis in these arms):

| arm (with problems, 8 seeds) | `top_right` | `solve_min` | loss | single tokens | pairs | pairs, passed against passed | distance of a pair table, mean | largest |
|---|---|---|---|---|---|---|---|---|
| own share 3/4 | 0.568 | 0.110 | 1.50 | 188 [171, 233] | 105 [95.2, 120] | 40.0 [35.7, 45.3] | 0.035 [0.033, 0.039] | 0.083 [0.077, 0.092] |
| own share 0.9 | 0.802 | 0.176 | 2.64 | 902 [779, 1,004] | 482 [401, 588] | 165 [131, 187] | 0.076 [0.067, 0.083] | 0.145 [0.132, 0.173] |

Ten times as many accepted strings per step (same learning rate and number of steps; `acc_own`, homeostasis):

| accepted strings per step (3 root states) | steps | pairs | pairs, passed against passed | distance of a pair table, mean | largest |
|---|---|---|---|---|---|
| 256 | 100 | 3.41 [3.11, 4.03] | 2.51 [2.23, 2.85] | 0.0060 [0.0057, 0.0063] | 0.019 [0.019, 0.022] |
| 256 | 300 | 36.7 [29.3, 44.1] | 17.7 [15.6, 22.3] | 0.019 [0.017, 0.021] | 0.065 [0.060, 0.078] |
| 256 | 3,000 | 601 [575, 684] | 214 [207, 248] | 0.077 [0.076, 0.082] | 0.237 [0.220, 0.264] |
| 2,560 | 100 | 1.30 [1.25, 1.41] | 1.46 [1.31, 1.53] | 0.0036 [0.0035, 0.0037] | 0.0083 [0.0074, 0.0089] |
| 2,560 | 300 | 2.58 [2.14, 3.12] | 2.03 [1.66, 2.71] | 0.0053 [0.0046, 0.0057] | 0.016 [0.014, 0.017] |
| 2,560 | 3,000 | 207 [166, 233] | 71.5 [65.5, 82.0] | 0.045 [0.043, 0.048] | 0.137 [0.128, 0.150] |

The reruns that stored the end states give the stored rows (432 of 432 rows for each of the three `acc_own_free`
runs, 216 of 216 for the own share of 3/4).

Predictions:
- S1 held in its first part and failed in the second. At W the pair statistic is 1.40, 1.36 and 1.34 (below 3). Single tokens do not stay below
  5: 6.29 (3 states) and 20.3 (6 states) at the end, and with problems 35.0 and 106 after 100 and 300 steps (9.73 at the end).
- S2 held. The pair statistic rises from W through 100 and 300 steps to the end for each learner, to 601, 754 and
  1,270. On paper 3, 17 and several hundred for the three times; measured with 3 states 3.41, 36.7 and 601.
- S3 held. Passed own samples against passed teacher strings: 1.47, 1.45, 1.40 at W and 214, 307, 535 at the end.
- S4 held. A twin's samples against the learner's own: 1.73, 1.75, 1.79 at W and 1,247, 1,547, 2,690 at the end.
- S5 held, by three orders of magnitude: without homeostasis single tokens (73,072, 42,607, 52,929) and pairs
  (56,021, 32,385, 42,352); a pair table is 0.734, 0.594 and 0.677 away from the teacher's in the mean.
- S6 failed. With an own share of 3/4 the pair statistic is 105 and the single-token statistic 188, where I had
  predicted below 3 and below 5. I had overlooked that the mixed arm runs without homeostasis, so single tokens
  drift in first order; the teacher's quarter holds the distance of a pair table at 0.035.
- S7 held for the commitment and the loss and failed for the surface. Own share 0.9: `top_right` 0.802 (on paper
  0.81), `solve_min` 0.176, population loss 2.64 nats; pair statistic 482, single tokens 902, distance of a pair
  table 0.076.
- S8 held for the commitment and failed for the surface. With 2,560 accepted strings per step `valid3` ends at 0.967
  (at least 0.9 in 16 of 16 seeds; it passes 0.6 after 280 steps, as with 256 strings per step). The distance of a
  pair table at the end is 0.045 and the pair statistic 207, where I had predicted below 0.02 and below 30.

What it shows:
- Where practice starts, own samples and teacher strings are alike in single tokens and in pairs, for the positives
  as well. The Setting's surface condition holds there.
- Practice on own passed samples ends it. After 3,000 steps a pair table of own samples is 0.08 to 0.10 away from
  the teacher's in the mean and 0.24 to 0.38 at the most, twenty to thirty times what two sets of teacher strings
  differ by. The deviation is in the forms, which the verdict does not see: it sits in pairs of tokens from two
  level-1 groups and not in pairs inside one group, as the argument on paper says. The passed own samples differ
  from passed teacher strings in the same way, and a twin's samples from the learner's own.
- Without homeostasis, the arm in which every seed commits, the learner ends on few strings: a pair table is 0.6 to
  0.7 away from the teacher's. (The runs under the learned verdict are without homeostasis as well; their end
  states were not stored.)
- Interleaved teacher strings limit it and do not remove it: at an own share of 0.9, where the learner commits to
  0.80 at a loss of 2.6 nats, the distance is as large as after own-only practice with homeostasis.
- It is not only a diffusion. Ten times the batch makes the deviation above the floor nine times smaller after 300
  steps (0.0017 against 0.016), as a diffusion would, but only 1.8 times smaller at the end (0.041 against 0.074),
  after the top has committed. A row's largest form probability goes from 0.35 to 0.82 with 256 strings per step
  and to 0.64 with 2,560.
- So the learner of this section meets the surface condition before practice and not after it, in every arm run.

Looked at after the fact (`dialect_forms_code.py`; 16 seeds, the checkpoints above, 3 root states unless said; nothing
was predicted):
- The forms are not selected by how reliably their tokens are written: a row's most probable form is its most
  reliable one in 0.34 (256 per step) and 0.38 (2,560) of the rows, with three forms to choose from.
- The forms become a code. In own passed samples, how much the form of a level-1 state tells about the level-2 state
  that wrote it, given the class (mutual information, at most ln 3 = 1.10 nats): 0.009 after Watching, 0.14 after
  300 steps and 0.54 at the end (0.03 and 0.31 with 2,560 strings per step). Each form stays as frequent as the
  others (entropy 1.098 throughout, with homeostasis), so the three states that give a child the same class come to
  write it in three different forms.
- The reader reads that code. Redraw the forms of a passed own string (shift the three tokens of every level-1
  group by a random letter; classes and the verdict are unchanged) and read it as in the credit step: the level-2
  state that wrote is read with probability 0.931 against 0.932 after Watching (no difference), 0.985 against 0.976
  after 300 steps and 0.996 against 0.970 at the end (0.994 against 0.985 with 2,560 strings per step). So after
  practice a string is credited in part by its forms, to the state that prefers them, which sharpens that state's
  forms further: a loop of Sleep and credit at read states, started by the diffusion. I did not test the loop
  beyond these two measurements.
- The other two learners at the end of `acc_own`: with 6 root states the form tells 0.59 nats and the reading goes
  from 0.996 to 0.964 with the forms redrawn. With problems the form tells 0.86 nats (a row's largest form
  probability 0.97) and the reading goes from 0.987 to 0.464: the learner reads more than half of its own valid
  strings wrongly at level 2 once their forms are redrawn. After Watching the redrawing changes nothing in either
  (0.939 against 0.939, 0.933 against 0.933).

### Passed own samples credited at the top level only (protocol: additions of 17:46, 17:51 and 17:59 UK; folder `dialect_positives_top`)

`--top_only`: the wake step on passed strings moves the root's table only; Sleep as before. 16 seeds, 3,000 steps of
256 accepted strings, from W. Medians [quartiles]; "both levels" are the stored runs of the twenty-second and
twenty-fourth additions.

| learner, positives | credit | top-level triples that are rules (`valid3`) | own samples that pass | population loss (nats) | pairs of tokens against teacher strings | `read2` at the end |
|---|---|---|---|---|---|---|
| 3 root states, own, homeostasis | top only | 0.864 [0.856, 0.868] | 0.064 | 1.55 [1.53, 1.57] | 1.49 [1.42, 1.59] | 0.624 |
| 3 root states, own, homeostasis | both levels | 0.971 [0.966, 0.974] | 0.233 | 10.2 [9.8, 10.3] | 601 [575, 684] | 0.630 |
| 3 root states, teacher strings that pass | top only | 0.403 [0.396, 0.423] | 0.032 | 0.655 | | 0.623 |
| 3 root states, a twin's passing samples (equal stage) | top only | 0.401 [0.395, 0.417] | 0.032 | 0.657 | | 0.624 |
| 3 root states, noise-free strings | top only | 0.398 [0.393, 0.423] | 0.033 | 0.656 | | 0.624 |
| 6 root states, own, homeostasis | top only | 0.875 [0.864, 0.876] | 0.066 | 1.41 [1.35, 1.55] | 1.52 [1.38, 1.56] | 0.624 |
| 6 root states, own, homeostasis | both levels | 0.922 [0.731, 0.973] | 0.222 | 11.1 [10.6, 11.3] | 754 [700, 836] | 0.628 |
| 6 root states, teacher strings that pass | top only | 0.574 [0.564, 0.577] | 0.044 | 0.564 | | 0.623 |
| 6 root states, a twin's passing samples (equal stage) | top only | 0.570 [0.549, 0.576] | 0.043 | 0.570 | | 0.623 |
| 6 root states, noise-free strings | top only | 0.569 [0.549, 0.578] | 0.044 | 0.565 | | 0.624 |

After Watching: `valid3` 0.34 and 0.41, pass rate 0.028 and 0.033, loss 0.683 and 0.627, pair statistic 1.40 and 1.36,
`read2` 0.624.

With problems (`top_right`: the root's mass on rules of its problem; `solve_min`: a sample solves its problem,
lowest of the three problems; after Watching 0.111 and 0.0085, loss 0.683):

| positives | credit | `top_right` | `solve_min` | population loss | single tokens | pairs inside a level-1 group | pairs from two level-1 groups, inside a level-2 group / across | `read2` at the end |
|---|---|---|---|---|---|---|---|---|
| own, no homeostasis | top only | 0.976 [0.973, 0.979] | 0.073 [0.072, 0.075] | 6.56 [6.48, 6.63] | 49.0 | 7,181 | 24.7 / 24.5 | -0.02 |
| own, homeostasis | top only | 0.407 [0.346, 0.414] | 0.0039 [0.0013, 0.0072] | 1.43 | 2.04 | 27.2 | 1.54 / 1.52 | 0.624 |
| teacher strings that pass | top only | 0.111 | 0.0085 | 0.683 | | | | 0.625 |
| own, no homeostasis | both levels | 0.997 | 0.257 | 21.1 | 52,929 | 46,413 | 45,809 / 39,893 | 0.049 |
| own, homeostasis | both levels | 0.982 [0.677, 0.985] | 0.219 [0.002, 0.225] | 17.2 | 9.73 | 11.0 | 3,171 / 812 | 0.189 |

Predictions:
- S9 failed in its first part and held in the others. 3 root states: `valid3` ends at 0.864 (predicted at least
  0.9), with every seed on three rules of one class (16 of 16; between 0.84 and 0.88). The pair statistic is 1.49,
  the single-token statistic 1.47 and the mean distance of a pair table 0.0038 (0.0037 after Watching); the form of
  a level-1 state tells 0.004 nats about the level-2 state that wrote; the reading of passed own strings is 0.958
  as written and 0.958 with the forms redrawn; the population loss ends at 1.55 nats (10.2 with credit at both
  levels). 6 root states: `valid3` 0.875 (at least 0.8 in 14 of 16 seeds, the 14 that end on six rules of two
  classes; with credit at both levels 8 of 16 reached 0.9), pair statistic 1.52.
  A likely reason for the 0.86, not tested: the rows of level 2 keep their noise, so the reader, which follows the
  writer in Sleep, misreads 4 % of the level-2 states of passed own strings (it reads 0.958 of them against 0.996
  with credit at both levels), and that share of the root's credit goes to other states: 0.958^3 = 0.88.
- S10 held. With 3 root states the three foreign sources end at 0.40 (below 0.6) and with 6 at 0.57 (below 0.75);
  own is above each of them in 16 of 16 seeds in `valid3`, and in the pass rate in at least 15 of 16 (0.064 against
  0.032, 0.066 against 0.044). The population loss of the teacher arm ends at 0.655 and 0.564, below own (1.55, 1.41) in 16 of 16 seeds.
- S11 held for own candidates and failed in the median for a twin's. Best of 64 own candidates: 0.903 [0.879, 0.920]
  (3 root states) and 0.925 [0.905, 0.938] (6). With a twin's candidates: 0.879 [0.484, 0.890] and 0.834 [0.797,
  0.899]. With 3 root states and homeostasis there are three sets of rules a learner can end on, and in 10 of the 16
  seeds the twin ended on the learner's own (4 of 16 with credit at both levels). Where it did not (6 seeds): own
  0.918, twin 0.469, and the learner's own check accepts 0.006 of the twin's passing samples; where it did: 0.895
  and 0.886. With 6 root states, twins that share three or four of the six rules (10 seeds): own 0.923, twin 0.799.
- S12 failed in one part. With problems and no homeostasis the top commits in 16 of 16 seeds (`top_right` 0.976),
  `solve_min` is 0.073 against 0.0085 for the teacher arm (above in 16 of 16), the loss ends at 6.6 nats, and pairs
  inside a level-1 group tell own samples from teacher strings (statistic 7,181; a pair table 0.32 away). Pairs from
  two level-1 groups do so as well, where I had predicted below 3 (24.7 and 24.5). The reading of teacher strings at
  level 2 falls to chance (-0.02 from 0.62), although no level-2 row was credited: the root ends writing one
  level-2 state per child and problem, and the reader follows in Sleep. With homeostasis the top does not commit
  (`top_right` 0.41, at least 0.8 in 0 of 16 seeds; `solve_min` 0.004, below the teacher arm in 15 of 16), and the
  pair statistic is 3.6.

What it shows:
- Without problems there is an arm that meets the surface condition after practice: credit the passed own samples
  only at the level where the choice is open, and keep homeostasis. Single tokens and pairs stay as after Watching,
  no code is written into the forms, and the reading of teacher strings stays where it was (0.624).
- In that arm own passed samples still beat passed strings of the teacher, of a twin of equal stage and of the
  noise-free world, in every seed: 0.86 against 0.40 of top-level triples are rules (3 root states), and twice as
  many own samples pass (0.064 against 0.032). In context own candidates beat those of a twin with other rules
  (0.92 against 0.47).
- The price that is left is coverage: the population loss rises from 0.68 to 1.55 nats (3 root states; a top that
  writes three of the nine rules and nothing else pays up to ln 3 = 1.10), where passed teacher strings leave it at
  0.66. The loss of 10 nats and more of
  the earlier arms came from the lower level, not from the commitment.
- The top is less sharp than with credit at both levels (0.86 against 0.97) and the pass rate lower (0.064 against
  0.23), because the lower level keeps its noise.
- With problems no arm has both: one rule per problem cannot be held under homeostasis, and without homeostasis the
  root fixes the forms of its children, which shows in pairs of tokens and loses the reader.
