# Read-back contrast on the noisy Z_3 tree: protocol

Written 11 Dec 2026, 14:41 UK, before any run of `experiments/readback_contrast.py` (the script had only been parsed).
World, learner and checkpoints are those of `JUDGED_WAKE_SLEEP_PROTOCOL.md` (`experiments/judged_wake_sleep.py`).
Results: `/nfs/gatsbystor/jbauer/generative-learning/results/readback_contrast/`.

## Question
README, 11 Dec: own samples must not win because the learner can map them to the units that generated them; the latents
recognized from the sample may be used. Does the Helmholtz machine of the judged wake-sleep note meet the spec when
Practice uses nothing but the tokens of an own sample, with no judge tables and no verdict number, as the wake step with
a minus sign? And does a reader that takes over the writer's rules then read teacher strings deeper, so that a level
opens which Watching leaves closed?

## The rule
One update of the writer, for a row (group g, state k, child c):

    dV = lr ( <wake step>_{teacher strings as read} - <wake step>_{own samples as read} ),   wake step = J - m G

`J[g, k, c, h]` = mean of q(k) 1[child c shows h], `m[g, k]` = mean of q(k); q is the reader's probability of state k
given the three children it read; children above level 1 are the states the reader drew one level below (one pass).

- Watching: the first term alone (classic wake-sleep, arm `teacher` / `ws`; with the reader tied to the writer, `em`).
- Practice, offline (`contrast`): the first term is the average wake step over the 131,072 stored strings of Watching,
  read once more by the reader before Practice starts (the trace: 243 + 9 numbers per group, the shape of the writer's
  table; the judge of the earlier note kept 2 x 729). Reader frozen. No teacher string during Practice.
- Both terms live (`cws`): fresh teacher strings and own samples in equal numbers; the reader is the inverse of the
  writer's tables (tied, U = log G; no Sleep). `cws_sleep`: the reader learns by classic Sleep on the same own samples.
  `cws_frozen`: the reader of the checkpoint.
- Controls for the second term: `contrast_twin` (samples of the twin's writer, frozen), `contrast_stale` (samples of
  the learner's own writer as it was at the checkpoint), `contrast_teacher` (fresh teacher strings),
  `contrast_lag` (own samples written 64 batches = 32,768 samples earlier).

## Theory (no free parameter; `experiments/readback_contrast_theory.py`)
- Identity, any model: `E_T[g_q] - E_own[g_q] = grad of the log likelihood + (reader's bias on teacher strings - reader's
  bias on own samples)`, with `g_q(x) = E_{q(z|x)} grad log p_W(x, z)`, because the exact gradient vanishes on own
  samples. The world is a fixed point for any reader. Classic wake keeps the first bias: that is the stall.
- Z_3 tree, table t (level t + 1), world fidelity a_t, written fidelity v_t, reader's assumed fidelity r_t, reading
  fidelity of the level below lam_T (teacher strings) and lam_O (own samples):
  logit gap of a row per batch = lr [(a_t lam_T)^3 - (v_t lam_O)^3] D(r_t) / 81,
  D(b) = 2 b (1 + b + b^2) / (1 + 2 b^3) - b (2 + b) / (1 + b + b^2)   (checked by enumeration; D ~ 3 b^2 for small b, D(1) = 1).
  The first factor is how much more strongly teacher strings show the rule to the reader than own samples do; the
  second is how well the reader assigns a read triple to a state. Both come from the trace Watching left.
- At the stall of classic wake-sleep (depth 3): rule as written (f^3) 0.527, 0.206 (world 0.857); as read from teacher
  strings 0.527, 0.206; as read from own samples 0.324, 0.019. Reading fidelity of the class: teacher strings 0.850,
  0.622, 0.259; own samples 0.850, 0.450, 0.052. So teacher strings are read deeper than the learner's own.
- Expected flow from the stall, lr 3, batches of 512: `contrast` brings the level-2 rule to 0.9 of the world's strength
  after 0.13M own samples and the level-3 rule to 0.8 after 0.23M, 0.9 after 0.39M. With the reader tied: 0.16M and 0.26M.
- A fourth level (depth 4, trace 1.7 %, after 2M strings of Watching 0.2 %): frozen reader, 2.4 % after 8.4M own samples.
  Tied reader, both terms live: 50 % after 2.1M own samples (and as many teacher strings), 90 % after 3.6M, because the
  reader then reads level 3 at 0.381 instead of 0.259 (the difference in the rule as read is 3.2 times larger) and its own
  assignment at level 4 sharpens with the rule (D from 0.05 to 1).
- Reader with the world's tables (tied after Practice): class read from teacher strings at 0.850, 0.651, 0.381 (0.131
  at a fourth level, from 0.011); information on the class at level 3 from 0.063 to 0.135 nats; log score of the true
  class worse (-0.854 to -1.069). A gain in what the drawn code carries, not in calibration.
- A level with no trace has no drift under the rule, only noise. With one drawn state credited per group the rows of
  such a level random-walk (this is how I now read the blow-up of `readcredit` at S-early, 0.44 to 1.76 nats). Crediting
  every state by the reader's probability makes that noise common to all rows of a child, which homeostasis removes.

## Seen before
- Stored arms of the judged wake-sleep study. `readcredit` (same expected update as `contrast`, estimated with pattern
  counters and a verdict r - 1, one drawn state credited): S-late 0.581 to 0.207 (lowest, at 1.06M to 1.39M own samples),
  rules to 93 % and 100 %; level-3 rule at 0.8 after 0.8M (the theory above says 0.23M for hard codes; the stored arm
  uses soft patterns and lagging counters). `practice` (state that wrote): 0.213, rules 94 % and 91 %. S-early:
  `readcredit` leaves level 3 unwritten and ends at 1.76 nats. Twin arms diverge (30 to 57 nats). `teacher` stays at 0.58.
  Depth 4: `teacher` level 4 at 0.00, `practice` 0.00, `flywheel` 0.3 %, `rws16` 39 %, `rws64` 67 %, `exact` 100 %.
- Nothing of the new script.

## Runs and predictions
Medians over seeds unless stated. Strength = written f^3 over the world's.

Run C: S-late checkpoints (blank start, 10.24M teacher strings of classic wake-sleep), 32 seeds, 3,072,000 own samples
(or teacher strings, or both for `cws*`), all ten arms.
- C1. `contrast`: level-2 rule above 0.85 by 0.2M own samples, level-3 rule above 0.8 by 0.6M; lowest loss between 0.17
  and 0.26; at the end both rules above 0.90; loss at the end at most 0.08 above its lowest.
- C2. `contrast_teacher`: loss within 0.05 of the start throughout, rules within 0.05 of 0.61 and 0.24.
- C3. `contrast_twin` and `contrast_stale`: the loss falls first (lowest below 0.5), then rises above the start; above
  1 nat at the end or stopped as diverged, in at least 90 % of seeds. The two reach their lowest loss within a factor
  2 of each other in samples (what is foreign about the twin's samples is that they do not follow the writer).
- C4. `contrast_lag`: lowest loss within 0.03 of that of `contrast`.
- C5. `cws`: both rules above 0.90 at the end; lowest loss at most 0.03 above that of `contrast`; the reader ends
  reading teacher strings at 0.651 and 0.381, each within 0.02. `cws_sleep`: loss within 0.03 of `cws`, same reading.
  `cws_frozen`: lowest loss within 0.03 of `contrast`. All three below `teacher` at every count from 0.1M on.
- C6. `em`: stays at the stall (loss within 0.05 of the start, rules within 0.05).
- C7. Tied reader. At the checkpoint it reads teacher strings within 0.01 of the Sleep-trained reader at every level.
  After `contrast` it reads 0.651 and 0.381, each within 0.02; information at level 3 at least 1.8 times that at the
  start; log score at level 3 lower than at the start.
- C8. Rules as read. At the start: teacher strings 0.53 and 0.21, own samples 0.32 and 0.02, each within 0.03. At the
  end of `contrast`: own samples within 0.02 of teacher strings at both levels (0.53, 0.21).
- Kill: `contrast` does not lower the loss below 0.35; or `contrast_stale` does as well as `contrast` at the end.

Run E: S-early checkpoints (2.56M teacher strings: level 2 written, level 3 not), 32 seeds, 6,144,000 own samples,
arm `contrast`.
- E1. Level-2 rule above 0.9 at the end. Level-3 rule below 0.4 in at least 75 % of seeds. Loss at the end below 0.55
  (no blow-up; `readcredit` ended at 1.76). Unsure about the last: it tests the reading of the blow-up above.

Run D: depth 4 (81 tokens), F4 checkpoints (placed at the fixed point of classic wake-sleep, 2.05M teacher strings of
Watching; level 4 at 0.2 %), 32 seeds, 4,194,304 own samples (and as many teacher strings for `cws*`), arms `contrast`,
`cws`, `cws_frozen`, `cws_sleep`, `teacher`.
- D1. `contrast`: rules of levels 2 and 3 above 0.95 and 0.90 at the end; level 4 below 0.10.
- D2. `cws`: level-4 rule above 0.5 at the end in at least 75 % of seeds (expected flow: 0.5 after 2.1M, 0.9 after
  3.6M; noise may delay it); teacher strings read at 0.651, 0.381 (within 0.02) and above 0.08 at level 4.
- D3. `cws_frozen`: level 4 below 0.10 at the end in at least 90 % of seeds. `teacher`: 0.00 as stored.
- D4. `cws_sleep`: as `cws` (level 4 above 0.5 in at least 75 % of seeds). Unsure: Sleep at level 4 has noise of its own.
- Kill for the flywheel claim: `cws` does not bring level 4 above `cws_frozen`.

Run B: blank start, depth 3, 16 seeds, 16,384,000 samples in batches of 1,024, a share f of every batch own.
Arms `ws` (classic wake-sleep, f = 1/2, own samples for Sleep), `em` (f = 0, reader tied), `cws` (f = 1/8, 1/4, 1/2,
3/4, 7/8; each term a batch mean), `cws_sleep` (f = 1/2).
- B1. `ws` ends at the stall (rules within 0.05 of 0.61 and 0.24 in at least 75 % of seeds).
- B2 (unsure). `em` ends at the same stall in at least half the seeds (it may lose states: no dreams to keep the reader honest).
- B3 (unsure). `cws` at f = 1/2: all rules above 0.85 at the end in at least 75 % of seeds, loss below 0.30, below `ws`
  from some count on. f = 1/8 and 7/8 end above f = 1/2 in loss and below `ws`.
- B4 (unsure). `cws_sleep` within 0.05 of `cws` at f = 1/2 at the end.

Run B4: blank start, depth 4, 16 seeds, 32,768,000 samples, arms `ws`, `cws` (f = 1/2).
- B5 (unsure). `cws` writes the level-4 rule above 0.5 in at least half the seeds; `ws` leaves it below 0.05 in all.

## Known limits before running
- The update is the negative phase of Boltzmann learning carried by a one-pass reader (reverse learning, Crick and
  Mitchison 1983; Hinton and Sejnowski 1986), equivalently indirect inference with the reader as auxiliary model.
  Not a new learning principle; rule N of the 9 Dec note, here in a stack and offline.
- Own against twin is closed loop against open loop: the second term has to come from the writer as it is now.
- No verdict number per sample. The verdict form (`readcredit`) has the same expected update and less noise.
- Stronger baselines stay stronger where they are stored: 16 weighted readings per teacher string (0.039 at depth 3),
  the exact posterior (0.011).
- With `cws` the learner is not offline (fresh teacher strings in the loop); only `contrast` is.
- The reader's gain is commitment (it takes over the writer's rule strength), not calibration.

## Seen after the registration and before the main runs (11 Dec, 14:48 UK)
- Smoke run: all ten arms, S-late seeds 0 and 1, 40 batches (20,480 samples). Looked at for errors.
- Pilot: S-late seeds 0 and 1, 1,200 batches (614,400 samples), arms `contrast`, `cws`, `cws_frozen`, `cws_sleep`,
  `contrast_stale`, `contrast_teacher`. Means of the two seeds. `contrast` 0.579 to 0.188, rules 0.92 and 0.93, level-3 rule
  at 0.8 after about 0.23M (as the flow says), spread of the token rows unchanged (0.034), own samples as read 0.525 and
  0.190 against teacher strings 0.528 and 0.208; read with the writer's tables afterwards 0.648 and 0.381, information at
  level 3 0.135 nats, log score -1.08. `cws` 0.187, `cws_sleep` 0.187, `cws_frozen` 0.194. `contrast_stale` lowest 0.44 after
  37,000 samples, 12.9 nats at the end. So the main run is no longer blind for these two seeds and arms; the predictions
  stand as written.
- C2 will fail, and the pilot shows why: `contrast_teacher` rises steadily (0.61 after 20,000 strings, 4.0 after 614,400).
  The expected step is zero, as predicted, but nothing pulls back: the two terms cancel the row's own restoring force, so
  the writer random-walks and the loss grows in proportion to the number of strings. I had registered "stays within 0.05".
  Correct statement: teacher strings in the second term give no direction and no hold.
- Timing: 1,200 batches and 13 scores in under a minute per job on the workstation.

## Addition before the main runs (14:48 UK): the second term at the states that wrote
- Arm `cws_wrote`: as `cws` (fresh teacher strings, own samples, reader tied), but the wake step on an own sample is taken
  at the states that wrote it and its written children, not at what the reader reads back. This is the negative phase of a
  machine that keeps its dream's hidden states (standard Boltzmann learning; the route the README excludes since 11 Dec).
  Theory: for a directed writer the expected wake step at the writing states is exactly zero, so the arm is classic wake
  with added noise.
- W1 (run C). `cws_wrote` stays at the stall: loss within 0.05 of the start, rules within 0.05 of 0.61 and 0.24, at every
  count. If it lowered the loss as `cws` does, reading back would not be what cures the stall.

## Second addition before the main runs (14:53 UK): the flywheel without fresh teacher strings, and depth-4 controls
- Arm `cws_replay`: as `cws` (reader tied to the writer, own samples in the second term), but the first term re-reads the
  131,072 stored strings of Watching with the current reader instead of fresh teacher strings. No teacher string is
  consumed in phase 2, so this is offline in the sense of the spec, at the price of keeping the strings (not only an
  average over them). The writer has about 1,700 free numbers at depth 3 and 5,300 at depth 4, far fewer than the stored
  strings, so I expect no visible overfitting.
- R1 (run C). `cws_replay` within 0.03 of `cws` in the lowest loss and in the loss at the end; rules above 0.90.
- R2 (run D). `cws_replay` writes level 4 above 0.5 at the end in at least 75 % of the seeds, as registered for `cws` (D2).
- Run D gets three more arms than registered above: `cws_replay`, `cws_wrote`, `em`.
- D5 (run D). `cws_wrote` and `em` stay at the stall: level-4 rule below 0.05 at the end, loss within 0.05 of the start.
- Run E gets two more arms than registered above: `cws` and `cws_replay` (submitted 14:54 UK, before any result).
- E2 (run E, unsure). From the early checkpoint, where level 3 is not yet written, `cws` and `cws_replay` write level 3
  above 0.5 at the end in at least 75 % of the seeds; `contrast` does not (E1).
- Jobs submitted 14:54 UK:
  4461748 (C, then E), 4461749 (D), 4461750 (B), 4461751 (B4), partition cpu_backfill.

## Third addition (15:12 UK, runs C to B4 under way, D read): a twin that practices in parallel
- Read so far: run D only (depth 4). Its results do not bear on this arm.
- Why: the frozen twin of C3 is a foreign source of the same quality only at the start; once the learner has improved, its
  own samples are better data than the frozen twin's. Arm `contrast_ptwin` (run C2, S-late, 32 seeds, 3,072,000): the twin
  (seed s xor 1) runs `contrast` on its own samples, and the learner runs `contrast` on fresh samples of that twin. The
  two writers then have the same law in the mean at every moment.
- Theory: the learner's expected step is the twin's expected step, so in the mean it follows the twin down. But the
  learner's own deviations are never read back, so nothing pulls them back, and with steps of this size (rate 3, batches
  of 512) they add up as in `contrast_teacher`. With small steps the difference would vanish: this is an effect of noise,
  not of the mean flow.
- T1 (unsure). `contrast_ptwin` falls at first, with its lowest loss between 0.35 and 0.55 before 200,000 samples and at
  least 0.15 above the lowest loss of `contrast`; then it rises, above its start by 1,000,000 samples and above 1 nat at
  the end in at least 90 % of the seeds.

## Fourth addition (15:17 UK; runs C, C2, D, E and B read, B4 under way): how old may an own sample be?
- C4 failed: with own samples written 64 batches earlier `contrast_lag` follows `contrast` for about 100 batches and then
  diverges (13 nats). My reasoning had compared the lag with the time Practice takes (thousands of batches). What counts
  is the fastest direction of the writer, not the slowest: a correction that arrives a time tau late is stable only if
  (rate of that direction) x tau is below about pi / 2, and the token rows relax within tens of batches at rate 3.
- Run L (S-late, seeds 0 to 7). At rate 3, 1,228,800 samples, lags 4, 8, 16, 32 batches. At rate 0.3 (ten times smaller
  steps), 6,144,000 samples: no lag, and lags 64, 256, 1024 batches.
- L1. At rate 3 the lags 4, 8 and 16 give a lowest loss within 0.03 of `contrast` (run C, same seeds) and do not diverge
  (loss at the end below 0.35 in every seed). Lag 32: unsure.
- L2. At rate 0.3, lag 64 gives a lowest loss within 0.03 of the arm without lag at the same rate and does not diverge;
  lag 1024 diverges (above 1 nat at the end in at least 7 of 8 seeds). Lag 256: unsure.

## Fifth addition (15:25 UK; all runs but B4 read): whose trace decides? Three interventions on the top level
- Question: the rate law says the rule of a level grows in proportion to how sharply the READER's table of that level
  assigns a read triple to a state (its trace of the rule left by Watching), whatever the writer's table holds. Test by
  intervention at the S-late checkpoint, before the stored average is taken, then `contrast` (reader frozen, offline).
  Run T, 32 seeds, 3,072,000 own samples, with the read-out `agree` (how often the state read from an own sample at a
  level is the state that wrote it; never used by a learner). Arms:
  `contrast` again (for the read-out); `contrast_rflat`: the reader's level-3 table set to zero; `contrast_wflat`: the
  writer's level-3 table set to zero (it writes no level-3 rule; the reader keeps its trace); `contrast_rperm`: the
  reader's level-3 states renamed (state j gets the table of state j + 4 mod 9), so reader and writer disagree on names.
- I1. Reader's table erased: the level-3 rule stays within 0.05 of its start (0.24) at every count; level 2 opens as
  usual (above 0.85 at the end); loss at the end between 0.33 and 0.50.
- I2. Writer's table erased: the level-3 rule starts at 0 and is above 0.8 at the end in at least 75 % of the seeds;
  loss at the end within 0.08 of `contrast`; `agree` at level 3 starts at chance (0.11) and ends within 0.05 of
  `contrast`.
- I3 (unsure). Reader's states renamed: the writer takes over the reader's names. The level-3 rule first falls (mean
  below 0.15 at some count before 500,000) and ends above 0.7 in at least 75 % of the seeds; `agree` at level 3 starts
  below 0.12 and ends within 0.08 of `contrast`; loss at the end within 0.15 of `contrast`.

## Sixth addition (16:01 UK; all runs read; job 4462318 submitted 16:01): twins at ten times smaller steps
- Why: T1 reasoned that a twin that practices alongside fails by noise, which would vanish for small steps. Its measured curve at
  rate 3 is however that of the frozen twin (lowest loss 0.485 after 34,000 samples against 0.484 after 26,000), which points to
  the mean flow instead: with second-term samples from any other law p' the expected step is C (W_world - W'), whatever the
  learner's own weights are, and the twin keeps differences from the world that its own Practice does not remove (its token
  rows: the update has cosine 0.4 with the likelihood gradient at level 1), so that drive never ends.
- Run Lt: S-late, seeds 0 to 7, rate 0.3, 6,144,000 samples, arms `contrast_ptwin` and `contrast_twin`.
- T2 (unsure). Mean-flow reading: both arms reach their lowest loss between 0.40 and 0.55 at a count between 130,000 and 700,000
  (ten times the counts at rate 3, within a factor 2) and are above 1 nat at the end in at least 7 of 8 seeds. If instead
  `contrast_ptwin` comes within 0.08 of the own arm at this rate (lowest 0.181) and is below 0.35 at the end, the noise
  reading of T1 was right and own against a practicing twin is an effect of the step size only.

## Seventh addition (16:38 UK; all earlier runs read): the reader on weights of its own, moved by the writer's local step
- Why: in `cws` the reader is set equal to the inverse of the writer's tables after every step, and in `cws_sleep` it is taught the
  state that wrote. The README asks for separate weights (a shared start is allowed) and for no route from the generating units.
  A third reader does neither: its table `U` takes the step the writer's table takes, `dU = dV = lr ((J_pos - J_neg) - (m_pos -
  m_neg) G)` (`cws_sym`), or only the Hebb part `lr (J_pos - J_neg)` (`cws_hebb`), both products of what the two ends of the
  synapse do while a string is read. Its bias keeps every state read equally often from own samples, `bU -= 0.1 log(K m_neg)`.
  In phase 2 the reader starts as the Sleep-trained reader of the checkpoint and is never tied. From blank it starts at `U = V`
  (`cws_symi`: independent draws).
- Reasoning: the tied reader has logits `sum_c (V[k, c, h_c] - lse_h V[k, c, .])`. A reader with `U = V + const` differs by the
  per-state term `- sum_c lse_h V[k, c, .]`, which is the same for all states when the rows are equally sharp (true at the world)
  and otherwise is the bias at which every state is read from own samples as often as it is written (the inverse is calibrated on
  the writer's own samples), which is what the homeostasis finds. The writer's homeostasis shifts `V` by the same amount for
  every state and drops out of the reader. So the arm should behave as `cws`.
- Seen before registering (code check only): seeds 0 and 1 of the late checkpoint for the first 204,800 own samples. Loss
  `cws` 0.190 / 0.225, `cws_sym` 0.194 / 0.224, `cws_hebb` 0.194 / 0.229; `cws_hebb` reads level 1 slightly worse (0.84 against
  0.85). Y1 is therefore not blind for its first fifteenth; Y2 to Y5 are.
- Runs (arms `cws_sym`, `cws_hebb` unless said): Y1 late checkpoint, seeds 0 to 31, 3,072,000 own samples and as many teacher
  strings. Y2 early checkpoint, seeds 0 to 31, 6,144,000 (`cws_sym` only). Y3 depth-4 checkpoint, seeds 0 to 31, 4,194,304.
  Y4 blank start, depth 3, seeds 0 to 15, 16,384,000 samples in total: `cws_sym` at own shares 1/8 to 7/8, `cws_hebb` and
  `cws_symi` at 1/2. Y5 blank start, depth 4, seeds 0 to 15, 32,768,000 in total, own share 1/2 (`cws_sym` only).
- Y1. `cws_sym`: median loss at the end within 0.03 of `cws` (0.162), rules at least 0.89 (level 2) and 0.93 (level 3), level-3
  reading of teacher strings at least 0.35 (start 0.26). `cws_hebb`: loss at most 0.22, the same rules.
- Y2. `cws_sym`: level-3 rule above 0.8 in at least 75 % of the seeds; median loss at most 0.12 (`cws` 0.068).
- Y3 (unsure). `cws_sym`: level-4 rule above 0.5 in at least 75 % of the seeds, median loss at most 0.30 (`cws` 0.212). The
  level-4 table of the checkpoint's reader was learned by Sleep on a writer with no rule there, so its start is noise rather
  than the writer's own small structure; the escape from a flat level is of second order in the reader's table and its time
  goes as one over the start, so this could come out later or earlier than `cws`. `cws_hebb`: above 0.5 in at least 50 %.
- Y4. `cws_sym` at own share 1/2: all rules above 0.85 in at least 75 % of the seeds, median loss at most 0.08 (`cws` 0.038),
  and at every own share below both `em` (0.527) and classic `ws` (0.576) at the end. `cws_hebb`: the same with loss at most
  0.12. `cws_symi` (unsure): all rules above 0.85 in at least 50 % of the seeds, median loss above that of `cws_sym`.
- Y5 (unsure). `cws_sym`: rules of levels 2 to 4 above 0.85 in at least 75 % of the seeds, median loss at most 0.25 (`cws`
  0.140).
- Kill: if `cws_sym` ends above the classic continuation (`teacher`, 0.587) at the late checkpoint, or fails Y4 with the tree
  unlearned in most seeds, the statement that the tie can be replaced by equal local steps on separate weights is dropped and
  the note keeps the tied reader as an assumption.

## Eighth addition (17:02 UK; runs Y1 to Y5 read): the reader on weights of its own, offline
- Why: `cws_sym` held everywhere but used fresh teacher strings. The Must-show is an offline Practice phase. `cws_sym_replay`
  is `cws_sym` with the first term taken from the stored 131,072 strings of Watching, read again by the reader as it is now (as
  `cws_replay` does for the tied reader). No teacher string after the checkpoint, no tie, no Sleep, no state that wrote.
- Runs Z1 (late checkpoint, 3,072,000 own samples), Z2 (early, 6,144,000), Z3 (depth 4, 4,194,304); seeds 0 to 31.
- Z1. Lowest median loss within 0.03 of `cws_replay` (0.193) and loss at the end at most 0.25 (`cws_replay` 0.199).
- Z2. Level-3 rule above 0.8 in at least 75 % of the seeds; lowest median loss at most 0.15 (`cws_replay` 0.107, end 0.149).
- Z3. Level-4 rule above 0.5 in at least 75 % of the seeds (`cws_replay` 90.6 %); median loss at the end at most 0.50
  (`cws_replay` 0.412).
- Kill: none; a failure here leaves the offline claim with the frozen and the tied reader only.

## Ninth addition (17:12 UK; runs Y and Z read): a twin's samples for the reader on weights of its own
- Why: the controls for whose samples (C3, T1, T2) used the frozen reader and the stored average. The README asks for own
  against twin also when samples are mixed in from a blank start ("likewise against the same fraction of a twin's samples").
  The twin is another seed that runs `cws_sym` on its own samples and its own teacher strings alongside; the learner reads the
  twin's fresh samples in its second term and is otherwise `cws_sym`. The twin is scored at the same counts (rows `|twin`).
- Seen before registering (code check only): 16 batches of seed 0 in each run.
- X1 (`cws_sym_ptwin`, late checkpoint, seeds 0 to 31, 3,072,000 samples in the second term and as many teacher strings).
  By the mean flow C (W_world - W_twin): the loss falls at first and then rises without end, as with the frozen reader
  (T1: lowest 0.485). Lowest median loss at least 0.25 (the own arm reaches 0.167); above 1 nat at the end in at least 75 %
  of the seeds. The twin itself ends within 0.03 of `cws_sym` (0.167), so the foreign samples are of the own quality.
- X2 (unsure; `cws_sym_twin`, blank start, depth 3, own share 1/2 replaced by the twin's samples, seeds 0 to 15, 16,384,000
  samples). Two considerations pull apart. While the twin learns, its samples lack what the learner's own would lack, so
  the learner is carried along the twin's path and should write the tree at first (median loss below 1.0 at some count).
  But nothing holds the learner where the twin's samples stop pushing, and what the twin never gets right pushes for ever.
  Prediction: the learner's median loss at the end is at least three times the own arm's (0.044), i.e. above 0.13, and
  above the own arm's median in at least 75 % of the seeds; the twin itself ends within 0.02 of 0.044.
  If instead the learner ends within 0.02 of the own arm, own against twin does not hold from a blank start for this
  learner, and the note has to say that the own advantage is confined to Practice after Watching.

## Tenth addition (17:31 UK; all earlier runs read, note written): does the gain need depth? Trees of depth 1 and 2
- Why: the README's Setting asks that depth be a necessity. The note says that with one level the reader is exact and the
  second phase is zero "by the identity, not run". This addition runs it, and depth 2, so that the gain can be read
  against depth from 1 to 4 with the same learner, rates and counts (blank start; depth 3 and 4 are runs B, B4, Y4, Y5).
- Labels: N1 and N2 (renamed from D1 and D2 at 17:32 UK, while the jobs ran and before any output was read, because run D
  of the first registration already uses those labels; no prediction was changed). Jobs 4463266 and 4463267 (submitted
  17:31 UK) keep the stage names D1 and D2; their output is `B1_mix.jsonl` and `B2_mix.jsonl`.
- Seen before registering: ten batches of seed 0 at each depth (code check only, written to the scratchpad), and an exact
  check by enumeration of the 27 strings of depth 1: the tied reader equals the posterior of the writer (difference 3e-16)
  and the own-sample term has zero mean (3e-17) for random tables at three sharpnesses. No learning curve was seen.
- N1 (blank start, depth 1: one group, three tokens, fidelity 0.925; seeds 0 to 15; 16,384,000 samples; arms `em`, `ws`,
  `cws` and `cws_sym` at own shares 1/8 to 7/8).
  The world is in the model class and the one-pass reader is exact, so `em` is the likelihood gradient and the second
  term of `cws` adds noise and no drift. Per step the drift is the same at every share; the variance of the step is
  1/(1 - f) + 1/f times that of `em` (4 at f = 1/2, 9.1 at f = 1/8 and 7/8).
  - N1a: every arm ends below 0.005 nats (median) at every share; the start is at about 0.60 nats.
  - N1b: no own share of `cws` ends more than 0.001 nats below `em`. Expected order at the end: `em` lowest, own shares
    above it by the variance factor (unsure whether this is visible, the floor of `em` is about 2e-4 nats and the test
    set of 16,384 strings has an error of the same order).
  - N1c (unsure): the count at which the median loss first falls below 0.06 nats is, for `cws` at f = 1/2, within a
    factor 1.6 of that of `em` (two evaluation points). The drift is the same; the larger noise of the own term may move
    the escape from the flat start a little either way.
  - N1d (unsure): `cws_sym` ends within 0.002 nats of `cws` at every share. Its reader is not exactly the posterior (the
    per-state term is left to the bias), which matters only if rows differ in sharpness.
- N2 (blank start, depth 2: four groups, nine tokens, fidelities 0.925 and 0.95; seeds, counts and arms as in N1).
  - N2a (stall law): `em` and `ws` end with the level-2 rule at 0.55 to 0.68 of the world's (law: 0.851^3 = 0.615) and a
    median loss of 0.05 to 0.12 nats. Estimate 0.08: a top table at fidelity 0.95 x 0.851 = 0.808 against 0.95 is
    0.138 nats apart in class triples, and strings show about 0.58 of a class-level difference (ratio at a flat start,
    (7.07 - 9 x 0.60) / 4 = 0.42 against 0.72).
  - N2b: `cws` and `cws_sym` at f = 1/2 write the level-2 rule above 0.85 in at least 14 of 16 seeds and end below
    0.03 nats (median).
  - N2c: every own share of `cws` ends below `em` (median).
  - N2d (the scan): the gain, median loss of `em` minus that of `cws` at f = 1/2 at the end, is ordered
    |gain(1)| <= 0.001 < gain(2) < 0.2 < gain(3) = 0.49 < gain(4) = 1.93 (depth 4: `ws` minus `cws`, run B4 has no `em`).
- Kill line N: if at depth 1 an own share of `cws` ends more than 0.005 nats below `em`, or `cws` at f = 1/2 reaches
  0.06 nats more than a factor 2 earlier than `em`, the gain does not need depth for this learner, and the row
  "Depth necessary" of the note becomes "no".

## Eleventh addition (12 Dec, 00:36 UK): the learner as a network (dense layers in place of the given wiring)
- Why: the user answered the decisions of the note on 11 Dec, 23:50 UK: re-reading stored strings is acceptable; build the network
  version and then use a stored set small enough that the posterior mode differs from the world.
- Learner (`readback_net.py`): the same groups (9 units, one active), but every group is connected to every group of the layer
  below; writer weights, reader weights of its own with the writer's step (`cws_sym`), biases by use. Checked before any
  learning run (`check`): the tree solution planted in the dense network gives the tree code's loss (stall at depth 2: 0.0854
  both), the exact statistic is the gradient of the exact log-likelihood (finite differences, 5e-8), the rule strengths read
  from the tokens alone give the stall law (0.61 at level 2), importance sampling is 0.002 to 0.012 nats high with 256 readings.
- **First pilot, not registered** (depth 2, one tree, seeds 0 to 3, step size 3, 4,096,000 samples; arms `ws`, `wake`,
  `cws_sym` at own share 1/2, `exact`). What I expected when I wrote the code: the dense network behaves like the tree
  learner plus weak cross-talk; the open point was whether two groups settle on the same token triple. What came out:
  no arm finds the wiring. `exact` 0.26 to 0.76 nats, `wake` 0.48 to 0.93, `ws` 0.69 to 0.97, `cws_sym` falls to about 1.0 and
  then diverges (5.9 to 33 nats). In two learners opened after 2,048,000 samples (`exact` and `wake`, seed 0) the units of
  one group sit on different token triples (7 units on one triple and 2 on another; 8 and 1; 6, 2 and 1). I had not
  predicted this; the reason is clear in hindsight: a unit's growth out of the flat start depends on its own weights only,
  so the units of a group choose their triple independently, and a group that holds patterns of two triples can show only
  one of them per string.
- Runs F and D (submitted 00:30 UK, not read when this was written; 8 seeds, arms `wake`, `ws`, `cws_sym` at 1/2, `exact`):
  F: one level, three independent triples side by side (9 tokens, 3 groups); D: depth 2, one tree (9 tokens, 3 + 1 groups).
  Step sizes 1 (16.4M samples for F, 32.8M for D) and 0.3 (32.8M, 65.5M).
  - E1: a smaller step does not give the wiring. At depth 2 `wake` and `ws` end above 0.3 nats in at least 6 of 8 seeds at
    both step sizes.
  - E2 (unsure): `exact` goes on falling slowly and ends below 0.1 nats in at most 2 of 8 seeds at depth 2.
  - E3 (unsure): `cws_sym` does not diverge at step sizes 1 and 0.3 (loss at the end below the start in 8 of 8) and ends
    between `wake` and `exact` (median).
  - E4: in F (one level) the same mixing occurs: `wake` ends above 0.15 nats in at least 6 of 8 seeds.
- Runs Fg and Dg (submitted with them): every bundle of weights between a group and a group below gets a gain, drawn once
  and shared by the units of the group (log-normal, width 1 and 1.5, largest gain of a group 1; weight = gain x variable,
  so start and step size scale with it). Reasoning: units of a group then prefer the same children, which is the one thing
  the given wiring supplied that a dense layer lacks. Step size 3, 16.4M (F) and 32.8M (D) samples.
  - G1 (unsure): at width 1.5, `exact` in F ends below 0.05 nats in at least 3 of 8 seeds; without gains (run F) in at
    most 1 of 8.
  - G2 (unsure): at width 1.5, `wake` in F has all three triples each on one group of its own (read-out `ok1` = 3 at the
    end) in at least 3 of 8 seeds; without gains in at most 1 of 8.
  - G3 (unsure): `cws_sym` at step size 3 still diverges with gains in at least half of the seeds (the gains lower most
    step sizes but not that of the strongest bundle).
- Kill line E/G: if no arm, with or without gains, reaches the tree learner's losses (0.01 nats at depth 2 with own
  samples, 0.09 teacher only) in a majority of seeds, the note's statement stays "tables with given wiring", and the
  network version needs a binding mechanism that this candidate does not supply.
- Read at 00:44 UK (runs F at step size 1, Fg at widths 1 and 1.5; D runs still going). With gains the units of a group
  agree on a triple (weight energy outside the strongest parent 0.00 to 0.12 against 0.15 to 0.48 without), and learning
  goes triple by triple (losses 1.83, 1.21, 0.61, 0.00); two of eight seeds have all three triples after 16.4M samples in
  every arm, most others are at 0.61 with one triple left. Width 1.5 is slower.
- Runs Fw and Dw (submitted 00:45 UK, before the D runs were read; 8 seeds, step size 3, gains of width 1, arms `wake`,
  `ws`, `cws_sym`; loss by importance sampling, 64 readings): two and three times as many groups in the first layer as
  the world has triples (6 and 9 groups), at one level (16.4M samples) and at depth 2 (32.8M; also width 0.7 with 9 groups).
  Reasoning: a triple is taken by the first group whose strong bundles cover it; spare groups stay blank and write nothing.
  - W1 (unsure): with 9 groups, all three triples are taken (`ok1` = 3) by the end in at least 6 of 8 seeds for `wake`
    at one level; with 6 groups in at least 4 of 8.
  - W2 (unsure): at depth 2 with 9 groups, in the seeds where `wake` has all three triples its level-2 rule is at 0.5 to
    0.7 of the world's (the stall law, 0.61) and `cws_sym` in its seeds with all three triples is above 0.85.

## Twelfth addition (12 Dec, 00:38 UK; nothing of it run except a code check): a stored teacher set, tree learner
- Why: second half of the user's go-ahead. With N stored strings the posterior p_NN(W | X) has its mode away from the world,
  and the README says Practice "stops at the learner's own Bayesian prediction, never at p_star".
- Code: `readback_contrast.py mix --N --prior_sd`, arm `exact` (teacher strings only, exact posterior by sum-product). Code
  check: depth 2, N = 2048, 204,800 presentations, one seed, all four arms run (losses 0.46 to 1.9, far from converged).
- Run S (depth 3, wiring given, blank start, seeds 0 to 15, 16,384,000 presentations per run, teacher and own counted alike,
  batches of 1,024 drawn from the stored set with replacement): N = 256, 1,024, 4,096, 16,384, 65,536; arms `em`, `ws`,
  `cws_sym` at own share 1/2 (the first term re-reads stored strings, the second reads fresh own samples), `exact` (ascent
  on the likelihood of the stored set: it ends in the mode). Gaussian prior of width 3 on every writer logit (the world's
  logits have a spread of about 2); without a prior the mode of a small set has zero probabilities and no finite loss.
  `exact` also with fresh strings. Fresh-string values of run B: `em` 0.527, `ws` 0.576, `cws_sym` 0.044.
- Theory. (1) The mode: for a regular model the loss of the maximum-likelihood estimate is d / (2N) with d = 1,350 free
  table entries (486 + 648 + 216), so 0.010, 0.041, 0.165 at N = 65,536, 16,384, 4,096; below that the formula is not
  valid and the prior matters. (2) The read-back contrast on a stored set rests where the stored strings and the own
  samples read alike. That is not the mode: the reader's error averaged over the stored set differs from its average over
  the writer's law by a fluctuation of order N^(-1/2), the same order as the mode's distance from the world. So it is
  another estimator of the same set, with a loss c / (2N), c >= d, on top of its floor with fresh strings (0.044).
  (3) Teacher-only one-pass learners keep their stall (0.53 to 0.58) and add the fit to the set. (4) The stall weakens
  the deep rules, which acts like shrinkage; for small N a stalled learner can be nearer the world than the mode is.
- S1 (`exact`, median loss at the end): 0.015 to 0.05 at N = 65,536; 0.04 to 0.09 at 16,384; 0.15 to 0.35 at 4,096;
  above 0.6 at 1,024; above 1.5 at 256. With fresh strings below 0.03.
- S2 (`cws_sym`): 0.045 to 0.10 at N = 65,536; 0.07 to 0.20 at 16,384; 0.2 to 0.7 at 4,096; at every N at or above
  `exact` (median), and at most three times `exact` plus 0.05.
- S3 (`em`, `ws`): 0.5 to 0.7 at N = 65,536 and 16,384, with the level-2 rule at 0.55 to 0.68; above 0.6 at 4,096.
- S4 (own against teacher only, same stored set): `cws_sym` ends below `em` and below `ws` (median) at N = 4,096, 16,384
  and 65,536, and below the fresh-string `em` (0.527) at N = 16,384 and 65,536.
- S5 (unsure; the small-set end): at N = 256, `cws_sym` does not end below `em` by more than 10 % of `em`'s loss.
- S6 (the mode, not the world; unsure about the size): at N = 4,096 the law of `cws_sym` at the end is nearer to the law of
  `exact` on the same stored set than to the world: KL(exact || cws_sym) < 0.6 KL(world || cws_sym) (medians over seeds;
  both by sampling 100,000 strings).
- S7: the stored strings are fitted better than the world fits them (read-out `train` negative) by `exact` and by
  `cws_sym` at N <= 4,096, more so for smaller N.
- Kill line S: if `cws_sym` ends above `em` at N = 16,384 (median), the candidate needs fresh teacher strings, and the
  offline claim of the note (stored strings re-read) holds only for the late-checkpoint runs.

## Thirteenth addition (12 Dec, 01:12 UK; runs F, Fg, Fw, D, Dg, Dw and S read; no run with local fields read): local receptive fields at every offset
- Read before this was written (dense layers; marks in the results file). E1 held (depth 2: `wake` above 0.3 nats in 7 of 8
  seeds and `ws` in 8 of 8, at both step sizes), E2 held (`exact` below 0.1 in 0 of 8), E3 failed (`cws_sym` ends above
  its start in 1 and 2 of 8 seeds on one level, in 8 and 6 of 8 at depth 2, and is the worst arm in the median), E4 held;
  G1 and G2 failed (1 and 2 of 8 seeds with gains of width 1.5), G3 failed (no divergence with gains and three groups);
  W1 failed for 9 groups (4 of 8) and held for 6 (6 of 8); W2 failed (with gains the level-2 rule of `wake` is -0.02 to
  0.03 and that of `cws_sym` at most 0.21: the top group needs three bundles and the gains make two of them weak, a
  flaw of the design). Kill line E/G is met: no dense variant reaches the tree learner's losses in a majority of seeds.
  Two different things go wrong. (a) Binding, in every learner, the exact likelihood gradient included: units of one
  group settle on different triples, or two groups on one. (b) The read-back contrast adds an instability of its own
  where two groups can write the same tokens (spare groups: 3 to 6 of 8 seeds end above the start in four of five
  settings): two groups that read a teacher string alike are drawn independently when writing, the own sample is a
  compromise, it is read back as one pattern written too weakly, and the minus sign sharpens both groups. A dense
  seed that happens to bind shows the tree learner's result (step size 0.3, one seed each: `wake` 0.11 nats with the
  level-2 rule at 0.63; `cws_sym` 0.03 with the rule at 0.97).
- Also noted: from a shared start the reader that takes the writer's step has the writer's weights at all times
  (U = V transposed; only the biases differ), so `wake`, `cws_sym` and `cws_sym_twin` are networks with one weight per
  pair of units, as in a Boltzmann machine; `cws_symi` keeps a constant offset between the two.
- Question: how much of the wiring has to be given? Local receptive fields are the usual prior between "given" and
  "dense". `--lc 2`: every layer has a group at every offset; a group of layer l + 1 at offset j sees the groups j,
  j + 3^l, j + 2 x 3^l of the layer below (three adjacent tokens in the first layer); the top group is dense on all
  groups of the layer below. Depth 2: 7 + 1 groups; depth 3: 25 + 19 + 1. Of the first-layer windows only every third
  is a triple of the world, the others straddle two triples. Theory: a straddling window holds no rule at any level
  (pairs are uniform; two tokens of one triple and one of the next show the class of one child and nothing of its
  siblings'), so its group has no drive out of the flat start (with U = V transposed the first-order term cancels) and
  can only diffuse. No two groups can then write the same rule, so instability (b) has nothing to start from, and all
  units of the top group find the same three children, since only one triple of groups below carries classes tied by a
  rule. What I cannot settle on paper: every token is now written by up to three groups, so the diffusing weights of
  blank groups add noise; and the top group could recruit a blank group as a second route for a class.
- Checked before any learning run (`check`): the tree solution planted on the aligned groups, all others zero, gives
  the tree code's loss by importance sampling over all hidden layers but the top. Depth 2: world 0.0005 to 0.004 with
  64 to 1,024 readings; stall 0.095 to 0.097 on 1,024 strings (0.085 on 8,192). Depth 3: world 0.004 to 0.009 with 256
  to 1,024 readings; stall 0.494 to 0.503 (0.506). Rule strengths from 131,072 own samples: 0.619 and 0.252 (law 0.615, 0.241).
- Runs L2 (depth 2, 32.8M samples, seeds 0 to 15, step sizes 3 and 1) and L3 (depth 3, 32.8M samples, seeds 0 to 7,
  step size 3). Arms `wake`, `ws`, `cws_sym` at own shares 1/8, 1/4, 1/2, 3/4, 7/8, `cws_sym_twin` (second term read from
  the samples of a twin that practices alongside). Loss by importance sampling (depth 2: 4,096 strings x 128 readings;
  depth 3: 1,024 x 512); rule strengths from 65,536 and 131,072 own samples; `stray`: share of a layer's weight energy
  outside the bundles of the tree.
  - H1: the aligned first-layer groups take their triples and the others stay blank: for `wake` at depth 2 and step
    size 3, `ok1` = 3 at the end in at least 14 of 16 seeds and `stray1` below 0.2 (median).
  - H2 (unsure, because of the second route): `wake` ends at the stall law at depth 2: level-2 rule 0.50 to 0.72 in at
    least 12 of 16 seeds, median loss 0.07 to 0.16.
  - H3 (unsure, because of the noise of blank groups): `cws_sym` at own share 1/2, depth 2, step size 3: loss below 0.3
    at the end in at least 14 of 16 seeds, level-2 rule above 0.9 in at least 12 of 16, median loss at most 0.05 and at
    least 0.04 below that of `wake`.
  - H4: every own share from 1/8 to 7/8 ends below `wake` (median) at depth 2.
  - H5: the learner fed by a practicing twin ends above `wake` (median) and above 0.3 in at least 12 of 16 seeds; the
    twin itself (rows `|twin`) ends like `cws_sym`.
  - H6: `ws` ends within 0.05 nats of `wake` (median), with the level-2 rule at 0.50 to 0.72.
  - H7 (depth 3, unsure): `wake` ends with rules 0.95 to 1.05, 0.50 to 0.72 and 0.10 to 0.40 and a loss of 0.45 to 0.75
    in at least 6 of 8 seeds; `cws_sym` at 1/2 ends with the level-3 rule above 0.7 and a loss below 0.25 in at least 5 of 8.
  - H8: at step size 1 the order of the arms is that at step size 3 (H2 to H5 with the same thresholds).
- Kill line L: if `cws_sym` at depth 2 ends above 0.3 nats in more than 4 of 16 seeds at both step sizes, or its median
  is not below that of `wake`, the candidate needs the wiring given exactly; I then stop the network line and write up.

## Fourteenth addition (12 Dec, 01:17 UK; no run of it read): does the writing state remove the instability with spare groups?
- Why: the thirteenth addition explains the divergence of `cws_sym` with spare groups by two groups that read alike and are
  drawn independently when writing. If that is the reason, a reader that learns which group wrote (classic Sleep, from the
  units that wrote the own samples) should remove it with the writer's contrast step unchanged. Arm `cws_sleep`: the writer
  takes the step of `cws_sym`, the reader learns as in `ws` (and starts independently, as there).
- Runs Fw3x, Dw2x, Dw3g07x: the settings of Fw3, Dw2 and Dw3g07 (same seeds, same start of the writer), arm `cws_sleep`.
  - X1: `cws_sleep` ends above its start (1.83 nats on one level, 2.28 at depth 2) in at most 1 of 8 seeds in each of the
    three settings (`cws_sym`: 3, 5 and 6 of 8).
  - X2 (unsure): its median loss at the end is at most that of `ws` plus 0.05 in each setting.
  - X3 (unsure): at depth 2 it does not complete the level-2 rule either (below 0.3 in at least 6 of 8 seeds), because the
    gains slow the top group in every arm.
- If X1 fails, the explanation of the instability is wrong or incomplete, and the results file says so.

## Fifteenth addition (12 Dec, 01:46 UK; runs L2 at both step sizes, the three X runs' files and no M run read; L3 still running): past kill line L for one round
- Read at 01:40 UK (run L2, local fields, depth 2, 16 seeds; losses by importance sampling). H1 held (`ok1` = 3 in 16 of 16,
  `stray1` 0.12). H2 failed: `wake` never writes the level-2 rule (0.00 in 16 of 16 at both step sizes; loss 0.52 and 0.46).
  H3 failed: `cws_sym` at 1/2 ends at 34.9 nats at step size 3 and 0.99 at step size 1, above 0.3 in 16 of 16. H4 failed
  (every own share ends above `wake`). H5 held in the letter (the twin-fed learner ends above `wake` and above 0.3 in 16 of
  16) but says little, since the twin and the learner on its own samples fail as well. H6 failed in one half: `ws` is at the
  stall law (level-2 rule 0.62 in 16 of 16, loss 0.113 and 0.099) and far below `wake`. H8 failed. **Kill line L is met**
  by the losses at the end.
- Why one more round. The curves show the predicted effect in a window and then lose it. At step size 1 `cws_sym` at 1/2
  has the level-2 rule at 0.97 and a loss of 0.063 after 9.1M samples (classic wake-sleep: 0.62 and 0.10 at the end), and
  then the loss creeps up (0.19 at 17M, 0.99 at 33M) while the share of the top group's weight energy outside the bundles
  of the tree grows (0.07, 0.21, 0.49); at step size 3 the same happens earlier (0.27 nats at 2.6M, then tens of nats).
  The cause I suspect is the one named as a risk in the thirteenth addition, and it is a property of my network code, not
  of the rule. With U = V transposed the bundles of a blank group are neutral to first order, and the statistic taken at
  the drawn unit puts additive noise of about 0.012 x step size per step into each of their weights (batches of 1,024):
  a random walk to logits of order 1 within 32,000 steps. The tree learner's statistic is averaged over the unit of the
  upper group (q in place of the drawn unit); for a blank upper group that gives all its units the same step, which is a
  bias, and the homeostasis removes it. For a blank lower group under an active upper group (the top group's bundles to
  straddling groups) the noise stays additive in either form, and only a restoring force holds it.
- Two changes, each a standard element and neither specific to the result: `--rb`, the averaged statistic (same mean;
  checked on 409,600 strings: largest difference of the means 9e-4 at an rms of 1.4e-2), and `--decay`, a Gaussian
  prior on all weights (the README's weight prior; decay 3e-4 per unit step size biases a learned logit by about 0.01
  in probability). A third run takes the dense top away (`--lc 1`), so that no bundle from an active group to a blank
  group exists. Loss also by counting 2,097,152 own samples over all 19,683 strings (`loss_h`, no use of the reader;
  bias 0.004 at the world), `junk`: rms weight in bundles outside the tree, `sig`: inside.
- Runs M (depth 2, local fields, 16 seeds, batches of 1,024, arms `wake`, `ws`, `cws_sym` at 1/2): M0 as L2 at step size 1
  with the new read-outs; M1 `--rb`; M2 `--decay 3e-4`; M3 both; M4 both at step size 0.3 and 98.3M samples; M5 `--rb`
  with the local top; M6 the local top without `--rb`. All others 32.8M samples at step size 1.
  - J1 (M0): for `cws_sym` the counted loss at the end is within a factor 1.5 of the importance-sampled one and above
    0.5; `junk2` ends above 1 and `junk1` above 0.3 (medians).
  - J2 (M1): `junk1` at the end is less than half of M0's; `junk2` is within a factor 1.5 of M0's; the counted loss still
    ends above 0.3 in at least 12 of 16 seeds.
  - J3 (M5): `cws_sym` ends with the level-2 rule above 0.9 in at least 14 of 16 seeds, a counted loss of at most 0.06
    (median) and at least 0.03 below that of `ws`; `junk1` below 0.2.
  - J4 (M6): `junk1` ends above 0.3 and the counted loss of `cws_sym` above 0.15 (median).
  - J5 (M3, M4): `junk2` ends below 0.6 at step size 1 and below 0.35 at 0.3; at step size 0.3 `cws_sym` ends with the
    level-2 rule above 0.9 in at least 12 of 16 seeds and a counted loss of at most 0.08 (median), below that of `ws`.
  - J6 (unsure): `wake` keeps the level-2 rule below 0.3 in at least 12 of 16 seeds in every run with the dense top.
    No prediction for `wake` with the local top.
- Kill line M: if in no run `cws_sym` ends with a counted loss below that of `ws` in at least 12 of 16 seeds, the network
  line stops here.

## Sixteenth addition (12 Dec, 02:30 UK; runs L3, M0, M1, M2, M3, M5 and M6 read; M4 still running, not read): the importance-sampled loss was wrong; follow-up runs with the averaged statistic
- Read at 02:10 to 02:30 UK (16 seeds each; counted loss, median at the end, of `cws_sym` at 1/2 | `ws` | `wake`):
  M0 (as L2 at step size 1) 0.056 | 0.095 | 0.447; M1 (`--rb`) 0.014 | 0.094 | 0.444; M2 (`--decay 3e-4`) 0.023 | 0.458 |
  0.177; M3 (both) 0.022 | 0.457 | 0.448; M5 (`--rb`, local top) 0.013 | 0.094 | 0.093; M6 (local top) 0.048 | 0.095 | 0.106.
  Level-2 rule of `cws_sym` at the end: 0.94, 0.99, 0.90, 0.90, 0.99, 0.94; of `ws` without decay 0.61 to 0.62 (the stall law).
- **The importance-sampled loss is not a valid read-out for `cws_sym` without `--rb`.** In M0 it ends at 0.767 where the
  counted loss is 0.056: the reader is the proposal, and a reader with noise in its weights is a poor one. The marks of
  H3, H4 and H8 at step size 1 and the "creep to 0.99 nats" of the fifteenth addition rest on that estimate. What is
  real: the loss rises from 0.028 (9.1M samples) to 0.056 (32.8M) while `junk1` grows from 0.34 to 0.56. At step size
  3 the damage is real by either read-out: counted loss 1.5 and 1.7 with the level-2 rule at 0.15 and 0.16 on the two
  kept seeds of run KL2 that I counted (importance-sampled: 42 and 27). A copy of the reader tuned by Sleep on the
  writer's samples, or a mixture of tempered readers, does not repair the estimate (14 and 25 nats on the first seed).
  For `ws` and `wake` the two read-outs agree to 0.02.
- Marks. J1 failed in its first half (counted 0.056, not above 0.5 and not within a factor 1.5 of 0.767); its second half
  held (`junk2` 1.51, `junk1` 0.56). J2 failed (`junk1` 0.17, less than half of M0's: held; `junk2` 0.95 against 1.51, a
  factor 1.6; counted loss above 0.3 in 0 of 16 seeds). J3 held (level-2 rule above 0.9 in 16 of 16, counted loss
  0.013, 0.081 below `ws`, `junk1` 0.16). J4 failed in its second half (`junk1` 0.54; counted loss 0.048, not above
  0.15). J5 at step size 1 (M3): `junk2` 0.13, held; the step-size-0.3 half waits for M4. J6: held in M0, M1 and M3
  (`wake` below 0.3 in 16, 15 and 14 of 16), failed in M2 (7 of 16; with decay and the statistic at the drawn unit
  `wake` reaches the stall law in 8 of 16). H7 (run L3, depth 3, step size 3) failed in both halves: `wake` ends with
  rules 0.75, 0.62, -0.02 and `cws_sym` with 1.00, 0.91, 0.00 (and an importance-sampled loss of 39, not valid); no arm
  writes the level-3 rule, `ws` included (-0.01). **Kill line M is not met**: `cws_sym` ends below `ws` by the counted
  loss in 16, 16, 16, 16 and 15 of 16 seeds in M0, M1, M2, M5 and M6. In M3 it does so in 16 of 16 only because decay removes the
  level-2 rule of `ws`; against `ws` without decay (0.094) it would in 11 of 16.
- What the diagnosis round says. (i) The averaged statistic removes the noise of blank groups (`junk1` stays at its
  start, 0.16, in M1 and M5; without it 0.56 and growing); with it `cws_sym` ends at 0.013 to 0.014 with the local and
  with the dense top. (ii) Noise in the top group's weights to blank groups (`junk2` 0.95 in M1, growing) does not
  touch the writer's law, since blank groups write nothing; it does spoil the reader as a proposal (importance-sampled
  0.090 against 0.014). (iii) Decay is a poor cure: it biases the learned rules (level 2 at 0.90), removes the level-2
  rule of `ws` altogether (its escape rate from the flat start, about 2e-4 per step, is below the decay rate), and
  together with the averaged statistic it leaves `cws_sym` flat at level 2 in 5 of 16 seeds (escape rate about 6e-4 per
  step against a decay of 3e-4, and no noise left to start the escape). I drop decay.
- Code changes before the follow-up runs: the averaged statistic computed with batched matrix products (agrees with the
  earlier form to 1e-15, three times faster); `loss_b`: for more than 9 tokens the counted loss of every block of 9
  tokens, mean over blocks (planted world 0.008 with 1,048,576 samples, planted stall 0.091 against 0.083 + 0.008 from
  the tree code); `loss_lo`: the importance-sampled loss from an eighth of the readings, as a check.
- Run P2 (depth 2, `--lc 2 --rb`, step size 1, 32.8M samples, 16 seeds, batches of 1,024, weights kept): `wake`, `ws`,
  `cws_sym` at own shares 1/8, 1/4, 1/2, 3/4, 7/8, `cws_symi` (reader and writer start independently and keep a constant
  offset), `cws_sym_twin`. Counted loss from 2,097,152 own samples.
  - K1: `cws_sym` at every own share ends with the level-2 rule above 0.9 in at least 14 of 16 seeds and a counted loss
    at least 0.03 below that of `ws` in at least 14 of 16. (At 1/2 this repeats M1 with the faster code.)
  - K2: the expected step does not depend on the own share, only its noise does. So the number of samples at which the
    median level-2 rule first passes 0.5 differs by at most a factor 2 between the shares 1/4, 1/2 and 3/4, and counted
    in teacher strings the share 3/4 is at least 1.5 times faster than 1/4. Unsure for 1/8 and 7/8.
  - K3 (unsure): `cws_symi` ends with the level-2 rule above 0.9 in at least 12 of 16 seeds and a counted loss within 0.03
    of `cws_sym` at 1/2 (medians).
  - K4: the learner fed by a practicing twin ends with a counted loss above that of `cws_sym` at 1/2 in at least 14 of
    16 seeds and above 0.06 in at least 12 of 16; the twin itself ends within 0.01 of `cws_sym` (median). Reason: its
    second term is the twin's law, so its step vanishes once the twin has learned, wherever the learner then stands.
- Runs P3l (`--lc 1 --rb`: 25 + 19 + 1 groups, the top group sees its three children of the tree) and P3d (`--lc 2 --rb`:
  the top group is dense on all 19 groups below). Depth 3, step size 1, 65.5M samples, 8 seeds, arms `wake`, `ws`,
  `cws_sym` at 1/2, weights kept. Loss by importance sampling (1,024 strings x 512 readings; `loss_lo` with 64), block
  loss from 1,048,576 own samples, rules from 131,072 own samples. Reference values: stall law 1, 0.615, 0.24 with a
  loss of 0.51; all rules but the root's: 0.38.
  - K5 (P3l): `cws_sym` ends with rule strengths above 0.95, 0.9 and 0.8 at levels 1, 2 and 3 in at least 6 of 8 seeds,
    a block loss of at most 0.04 and an importance-sampled loss of at most 0.10 (medians).
  - K6 (P3l): `ws` ends with the level-2 rule at 0.50 to 0.72 and the level-3 rule below 0.45 in at least 6 of 8 seeds;
    importance-sampled loss 0.45 to 0.75 (median).
  - K7 (P3l, unsure): `wake` ends like `ws` by the same two criteria.
  - K8 (P3d, unsure: 16 of the 19 groups under the top group are blank and add noise to what it reads): `cws_sym` ends
    with the level-3 rule above 0.8 in at least 5 of 8 seeds; `wake` and `ws` end with it below 0.3 in at least 6 of 8.
  - K9: in `cws_sym` the median rule strength passes 0.5 at level 1, then level 2, then level 3, and level 3 within 4
    times the samples of level 2 (tree learner: 2.5 times).
- Kill line P: if `cws_sym` ends with the level-3 rule above 0.8 in fewer than 5 of 8 seeds in both P3 runs, the network
  result holds for two levels only, and the note says so.
- Not run, and said so in the note: the exact likelihood gradient and reweighted wake-sleep in the network with local
  fields (both exist for the tree learner only).

## Seventeenth addition (12 Dec, 03:05 UK; P2, P3l, P3d and M4 running, none of them read beyond two progress peeks): the cure from the literature in the network; node moves of the P3 jobs
- Progress peeks so far, for the record (no mark rests on them): P2 `cws_sym` at 1/2, seed 0, step 12,000 of 32,000: counted
  loss 0.014, level-2 rule 0.99; the twin of `cws_sym_twin`, seed 0, step 16,000: 0.011, 0.99. P3d before its move,
  seed 0, step 4,000 of 64,000: `cws_sym` rules 1.00, 0.44, -0.01, `ws` 0.99, 0.00, 0.00. M4 at step 62,000 of 96,000,
  seed 0: counted loss 0.021, level-2 rule 0.90.
- Node moves. P3l started on a slow node (no state after 21 minutes) and was cancelled and started from scratch twice
  more, last at 02:55 UK on gpu-xd670-30 (job 4465050); P3d was cancelled at step 2,000 to 4,000 and resumed from its
  state files on the same node (job 4465051). Settings and code unchanged; no P3 result had been read.
- Why this addition: the sixteenth lists reweighted wake-sleep in the network as "not run". For the tree learner it is
  the baseline that matters (16 weighted readings per teacher string reach the loss of Practice without any own sample
  in the writer's step), so the network result should not be reported without it.
- Code (`readback_net.py`, arms `rwsP`, `rwswwP`): P readings of every teacher string by the one-pass reader, each
  weighted by p_W(x, h) / q_R(h | x), normalized per string; the writer takes the weighted wake step with the statistic at
  the drawn units (the average over a group's unit is not valid under the weights); the reader learns from dreams as in
  `ws` (`rwsP`) or from the same weighted readings (`rwswwP`, no own sample at all); reader and writer start
  independently, as in `ws`. Checked before the runs: with one reading the writer's step is the wake statistic and the
  reader's step is Sleep toward the drawn units (differences 1e-16 and 0); the mean step approaches the exact
  likelihood gradient with the number of readings (rms difference 0.017, 0.007, 0.003 for 1, 16, 256 readings on 64
  strings, the exact statistic having rms 0.009). Budget: as `ws`, half of the samples are dreams for the reader
  (`rwsP`); `rwswwP` uses teacher strings only. Readings are not counted as samples.
- Run R2 (depth 2, `--lc 2`, step size 1, 32.8M samples, 16 seeds, arms `rws4`, `rws16`, `rwsww4`, `rwsww16`; counted loss
  from 2,097,152 own samples; weights kept). Compared with P2 (`cws_sym` at 1/2, `ws`).
  - Q1: `rws16` ends with the level-2 rule above 0.9 in at least 12 of 16 seeds and a counted loss of at most 0.03
    (median). If so, the gain of Practice over teacher-only learners is, in the network as in the tree learner, a gain
    over one-pass readers only, and the note says so.
  - Q2: `rws4` ends between `ws` and `rws16`: level-2 rule 0.75 to 0.95, counted loss above that of `rws16` and below
    0.09 (medians).
  - Q3 (unsure): `rwswwP` ends within 0.01 of `rwsP` in the counted loss for both P (medians).
  - Q4 (unsure): counted in samples (teacher strings plus dreams), the median level-2 rule of `rws16` passes 0.5 no
    later than that of `cws_sym` at 1/2 in P2, and at least twice as early as that of `ws`. (In the tree learner weighted
    readings opened a level several times faster than Practice; my prediction then, that they would be no faster than
    classic wake-sleep, failed.)
  - Q5: no creep. `junk1` of `rws16` stays below 0.3, and its counted loss at the end is within 0.01 of its lowest
    value. Reason: for a teacher-only learner the wake step pulls the weights of a blank group back; only in the
    contrast do the two pulls cancel.
- Run R3l (depth 3, `--lc 1`, as P3l, arm `rws4` only, 8 seeds). `rws16` at depth 3 is not run now (about 8 hours).
  - Q6 (unsure: blank start, network): `rws4` ends with the level-2 rule at 0.7 to 0.9 and the level-3 rule at 0.4 to
    0.75, importance-sampled loss 0.1 to 0.35 (medians). Tree learner from the late checkpoint: 0.81, 0.61 and 0.20.
- No kill line: these are baselines. What they decide is one sentence of the note, whether the teacher-only cure works
  in the network as well.
- Note (03:29 UK). P2 and M4 have finished and are read (marks in the results file). The two P3 jobs ran 24 processes on 12
  cores (24 hyperthreads); at 03:25 UK, right after a save of every state file, I cancelled them and resubmitted both
  with 48 CPUs on the same node (jobs 4465062, 4465063); they resume from the state files (P3l at step 8,000 to 14,000,
  P3d at 20,000 or later). Settings and code unchanged. Peeks at state files before this note, for the record: P3d
  `cws_sym` at 13.7M samples has the level-3 rule at 0.02 to 0.83 across the 8 seeds (rising), `ws` at 20.3M has rules
  1.00, 0.61, 0.00; P3l `cws_sym`, seed 0, at 10.2M: 1.00, 0.99, 0.71. R2, seed 0: `rws16` at 11.3M samples has a
  counted loss of 0.008 with the level-2 rule at 0.97, `rws4` at 14.0M 0.029 and 0.84, `rwsww16` at 8.2M 0.010 and 0.94.
  The importance-sampled loss of P3d `cws_sym` jumps between evaluations at similar rule strengths (0.29 at a level-3
  rule of 0.24, 0.69 at 0.61, seed 0): with the dense top it is not a valid read-out there either, and K8 is marked by
  the rule strengths, as registered.
- Note (03:37 UK). R3l was restarted in the same way at 03:36 UK (job 4465065, 16 CPUs for its 8 processes; resumed at step
  12,000). M4 read: J5 failed in its second half (see the results file).

## Eighteenth addition (12 Dec, 04:33 UK; all runs of additions 11 to 17 finished and marked): sixteen weighted readings at three levels
- Read before this was written (marks by `readback_net_figure.py verdicts`, in the results file): K1 to K9 held, kill
  line P not met; Q1, Q2, Q3, Q5, Q6 held, Q4 failed in its first half (`rws16` passes half strength of the level-2 rule
  at 5.98M samples, `cws_sym` at 4.83M, `ws` at 17.31M). At three levels with the top group wired: `cws_sym` rules 1.00,
  0.99, 0.98 in 8 of 8 seeds, block loss 0.018; `rws4` 1.01, 0.81, 0.61, block loss 0.038; `ws` 1.00, 0.62, 0.24.
- Why: at two levels 16 weighted readings end below Practice (0.009 against 0.014), at three levels only 4 readings
  were run, and they are far behind. Whether the teacher-only cure covers three levels in the network is the sentence
  of the note that this decides. In the tree learner 16 readings were ahead of Practice at depth 3 and behind at depth 4.
- Run R3l16: as R3l (depth 3, `--lc 1`, step size 1, 8 seeds, weights kept) with the arm `rws16`, for 32.8M samples
  (half of R3l: `rws4` was flat from 20M samples on). 32 CPUs and two BLAS threads per process for speed; code unchanged.
  - Q7 (unsure): `rws16` ends with the level-2 rule above 0.9 and the level-3 rule above 0.8 in at least 6 of 8 seeds,
    block loss at most 0.025, importance-sampled loss at most 0.08 (medians). If so, 16 readings do at three levels
    what Practice does, without an own sample in the writer's step. If the level-3 rule stays below 0.8, the number
    of readings needed grows with depth in the network as it did in the tree learner.
  - No kill line: a baseline.

## Nineteenth addition (12 Dec, 06:18 UK; R3l16 still running, peeked at for progress only): the reader on a frozen writer's samples
- Why: the user asked (05:29 UK) whether recognition is ahead of generation and whether the two improve in lockstep.
  The answer from the runs in hand (results file, "Is the reader ahead of the writer?") is: in lockstep, ahead no, and
  the step is computed on the reader's side. The README's Must-show "recognition and generation improve each other"
  has a second half that was never run: the reader should approach its Bayesian prediction faster on the improving
  writer's proposals than on proposals of the writer frozen at the checkpoint.
- Theory, before the run. With the writer frozen at the stall, its samples keep their weak rules (61 and 24 %), so the
  bracket of the rate law stays open and the reader's tables keep growing along the world's rules. A sharper reader
  reads the class no better than a reader with the world's rules (`reading_of_teacher`-style chain: fidelity 0.651,
  0.381 at the world's rules; 0.653, 0.384 for a reader that assumes fidelity 0.9999 at levels 2 and 3) and scores worse
  (log score -0.498, -1.069 at the world's rules; -0.597, -1.398 at an assumed fidelity of 0.995; -0.765, -1.961 at
  0.9999). So the reader should improve its reading without the writer as far as the moving writer lets it, and then
  run away in confidence, because nothing closes the bracket.
- Run V: `readback_contrast.py arms --ck S --arms cws_sym_wfrozen --seeds 0 32 --suffix _wfrozen` (new arm: `cws_sym`
  with the writer's update switched off; everything else as `S_arms_sym`: checkpoint S, depth 3, 32 seeds, B = 512,
  step size 3, 3.07M teacher strings and 3.07M samples of the frozen writer). Reference: `cws_sym` in `S_arms_sym`
  (ends at `read2`, `read3` = 0.649, 0.381; `ll2`, `ll3` = -0.515, -1.112; `tread - oread` below 0.003 at both levels;
  at the checkpoint: 0.623, 0.259; -0.497, -0.963; 0.172, 0.185). Medians over seeds.
  - V1 (fairly sure): the reader improves without the writer: `read2` >= 0.639 and `read3` >= 0.37 at the end, and
    `read3` >= 0.33 at 0.15M samples (moving writer: 0.351 there).
  - V2 (fairly sure): the bracket stays open: `tread2 - oread2` >= 0.085 and `tread3 - oread3` >= 0.09 at the end.
  - V3 (unsure about the size): the reader runs away in confidence: `ll2` <= -0.60 and `ll3` <= -1.40 at the end.
  - V4 (the README's second half; fairly sure): from 0.3M samples on, `ll3` with the frozen writer is below `ll3`
    with the moving writer at every evaluation. Note that with the moving writer `ll3` also falls below its checkpoint
    value, so "approaches its Bayesian prediction" can hold only relative to the frozen writer.
  - V5 (check of the arm): the writer's rules and the loss stay at their checkpoint values (`valid2`, `valid3`, `loss`
    within 0.005 of the first row).
  - No kill line: a read-out on an existing learner. If V1 fails because the reading collapses (tables without a
    restoring force), the reader needs the writer to keep its reading, which would be "improve each other" in a
    stronger sense than V4.

Results of all runs: `experiments/READBACK_CONTRAST_RESULTS.md` (every prediction above marked held or failed).
