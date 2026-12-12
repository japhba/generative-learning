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

## Twentieth addition (12 Dec, 13:15 UK; nothing of it run): passed strings as positives (README validation section)
- Why: the user asked (12:07 UK) whether a toy can match the README's two validation bullets better (own generations
  as positives in weights; practice samples in context), possibly dropping read-back contrast. Before proposing a new
  world, this checks on the existing learners what the plainest positives rule does in this one: a wake step on
  strings that pass a pass/fail verdict, credited where the learner reads them (tokens only, no minus phase).
- Theory, before the run (fidelities are contrasts, probability = (1 + 2 f) / 3).
  - A group writes a rule of strength f as a valid triple with probability (1 + 2 f^3) / 3, so the stalled writer
    (f = 0.925, 0.808, 0.594) writes valid triples at 0.861, 0.685, 0.473 and a string that passes at every one of its
    13 groups with probability about 0.04 (teacher strings: about 0.17). Checking needs only the ranking: for a triple
    of exactly read children the reader's most probable state has probability f-dependent 0.99, 0.97, 0.82 if the
    triple is valid and at most 1/3 (0.31, 0.27) if one child is off.
  - A string that passes is noise-free, so its children are read almost exactly. A wake step on such strings with a
    parent drawn from the reader's posterior has the map f' = f (1 + f + f^2) / (1 + 2 f^3) per round (fixed points 0
    and 1; growth of order f^2 near 0; 0.594 -> 0.815 -> 0.97). So passed strings leave the stall, and they end at the
    noise-free rules, not at the world's fidelity (0.95): the loss must rise again.
  - The same statistic comes from any source of passed strings (the identity for positives with an exact verdict, here
    for a pass/fail verdict: the law of the positives is "valid strings", up to which valid strings). The dialect
    measured earlier (own read 3 % better at level 1) sits in the noise of the token rows and should be absent from
    noise-free strings.
  - Multiplying the writer's logits by one factor does the same sharpening without any sample.
- Script `verified_positives.py`. Token verdict: a group is valid if the letters of its three children sum to zero
  (letter of a child above the tokens: first minus second letter of its own children); a string passes if all 13
  groups are valid. Own check: the reader is "sure" of a string if in one reading every group's most probable state
  has probability above 1/2; score = sum over groups of the log of that probability.
- Part A, evaluation only: checkpoint S (the stall), 32 seeds, medians; twin of seed s = seed s xor 1.
  - A1 (fairly sure): pass rate of own samples 0.03 to 0.05, of teacher strings 0.15 to 0.19.
  - A2 (fairly sure): writer logits x 4 at levels 2 and 3: `valid2` >= 0.99, `valid3` >= 0.95, pass rate >= 0.22
    (the token rows cap it at 0.26); x 4 at every level: pass rate >= 0.9.
  - A3 (fairly sure): own check on own samples: precision (passes | sure) >= 0.9, recall (sure | passes) >= 0.6; on
    the twin's samples read by the learner both within 0.05 of the own values.
  - A4 (fairly sure): the best of P own samples by the score passes with probability >= 0.4 at P = 16 and >= 0.85 at
    P = 64 (a perfect check: 0.48, 0.93); the twin's samples as candidates: within 0.05 of own at P = 16 and 64;
    teacher strings as candidates: >= 0.9 at P = 16; uniform random tokens: <= 0.01 at P = 128.
  - A5 (follows from A2 and A4): one sample of the writer with logits x 4 at every level passes more often than the
    best of 64 at temperature 1.
  - A6 (unsure about the size): the population loss of the checkpoint with writer logits x beta at levels 2 and 3,
    lowest over beta in {1.25, 1.5, 2, 3, 4}: below 0.35 (from 0.58; expected 0.2 to 0.3; Practice 0.21, read-back
    contrast 0.20).
- Part B, training from checkpoint S: 16 seeds (0 to 15), 3,000 steps. Each step: 256 accepted strings, wake step at
  levels 2 and 3 with weight 1 at the states the reader draws (step size 3; token rows and root untouched), then
  Sleep on 256 own samples. No teacher string unless stated. Arms: `acc_own` (own samples that pass the token
  verdict), `acc_self` (own samples the reader is sure of), `acc_twin` (samples of the frozen twin that pass),
  `acc_clean` (strings of the noise-free world: no writer of the learner's kind involved), `acc_teacher` (teacher
  strings that pass), `acc_own_mix` (`acc_own` plus a classic wake step on 256 fresh teacher strings per step).
  Strength = (valid - 1/3) / (0.905 - 1/3), as before.
  - B1 (fairly sure): `acc_own`, `acc_twin`, `acc_clean`, `acc_teacher`: strength >= 0.95 at levels 2 and 3 after
    100,000 accepted strings (from 0.61, 0.24); pass rate of own samples at the end >= 0.2.
  - B2 (fairly sure; the source does not matter): at 25,000 and at 100,000 accepted strings the medians of these four
    arms differ by less than 0.05 in strength at each level.
  - B3 (fairly sure): `acc_self` ends with strength >= 0.9 at both levels; the precision of its check stays >= 0.9.
  - B4 (shape fairly sure, numbers unsure): the four arms' loss is lowest (between 0.10 and 0.35) before 150,000
    accepted strings and ends at least 0.2 above its lowest value, with strengths above 1.
  - B5 (unsure): `acc_own_mix` ends with strength 0.75 to 0.92 (level 2) and 0.45 to 0.75 (level 3), loss 0.25 to
    0.50, within 0.03 of its lowest value.
  - B6 (cost): `acc_own` draws about 25 own samples per accepted string at the start and at most 5 at the end;
    `acc_teacher` about 6 throughout.
- Part C, the frontier (checkpoint S-early, level 3 unwritten): `acc_own`, `acc_clean`, 16 seeds, 3,000 steps.
  - C1 (unsure): `valid3` crosses 0.6 within 768,000 accepted strings in at least half of the seeds under both arms
    (earlier: the signed ratio verdict credited where read left 16 of 32 seeds below 0.40 after 6.1M samples).
  - C2 (unsure): where level 3 opens, the loss stays above 0.25.
- What decides what. B1 failing (no rise): passed strings are not read almost exactly, and the claim that pass/fail
  positives leave the stall falls. B2 failing with `acc_own` ahead of `acc_twin` and `acc_clean`: this world does
  have an own-form effect on passed strings and stays a candidate for the validation section. A5 and A6 holding: in
  this world the gain of practice with a pass/fail verdict is a recalibration of confidence that one factor on the
  logits gives as well. No kill line: read-outs and short runs on existing checkpoints.

- Additions after Part A was read (13:22 UK; Parts B and C still running and not read). A3 failed: the reader is "sure"
  of 20 % of the own samples and only 18 % of those pass. Reason, read off the earlier row analysis (`S_rows`): a
  broken triple has three candidate states, and which of them writes it is a neutral direction along which the rows
  have drifted, so the reader, trained on the writing state, does know which state wrote most broken triples. The
  score still ranks passing strings first (A4). Two read-outs and one arm are added, none of them run before this
  line was written:
  - Second own check (`agree`): read the string with the most probable state at every level; accept it if it is what
    the writer's most probable choices write from that reading (tokens at level 1, classes of the children above).
    A3' (fairly sure): precision >= 0.95 and recall >= 0.9 on own samples; within 0.03 of that on the twin's samples.
  - A7 (fairly sure): one factor per deep level on the writer's logits (levels 2 and 3 separately, grid 1.25 to 2 and
    1.5 to 4): lowest loss <= 0.25 (one common factor: 0.288 at 1.5).
  - Arm `acc_self2` (as `acc_self`, with the second check): B3' (fairly sure): strength >= 0.95 at both levels after
    100,000 accepted strings, precision of the check >= 0.95 throughout. `acc_self` (first check) is now expected to
    fail B3: its accepted strings are mostly broken above level 1 and are credited to the state that owns the break.

## Twenty-first addition (12 Dec, 14:29 UK; all runs of the twentieth addition read and marked): whose passed strings open an unwritten level

Seen in Part C (not predicted): from S-early, the learner's own passed samples bring `valid3` above 0.6 after fewer
accepted strings than noise-free world strings in 16 of 16 seeds (median 115,000 against 185,000; the evaluation grid
is geometric, so the ratio per seed is one of 1.27, 1.61, 2.04). At the stall (Part B) the sources did not differ.
Reading on paper: at the stall every rule is ranked right and any noise-free string sharpens it; at an unwritten level
the learner still has to choose which state stands for which rule, and its own passed samples carry its own tentative
choices (the pass-rate gain of a softmax row from a passed sample is proportional to the probability it already gives
that choice, 8 Dec). Three arms test this, same settings as Part C (S-early, 16 seeds, 3,000 steps of 256 accepted
strings, credit where read at levels 2 and 3, then Sleep on 256 own samples):

- F1 (fairly sure). `acc_twin` (a twin frozen at its own S-early checkpoint; its samples that pass the token
  verdict): the twin's passed strings are valid strings with nearly uniform top-level rules, so they act like
  noise-free world strings. `valid3` above 0.6 in at least 12 of 16 seeds, median crossing between 150,000 and 235,000
  accepted strings, later than `acc_own` in at least 13 of 16 seeds. Loss lowest between 0.15 and 0.30, at the end
  below 0.6 (no collapse).
- F2 (fairly sure). `acc_teacher` (teacher strings that pass): as F1.
- F3 (unsure). `acc_own_mix` (own passed samples, plus a classic wake step on 256 teacher strings per step): opens
  level 3 in at least 12 of 16 seeds, median crossing at most 235,000 accepted strings; strength at level 3 at the end
  between 0.45 and 0.8; loss at the end between 0.25 and 0.45.
- F4 (fairly sure). `acc_self2` (the learner's second own check in place of the token verdict): a check made of the
  learner's own reading and its writer's most probable choices cannot know a rule the writer has not written. Its
  precision against the token verdict is at most 0.5 at the start, `valid3` is at most 0.5 at the end in at least 12
  of 16 seeds, and the loss ends above its start.

What would count against the reading: `acc_twin` or `acc_teacher` crossing as early as `acc_own` (then the lead of
own samples over noise-free strings in Part C is something else), or `acc_self2` opening the level.

## Twenty-second addition (12 Dec, 14:37 UK; the runs of the twenty-first addition finished but not read): a top code smaller than the world's set of rules

Why. With the complete code of the learner so far, own and foreign passed strings are worth the same (Part B): every
learner reads every valid string, and no learner prefers some valid strings to others. The README's validation
bullet needs a valid foreign string that the learner reads worse than a valid own one. The plainest way to get one:
the learner has fewer states at the top than the world has top-level rules, so it cannot hold every rule sharply.

On paper (`dialect/ml_small_code.py` in the scratchpad, exact EM on one noise-free group, 400 starts): a group with K
states and equal use writes a mixture of K product rows. The best maximum-likelihood fit to the 9 valid triples
writes a valid triple with probability 0.444 (K = 3: every state spread over three triples, one of each class), 0.75
(K = 6: three states on one triple each, three states spread over two triples that share one child) and 1 (K = 9).
A learner that commits its K states to K triples writes a valid triple with probability 1 and gives the other
9 - K triples probability zero (infinite population loss). So maximum likelihood on teacher strings, and a wake step
on any fixed foreign source of valid strings, should leave a small top code spread out, and only a source that
follows the learner's own choices can commit it: from a state spread over two triples with share p for one of them,
passed own samples move p toward p^2 / (p^2 + (1 - p)^2), unstable at 1/2 (rate 1 per replacement of the row); from
the K = 3 fit the three triples of a state grow apart with rate 1.5. With the blur of the stall (top rule at strength
0.59) the spread-out states write valid triples with probability (1 + b^3 / 2) / 3 = 0.37 (two triples) and 0.36
(three), a state on one triple 0.47.

Build (`dialect_positives.py`): the learner of `judged_wake_sleep.py` with `k_top` = 6 or 3 states in the root group
(prior and reader of the other root states switched off; levels 1 and 2 keep 9 states; homeostasis averages over the
root states that exist). Only the top is small, so own samples keep uniform token pairs (a missing top rule shows in
four tokens at the earliest). Watching: classic wake-sleep from a blank start, 10,240,000 teacher strings, checkpoint
W. Practice as in Part B (256 accepted strings per step by the token verdict, credit where read at levels 2 and 3,
Sleep on 256 own samples, 3,000 steps), arms `acc_own`, `acc_own_free` (the same without homeostasis during
practice), `acc_twin` (a twin frozen at its W), `acc_clean`, `acc_teacher`. `acc_own` leaves checkpoints after 100
and 300 steps (M100, M300) and at the end (P). Stage 2 from P, 1,000 steps: `acc_own`, `acc_twin` (the twin frozen at
its own P: another dialect), `acc_clean`. `cross`: at W, M100, M300 and P, the learner's second own check and the
best of P candidates on own strings, the twin's (same checkpoint) and noise-free world strings. 16 seeds per `k_top`.
Read-outs of the root's table over child classes: `top_share` (share of a state's valid mass on its most probable
triple, median over states), `top_committed` (states with share above 0.6), `top_forms` (distinct triples among
them).

Predictions:
- S1 (fairly sure). Watching: `valid2` within 0.03 of 0.685 in at least 12 of 16 seeds for both `k_top` (the small top
  does not change level 2).
- S2 (unsure of the numbers). Watching: `valid3` between 0.37 and 0.45 for `k_top` 6 and between 0.33 and 0.39 for
  `k_top` 3 (the full learner: 0.47); `top_committed` between 2 and 4 of 6 (median 3) and at most 1 of 3, each in at
  least 12 of 16 seeds.
- P1 (fairly sure). Every source sharpens level 2 as in Part B: strength at level 2 at least 0.95 after 100,000
  accepted strings.
- P2 (unsure: homeostasis may hold a state on several triples, since a committed top need not use the children's
  states equally). `acc_own`: `valid3` at least 0.9 at the end and `top_share` at least 0.9, in at least 12 of 16
  seeds for both `k_top`. `acc_own_free`: the same, at least as often.
- P3 (fairly sure). `acc_clean`, `acc_teacher`, `acc_twin`: `valid3` at the end at most 0.80 (`k_top` 6) and at most
  0.50 (`k_top` 3) in at least 12 of 16 seeds; `top_committed` at most 4 of 6 and at most 1 of 3.
- P4 (fairly sure). Pass rate of own samples at the end: `acc_own` at least 0.2; the three foreign arms at most 0.21
  (`k_top` 6) and at most 0.13 (`k_top` 3). Population loss: `acc_own` ends above its start in at least 12 of 16
  seeds; the foreign arms have their lowest loss below their start.
- X1 (fairly sure). At P the second own check accepts at least 0.9 of the learner's own passing samples. Of passing
  strings from the twin and from the noise-free world it accepts at least 0.8 of those whose top rule is among the
  learner's committed rules and at most 0.2 of the others; so the accepted share of world strings is within 0.1 of
  `top_forms` / 9.
- X2 (unsure). Best of 64 candidates by the learner's score: at W own and twin within 0.03; at M100 or M300 own
  above twin by at least 0.05 in the median and in at least 12 of 16 seeds (the twin's candidates carry top-level
  errors the learner cannot check where their rule is not its own); at P the difference is at most 0.05 again (the
  twin then writes valid tops).
- Q1 (fairly sure). Stage 2: `acc_own` keeps `valid3` at least 0.9. `acc_clean` and, for twins whose committed rules
  are not the learner's (shared rules fewer than `top_forms`), `acc_twin` bring `valid3` below 0.85 (`k_top` 6) and
  below 0.6 (`k_top` 3) within 1,000 steps in at least 12 of 16 seeds: foreign positives undo the commitment.

What would count against: own passed samples not committing the top (P2 fails for both arms): then this learner has
no dialect and the idea needs another carrier. Foreign passed strings committing it as well (P3 fails): then
commitment is not own-specific. Both would be reported as such.

## Twenty-third addition (12 Dec, 14:40 UK; Watching of the twenty-second addition running, nothing of it read): the positives arms scored per problem

Why. The population loss asks the learner for every valid string; a transformer experiment scores task success, where
one valid answer per problem is enough. Read-out for the second score (`verified_positives_problems.py`): a problem
is a top-level rule (the root's state, 9 of them, uniform and not learned), a solution any string that passes every
check and shows that rule. From the stall checkpoint, `acc_own` and `acc_clean` as in Part B, 8 seeds, measured on
200,000 own samples: pass rate per problem (lowest and highest of the 9), the top-level rules shown by passing
samples, and the entropy of the forms of the three level-2 groups among the passing samples of a problem (27
combinations in the world, ln 27 = 3.30). At the checkpoint (seed 0, read before this was written): pass rate 0.035
to 0.039 over the problems, 9 rules shown, entropy 3.29.

- R1 (fairly sure). `acc_own` after 768,000 accepted strings: the lowest pass rate over the 9 problems is at least
  0.18 and all 9 rules are shown (entropy at least 2.1 of 2.20): no problem is lost. The entropy of solutions per
  problem is at most 2.0: the loss of 10 nats is fewer different solutions per problem.
- R2 (fairly sure). `acc_clean`: lowest pass rate at least 0.18, 9 rules, entropy of solutions at least 3.2.

## Twenty-fourth addition (12 Dec, 14:59 UK; Watching, the stage-1 arms and `cross` of the twenty-second addition read, stage 2 running and not read): problems, and the own check on the small top

Seen so far (twenty-second addition): own passed samples commit the small top in 16 of 16 seeds for both sizes, the
three foreign sources leave it spread out; with 3 root states the committed rules are the three rules of one class in
16 of 16 seeds (the commitment that uses the children equally), so counted per top-level rule or per class the
committed learner covers less than the spread-out one. Two additions.

(a) Problems. A transformer experiment gives the problem and scores the answer. Here: the problem is the class of the
root (3 problems), given with every string, and the root has one state per problem (`--labeled`, `k_top` 3). The root
state is then never read: for a teacher string it is the class of its root, for an own sample the problem it was
written for; the levels below are read as before. The verdict asks that a string passes every check and shows the
class of its problem. The world has three rules per problem (A = 0, 1, 2). On paper: maximum likelihood for one
product row is the product of the marginals, and over the three rules of a class every child's class is uniform, so
Watching leaves the root's rows flat whatever the number of teacher strings; a committed row writes one rule.
Read-outs: `solve` (an own sample passes and shows its problem's class; `solve_min`: the lowest of the three
problems; at most 0.26 while level 1 keeps its token noise), `top_right` (the root's probability of the three
triples of the problem's class, 1/9 for a flat row). 16 seeds, Watching 10,240,000 teacher strings, then 3,000 steps
of 256 accepted strings; arms `acc_own`, `acc_own_free`, `acc_twin` (frozen at its W), `acc_clean`, `acc_teacher`
(foreign strings come with their own problem and are credited to its root state).
- L1 (fairly sure). Watching: `top_right` within 0.03 of 0.111, `valid3` within 0.03 of 0.333, `solve` below 0.015,
  in at least 14 of 16 seeds.
- L2 (fairly sure for `acc_own_free`, unsure for `acc_own`: a rule per class cannot use the children equally, so
  homeostasis works against it). At the end `top_right` at least 0.9 in at least 12 of 16 seeds; `solve_min` at
  least 0.2 (`acc_own_free`, at least 14 of 16 seeds) and at least 0.15 (`acc_own`, at least 12 of 16).
- L3 (fairly sure). `acc_clean`, `acc_teacher`, `acc_twin`: `top_right` at most 0.2 and `solve` at most 0.05 at the
  end in at least 14 of 16 seeds (level 2 sharpens, the top stays flat: 0.26 / 9 = 0.029).
- L4 (fairly sure). Population loss: the own arms end above their start; the foreign arms have their lowest loss
  below their start.

(b) The own check in place of the verdict on the small top without problems (`acc_self2` from W, `k_top` 6 and 3).
- T1 (fairly sure, `k_top` 6). A state spread over two rules passes the check only with the rule its most probable
  choices write, so the check breaks the tie by itself: precision of the check at least 0.9 at every evaluation,
  `top_share` at least 0.9 and `valid3` at least 0.8 at the end, each in at least 12 of 16 seeds.
- T2 (unsure, `k_top` 3). The precision of the check at W is 0.4: `valid3` at most 0.6 at the end in at least 10 of
  16 seeds (the top commits to triples that are no rule, as at the unwritten level).

## Twenty-fifth addition (12 Dec, 15:12 UK; read so far: all of the twenty-second addition including stage 2, Watching with problems (L1), `acc_self2` on the small top (T1, T2); practice with problems running, not read): what in a passed own sample is special

On paper. For any source `p_src` that covers the passing strings,

    < v(x) grad log p_W(x) >_{p_W}  =  < (p_W(x) / p_src(x)) v(x) grad log p_W(x) >_{p_src} :

the step on passed own samples is the step on passed foreign strings weighted by the learner's own probability of
them. So a passed own sample carries nothing that a passed foreign string lacks; what differs is the law the strings
are drawn from, which for own samples sits on the learner's own choices. (The mirror image of the identity of the
twentieth addition: own samples weighted by `p_star / p_W` are teacher strings.) Two foreign sources that have one of
the two properties of that law each:
- `acc_twin_P`: narrow, but not the learner's choices: the passed samples of a twin frozen at its `P` (it has
  practiced and committed its own top), given to the learner at W.
- `acc_teacher_self`: broad, but selected by the learner: teacher strings that pass the verdict and the learner's
  second own check (the hard form of the weight `p_W`).
Linearized at a flat top (`k_top` 3, a source of three rules, reader at its Sleep optimum): a state's excess share of
a rule triples per replacement of its row, so a narrow foreign source should commit a blank top at least as fast as
own samples do (rate 1.5).

Runs: both arms from W, `k_top` 6 and 3, 16 seeds, 3,000 steps; rows now also count drawn strings (`G`). Stage 2
(`acc_twin` from P) is rerun with the rule of every root state stored at the end (`--suffix _forms`; the stored run
kept only counts): its `valid3` has been seen (it falls and comes back), the rules it ends on have not.

- N1 (fairly sure for `k_top` 3, unsure for 6). `acc_twin_P`. `k_top` 3: `valid3` at least 0.9 at the end and the
  three rules the learner ends on are the twin's, in at least 12 of 16 seeds; median crossing of `valid3` > 0.6 at
  most 1.3 times that of `acc_own` (64,128 accepted strings). `k_top` 6: `valid3` at the end above `acc_teacher` of
  the same seed in at least 12 of 16 seeds and at least 0.8 in at least 8 (the twin's own top is at 0.72 to 0.98).
- N2 (fairly sure for `k_top` 6, unsure for 3). `acc_teacher_self`. `k_top` 6: `top_share` at least 0.9 in at least
  12 of 16 seeds, `valid3` at the end at least 0.8 in the median and above `acc_teacher` of the same seed in at least
  12 of 16. `k_top` 3 (a flat row's most probable triple is a rule in one case of three, and a state whose most
  probable triple is no rule accepts no teacher string): at least one state committed in at least 12 of 16 seeds,
  `valid3` at the end above `acc_teacher` of the same seed in at least 12 of 16, at least 0.9 in fewer than 8.
- N3 (fairly sure). Draws. At the end `acc_own` accepts at least 0.2 of the strings it draws, `acc_teacher_self` at
  most 0.13 (`k_top` 6) and 0.07 (`k_top` 3): once committed, own samples are 2 to 4 times cheaper per accepted
  string. In the first 100 steps it is the other way round for `k_top` 6 (own below 0.06, self-selected teacher
  strings above 0.08).
- N4 (the read-out of stage 2; fairly sure). At the end of stage 2 with a practiced twin's passed samples the rules
  the learner ends on are the twin's: all three in at least 12 of 16 seeds (`k_top` 3); at least 4 of 6 in at least
  12 of 16 seeds (`k_top` 6).
- N5 (with problems, run after practice with problems has finished; fairly sure). `acc_twin_P` from W: `top_right`
  at least 0.9 and `solve_min` at least 0.2 at the end in at least 12 of 16 seeds (a row can copy the one rule the
  twin shows for its problem). `acc_teacher_self` (the own check with the problem as root state): a row whose most
  probable triple is no rule of its class accepts nothing, so `top_right` at the end at most 0.5 in at least 12 of
  16 seeds (unsure).

Reading. If N1 and N2 hold, the advantage of own passed samples over the teacher's and over a twin's of equal stage
is the advantage of a source that sits on one choice per state, and own sampling is the way to such a source that
needs neither another learner that has already practiced nor a second look at every teacher string; where they
fail, something else in the own sample matters and has to be named.

## Twenty-sixth addition (12 Dec, 15:48 UK; read so far: practice with problems (L2 to L4), N1, N4, N2 for 6 root states; N2 for 3 states and N5 partly, their last jobs running): the own share at which a state commits

Why. Passed own samples alone lose the other ways of solving a problem, teacher strings alone leave the top flat.
What does a mixture do, and how much of it has to be the learner's own?

On paper (`dialect/mix_theory.py` in the scratchpad). One root state per problem; the world has n rules for the
problem; the state writes its m children independently, with weight w_a on the child classes of rule a. Of the
strings credited to the state a share alpha are its own passed samples, which show rule a with probability
w_a^m / sum_b w_b^m, and 1 - alpha are teacher strings, which show every rule equally:

    w  <-  alpha w^m / sum_b w_b^m  +  (1 - alpha) / n .

At the flat point a deviation is multiplied by m alpha per replacement of the row: teacher strings alone, and any
own share below 1/m, leave the state flat; above 1/m it commits in part. The threshold is set by the number of
children that have to agree, not by the number of rules. For m = n = 3 the mass on the rules of the problem,
sum_a w_a^3, at the fixed point is 0.111 for alpha up to 0.30, then 0.171 (alpha = 0.375), 0.282 (0.5), 0.577
(0.75), 1 (1); the transition is weakly discontinuous (a committed branch exists from alpha = 0.32). For m = 2, 4, 6,
9 the flat point loses stability at 0.50, 0.25, 0.17, 0.115.

Run (`acc_own_mix:alpha`): the learner with problems from W, 3,000 steps of 512 strings, a share alpha of them own
samples that pass the verdict and show their problem's class (as many for every problem, so that a problem that
passes more often does not take the others' share) with credit where read at levels 2 and 3, the rest teacher
strings with their problems in a classic wake step at every level; Sleep on 256 own samples; no homeostasis during
practice. Shares 0.125, 0.25, 0.375, 0.5, 0.75, 1; 8 seeds.

- M1 (fairly sure). `top_right` at the end within 0.05 of 0.111 for shares 0.125 and 0.25, and at least 0.95 for
  share 1, each in at least 7 of 8 seeds.
- M2 (unsure of the numbers: teacher strings are noisy and read with errors, which the theory takes as flat).
  Medians of `top_right` at the end within 0.06 of 0.171, 0.282, 0.577 for shares 0.375, 0.5, 0.75; increasing with
  the share from 0.25 on in at least 7 of 8 seeds.
- M3 (fairly sure). `solve_min` at the end at least 0.2 for share 1 in at least 7 of 8 seeds, at most 0.05 for
  shares 0.125 and 0.25, and increasing in the median over the shares in between.
- M4 (fairly sure). Population loss at the end: within 0.25 of its value after Watching for shares 0.125 and 0.25;
  increasing with the share from 0.375 on (medians); above 5 nats only for share 1.

## Twenty-seventh addition (12 Dec, 16:26 UK; read so far: everything above, all runs of the twenty-second to twenty-sixth additions): a verdict the learner has learned

Why. Where the learner has to choose, its own check fails as the verdict (T1, T2): the check asks whether the writer
would write the string from its reading, and a state spread over two rules writes their mixtures as readily as the
rules. So the commitment by own passed samples has so far needed a verdict from outside (the token verdict). A verdict
of the learner's own need not go through its writer.

The verdict from memory. At W the learner reads fresh teacher strings with its most probable states and counts, for
every group, the triple of states of the group's three children (the three tokens at level 1), per problem at the
root when problems are given. A triple is known if it was read more often than a uniform draw of triples would give
(more than 1/27 at level 1, 1/729 above). A string passes if the triple of every group is known (at the root: known
for its problem). The memory is built once, from 200,000 teacher strings at W, and kept through practice; it uses no
tokens of the verdict, no labels of states and no parameter.

On paper. In a teacher string a group shows a valid triple of child classes with probability 0.95^3 = 0.857 (0.79
for tokens), on 243 of the 729 triples of child states (9 of 27 token triples). If the children's states were read
without error a valid triple would be read 2.6 times as often as the uniform rate and an invalid one 0.21 times
(tokens: 2.4 and 0.31). Misread children move mass from valid triples to their neighbors; with one child in three
misread (more than the reader's error at level 1; its error at level 2 at the stall is not known to me) a valid
triple is still read about 1.4 times as often as the uniform rate and an invalid one about 0.8 times. With 200,000
strings the uniform rate is 274 counts per triple, so sampling noise is not the limit. What can go wrong: misreadings
are not uniform, so single invalid triples next to many valid ones may come out known at the top, where the learner
after Watching reads worst.
If the memory separates valid from invalid triples, its verdict equals the token verdict on every string whose
groups the reader reads right, which own samples that are valid below the failing group are. Practice with it should
then go as with the token verdict. It is not bound to the learner's own rules: it knows the triples of all nine
top-level rules, and it accepts valid strings of any source, so the teacher's and a twin's strings that pass it are
the foreign arms already run (P3, L3).

Runs (arm `acc_own_mem`; its first row, before any step, is the read-out at W; 16 seeds; no homeostasis
during practice, as in `acc_own_free`):
- K1 (fairly sure for levels 1 and 2, unsure for the top). At W, on 65,536 own samples and 65,536 teacher strings:
  of the strings the memory passes, at least 0.95 pass the token verdict (and show the class of their problem, where
  problems are given); of the strings that pass the token verdict, the memory passes at least 0.8; each in at least
  12 of 16 seeds, for 3 and 6 root states and with problems.
- K2 (fairly sure if K1 holds). Practice from W with the memory in place of the token verdict, 3,000 steps: `valid3`
  at least 0.9 at the end in at least 12 of 16 seeds (3 and 6 states); with problems `top_right` at least 0.9 and
  `solve_min` at least 0.2 in at least 12 of 16 seeds. Of the own samples the memory passes, at least 0.9 pass the
  token verdict at every evaluation in at least 12 of 16 seeds (the memory is fixed while the reader moves).
- K3 (on paper, read from the same rows; fairly sure). At the end of practice the memory still passes valid world
  strings outside the learner's rules: of noise-free world strings at least 0.8, where the second own check of the
  committed learner passes 3/9 and 6/9. So in context a learner that judges candidates by its memory would do as
  well with a twin's candidates as with its own; the difference of X2 belongs to the own check.

## Twenty-eighth addition (12 Dec, 16:44 UK; read: K1 to K3, all three failed; the counts of the top tables of seeds 0 and 5 of each learner): the memory with another threshold

What was read. K1 failed for own samples: the memory is exact at levels 1 and 2 (9 and 243 known triples in every
seed) but at the top it knows about 30 invalid triples next to the 243 valid ones (with problems about 55 next to 81
per problem), so of the own samples it passes at W only 0.88 (3 states), 0.90 (6) and 0.59 (problems) pass the token
verdict. K2 failed: practice with it takes the top to triples that are no rule (`valid3` 0.001 with 3 states, 0.49
with 6; `top_right` 0.000 with problems), with the precision falling from the first evaluation on. In the two seeds
looked at, the invalid triples the memory knows sit on a few states of each child (the states the reader gives most
often when it misreads), so credit for them adds up on those states.
Looked at after the fact, in seeds 0 and 5: with problems the valid triples of a table are read 2.8 to 4.9 times as
often as the uniform rate and the invalid ones at most 1.7 times, so the uniform rate was the wrong place for the
threshold and half of the table's largest rate separates the two exactly (0 invalid known, 0 valid missed, in all six
tables). Without problems the two overlap (valid 1.0 to 2.3, invalid up to 1.5): the reader after Watching puts only
half of the teacher's top-level triples on valid ones, and no threshold is exact.

A repair after the fact, so the 14 other seeds are the test. Arm `acc_own_mem2`: as `acc_own_mem`, a triple is known
if it was read at least half as often as the most frequent triple of its table. 16 seeds, 3,000 steps.
- K4 (fairly sure). At W with problems: of the own samples the memory passes at least 0.98 pass the token verdict and
  show their problem's class, and of those that do the memory passes at least 0.9, in at least 14 of 16 seeds.
  Without problems the precision on own samples is below 0.95 in at least 12 of 16 seeds, for 3 and for 6 states.
- K5 (unsure: the memory is fixed while the reader narrows with the writer; the first memory, read by the reader
  after practice under the token verdict, passed only 0.27 and 0.29 of noise-free world strings in the two seeds).
  With problems: `top_right` at least 0.9 and `solve_min` at least 0.2 at the end in at least 12 of 16 seeds.
- K6 (fairly sure). Without problems practice ends as with the first memory: `valid3` below 0.6 at the end in at
  least 10 of 16 seeds, for 3 and for 6 states.

## Twenty-ninth addition (12 Dec, 17:14 UK; read: everything above; nothing of this addition run): are the samples of the practiced learner still like teacher strings on the surface?

The README's Setting asks that own samples and teacher strings are alike on the surface, down to second-order
statistics of the tokens. The note so far only argues that the top-level commitment shows in no statistic of fewer
than four tokens. That leaves out what own-only positives do to the choices the verdict does not see.

On paper. In a passed string the form a of a state is free: a group's tokens (a, a - s, a + s) sum to zero for every
a, and so do the letters of a state's children. By the identity of the twenty-first addition the expected credit of
passed own samples is the gradient of the pass rate, which does not depend on the forms. So the expected update of a
row's form probabilities is zero and every row does a random walk. Per step a logit moves with standard deviation
(lr / B) sqrt(tot p (1 - p)), with tot the visits of the row in a step and p = 1/3: 0.029 at level 2 (tot = 256 / 9)
and 0.051 at a root with three states (tot = 256 / 3). After 100, 300 and 3,000 steps that is 0.29, 0.51 and 1.6 at
level 2. Homeostasis holds the mean over the states of a parent flat, not the single rows.
Tokens: singles, and pairs inside one level-1 group, stay flat under homeostasis (they depend on the mean over the
parent's states only). A pair of tokens in two different level-1 groups deviates in second order in the rows'
deviations, by about sigma^2 / 3 per cell with sigma the standard deviation of a row's form probabilities (0.064,
0.11 and about 0.25 at the three times): 0.0014, 0.004 and 0.02 against a cell value of 1/9. Two sets of 200,000
teacher strings differ by 0.001 per cell. The statistic of the earlier note (squared distance of the frequency
vectors of own samples and teacher strings, over the same distance between two sets of teacher strings; 1 means not
told apart at this N) should then be near 3, 17 and several hundred for pairs.
With teacher strings interleaved the rows are pulled back: for the learner with problems and an own share of 3/4
the stationary standard deviation of a logit is 0.15, the deviation per cell 0.0004, the statistic about 1.2.

Measurement (`dialect_surface.py`): N = 200,000 strings per set, 16 seeds, learners with 3 and 6 root states and
with problems; checkpoints W, M100, M300 (after 100 and 300 steps of `acc_own`) and P (after 3,000 steps); statistic
as above for single tokens and for all 351 pairs of tokens; the same for passed own samples against passed teacher
strings (the positives of the arms; N = 50,000 passed strings per set), and for a twin's samples in place of teacher
strings. End states of `acc_own_free` and, with problems, of `acc_own_mix:0.75` are stored by rerunning these arms
with `--save_end` (the reruns have to give the stored rows).
- S1 (fairly sure). At W the pair statistic is below 3 in the median over seeds for each of the three learners, and
  the statistic of single tokens below 5 at every checkpoint (the arms W to P have homeostasis).
- S2 (fairly sure of the direction, unsure of the size). The pair statistic rises from W through M100 and M300 to P
  in the median for each learner, and is above 30 at P.
- S3 (fairly sure). The same for the positives: passed own samples against passed teacher strings, pair statistic
  above 30 at P and below 3 at W.
- S4 (fairly sure). At P a twin's samples are told apart from the learner's own by pairs as well (statistic above
  30), at W they are not (below 3).
- S5 (fairly sure). Without homeostasis (`acc_own_free` at the end) single tokens tell own samples from teacher
  strings as well: statistic above 30 for singles and for pairs, for each learner.
- S6 (unsure: the estimate above ignores the partly committed root). With problems and an own share of 3/4 the pair
  statistic at the end is below 3 and the single-token statistic below 5 in the median.

If S2 holds, the practiced learner of this section does not meet the Setting's surface condition, and what restores
it (S6) is the arm that commits only in part.

Added 17:18 UK, before the run it is about (read so far of this addition: one test job, seed 0, 3 root states,
N = 20,000: pair statistic 1.08 at W and 70.6 at P; nothing else). If S2 and S6 hold, the share of 3/4 keeps the
surface and commits only in part (`top_right` 0.57). On paper a share of 0.9 does better on both: the fixed point of
the own-share law has weight 0.933 on the main class of every child, so `top_right` = 0.933^3 = 0.81; the teacher's
tenth pulls the form rows back with a stationary standard deviation of 0.24 of a logit, a deviation per cell of
0.0009 and a pair statistic near 2. Run: `acc_own_mix:0.9`, with problems, seeds 0 to 7, 3,000 steps, end state
stored.
- S7 (fairly sure of the first two, unsure of the last). With an own share of 0.9, at the end and in the median:
  `top_right` between 0.7 and 0.9 and `solve_min` at least 0.15; pair statistic below 5 and single-token statistic
  below 5; population loss between 2 and 8 nats (0.80, 1.5 and 23 at shares 0.5, 0.75 and 1).

Added 17:31 UK, before the run it is about (read so far of this addition: all of S1 to S7; S6 and the surface part
of S7 failed, and I had overlooked that the mixed arm runs without homeostasis, so its single tokens drift in first
order). Is the drift of the forms a diffusion, as argued above, or a part of the rule? If it is a diffusion, its
variance per step falls with the number of accepted strings per step while the expected update, and with it the
commitment, stays. Run: 3 root states, `acc_own` from W with homeostasis, 2,560 accepted strings per step in place
of 256 (same learning rate and 3,000 steps, so ten times the strings), 16 seeds, in a checkpoint folder of its own
(`/ceph/scratch/jbauer/dialect_positives_b10`).
- S8 (unsure). At the end `valid3` is at least 0.9 in the median, as with 256 strings per step (0.97). The mean
  total-variation distance of a pair table from the teacher's is below 0.02 (0.077 with 256 strings per step; on
  paper a tenth of it) and the pair statistic at N = 200,000 below 30 (601 with 256; on paper near 7).

Added 17:46 UK, before the run it is about (read so far: all of S1 to S8 and the two measurements on the forms that
are in the results file: the forms of level-1 states become a code for the level-2 state that wrote them, and the
reader reads by it). The code sits in the rows of level 2, which the verdict does not need to change: the choice
that is open is at the top. Run: `acc_own` from W with homeostasis, the passed own samples credited at the top level
only (`--top_only`; Sleep as before), 256 strings per step, 3,000 steps, 16 seeds, 3 and 6 root states, in a
checkpoint folder of its own (`/ceph/scratch/jbauer/dialect_positives_top`).
On paper: the rows of level 2 are not touched, so their forms stay flat. At the root the forms of the level-2
states are free as well; with 3 root states on three forms of one class, homeostasis leaves each row no freedom
(each of its three forms has to be used equally), with 6 root states two rows share a class and can split its forms.
- S9 (fairly sure for 3 root states, unsure for 6). 3 root states: `valid3` at the end at least 0.9 in the median;
  pair statistic below 3 and single-token statistic below 3 at the end (N = 200,000); mean distance of a pair table
  below 0.005; the form of a level-1 state tells less than 0.02 nats about the level-2 state that wrote, and the
  reading of passed own strings changes by less than 0.005 when the forms are redrawn; population loss at the end
  below the 10.2 nats of the credit at both levels. 6 root states: `valid3` at least 0.8 in the median, and the pair
  statistic below 30 (754 with credit at both levels).

Added 17:51 UK, before the runs it is about (read: S9; with credit at the top level only the top commits in 16 of
16 seeds for 3 and for 6 root states, `valid3` ends at 0.86 and 0.87, pairs and single tokens stay as after
Watching, and the population loss ends at 1.6 and 1.4 nats). Is the difference between own and foreign positives
still there under this credit? Runs, same folder: `acc_teacher`, `acc_twin` and `acc_clean` with `--top_only`,
16 seeds, 3 and 6 root states; `cross` at the new P checkpoints (practice in context).
- S10 (fairly sure). Passed teacher strings, a twin's passed samples (equal stage) and noise-free strings leave
  `valid3` at the end below 0.6 with 3 root states and below 0.75 with 6, in the median; own is above each of them
  in at least 14 of 16 seeds. The population loss of the teacher arm ends below that of the own arm.
- S11 (fairly sure for 3 root states). In context at the new P: the best of 64 own candidates passes at 0.9 or more
  for both learners; with a twin's candidates below 0.8 for 3 root states.

Added 17:59 UK, before the runs it is about (read: S10 held; S11 held for own candidates and failed in the median
for a twin's, because in 10 of 16 seeds the twin ended on the learner's three rules; where it did not, 0.47 against
0.92). The learner with problems under credit at the top level only. Runs, same folder: `acc_own` (homeostasis),
`acc_own_free` (none) and `acc_teacher`, `--labeled --top_only`, 16 seeds; surface statistics at the ends.
On paper: with one rule per problem homeostasis cannot be met at the root (twenty-second addition), and without
it nothing holds the forms of the level-2 states that the root writes: a row is visited 85 times a step, so its
form logits walk 0.05 a step, 2.8 in 3,000 steps, and the classes of the level-1 groups, which the forms of level 2
set, are then no longer uniform. That shows in pairs of tokens inside a level-1 group, in first order.
- S12 (unsure). Without homeostasis: `top_right` at the end at least 0.8 in at least 14 of 16 seeds, and
  `solve_min` above that of the teacher arm in 16 of 16 seeds; the statistic of pairs inside a level-1 group above
  30, that of pairs from two level-1 groups below 3; population loss above 5 nats. With homeostasis: `top_right`
  at least 0.8 in fewer than 14 of 16 seeds, and the pair statistic below 5.

Results of all runs: `experiments/READBACK_CONTRAST_RESULTS.md` (every prediction above marked held or failed).
