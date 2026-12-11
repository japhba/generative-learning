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

Results of all runs: `experiments/READBACK_CONTRAST_RESULTS.md` (every prediction above marked held or failed).
