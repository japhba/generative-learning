# Judged wake-sleep on a noisy Z_3 tree: results

11 Dec 2026. Protocol: `experiments/JUDGED_WAKE_SLEEP_PROTOCOL.md`. Script: `experiments/judged_wake_sleep.py`,
figures and numbers: `experiments/judged_wake_sleep_figure.py`. Data:
`/nfs/gatsbystor/jbauer/generative-learning/results/judged_wake_sleep/`. Write-up: `tex/judged_wake_sleep.tex`.
All numbers are medians over 32 seeds with the range over seeds in brackets, unless stated. Loss = KL(world || writer)
in nats on 16,384 test strings. Samples count teacher strings and own samples alike.

## Outcome of every registered prediction

Run F (start at the predicted fixed point, homeostasis on; file `F_arms`):
| | prediction | outcome |
|---|---|---|
| F1 | classic wake-sleep stays at the predicted fixed point | held, 32/32: valid2 0.684, valid3 0.468, read (0.850, 0.622, 0.259), loss 0.550 [0.546, 0.561] |
| F2 | `practice` below 0.1; `sleep` unchanged | held, 32/32: 0.073 [0.056, 0.087]; `sleep` moved by less than 0.0001 |
| F3, F4' | the three twins end above their start, never below `readcredit` after 20,000 strings | held, 32/32: end 30 to 35 nats; lowest median 0.44 to 0.47 at 30,000 to 49,000 strings |
| F4 (first version) | `twin_live` within a factor 1.5 of `readcredit` | failed in the pilot (diverges); replaced before the main run |
| F5 | `readcredit` within a factor 1.5 of `practice` | held: 0.067 against 0.073 |
| F6 | `exact` lowest at every count | held: 0.011 [0.008, 0.014] |
| F7 | after Sleep: read2 0.651, read3 0.381, log score (-0.498, -1.069), each within the stated margin | fidelities held (0.648 to 0.650, 0.376 to 0.378); log score of level 3 missed (-0.990 and -1.005, margin 0.04), level 2 at the edge (-0.521, -0.539) |
| F8 | `relapse` ends above 0.4 | held, 32/32: 0.068 at the switch, 0.544 [0.532, 0.554] at the end |

Runs S (blank start; files `S_watch`, `S_arms_r`, `S_arms_early`) and M (`M_mix`):
| | prediction | outcome |
|---|---|---|
| L1 | Watching ends with loss in (0.45, 0.70), valid2 within 0.03 of 0.685 | held, 32/32: 0.581 [0.572, 0.663], valid2 0.685, valid3 0.468, read3 0.258 |
| L2 | `practice` below 0.15 in at least 75 % of seeds | **failed, 0/32**: lowest median 0.213 at 1.39M own samples, 0.232 [0.198, 0.283] at 3.07M |
| L2 | `teacher` above 0.45, `relapse` above 0.4, twins above their start | held, 32/32: 0.588 [0.580, 0.673]; relapse 0.210 then 0.586; twins 49 to 57 nats |
| E1 | level 3 at chance at the early checkpoint | held, 32/32: valid3 0.338 [0.328, 0.356] |
| E2 | `practice` and `flywheel` bring valid3 above 0.6 in at least half the seeds | held, 32/32: 0.863 [0.692, 0.879] and 0.845 [0.718, 0.860] |
| E2 | `readcredit` leaves valid3 below 0.40 in at least 75 % of seeds | **failed as stated**: 16/32 below 0.40 (median 0.400, largest 0.551); none above 0.6; its loss ends at 1.76 |
| E3 | `teacher` ends at valid3 0.47 +- 0.05 with loss above 0.5; `practice` below it from 1M on | held, 32/32: valid3 0.468, loss 0.579; `practice` below at every count |
| M1' | judged at or below classic at every own share from 2M on; classic above 0.5 at the end; unsure: judged lowest at 7/8 and below 0.3 | held (12 seeds): classic 0.656, 0.599, 0.573, 0.591, 0.652 and judged 0.635, 0.541, 0.469, 0.365, 0.264 for own shares 1/8, 1/4, 1/2, 3/4, 7/8 |

## What the main runs show
- Watching (blank start): the loss passes the predicted plateaus (1.707 against 1.696 with only level 1 written, 0.657
  against 0.625 with levels 1 and 2) and stops near the predicted fixed point (0.573 at 6.9M teacher strings, 0.601 at
  20.5M, against 0.512). With the token rows replaced by the world's the same writers are at 0.527 and 0.522.
- After Watching (10.24M teacher strings), 3.07M further samples: fresh teacher strings 0.588, Sleep only 0.581,
  `practice` 0.213 at its lowest (1.39M) and 0.232 at the end, `flywheel` 0.212 and 0.224, `readcredit` 0.207 and
  0.235, exact posterior on fresh teacher strings 0.011. Rules written by `practice` at the end: valid2 0.870, valid3
  0.852 (world 0.905), i.e. 94 % and 91 % of the world's strength, from 61 % and 24 %.
- Reading of teacher strings at level 3, before and after `flywheel` (after `practice` then Sleep alone in brackets):
  fidelity 0.259 to 0.379 (0.374), information on the true class 0.064 to 0.134 (0.131) nats, log score -0.96 to
  -1.09 (-1.05). Level 2: fidelity 0.624 to 0.650, information 0.362 to 0.394, log score -0.50 to -0.56. Fresh teacher
  strings and Sleep alone change none of these.
- Frontier (checkpoint after 2.56M teacher strings, level 3 unwritten, 6.14M further samples): `practice` 0.171 at its
  lowest (3.42M) and 0.222 at the end; `flywheel` 0.148 and 0.187, ahead of the frozen reader from 1M on (0.152
  against 0.261 at 2.55M); fresh teacher strings 0.579 (level 3 at 24 % strength); level-3 reading after `practice`
  and Sleep: fidelity 0.014 to 0.375, information 0.001 to 0.131, log score -1.24 to -1.02.

## Additions (not registered before the main runs; see the protocol)
- Stand-ins (weight r, credit where read): `own_iw` 0.660, `twin_iw` 0.652 from 0.581. They stay at the fixed point
  of classic wake-sleep, slightly worse.
- Surface (200,000 strings per set, S-late checkpoints): own against teacher over teacher against teacher, squared
  distance of frequencies: single tokens 1.79 [0.98, 2.65], token pairs 1.43 [1.04, 1.81], triples of classes read at
  level 1: 233 [171, 323], at level 2: 245 [149, 467].
- Where the loss left by Practice sits (`S_arms_r`, read-outs `fix1..3`): with the token rows replaced by the world's,
  `practice` is at 0.065 at its lowest and 0.062 at the end; the exact posterior narrows the spread of the token rows
  from 0.035 to 0.004, no other arm does. During Watching the variance of the row fidelity grows from 0.0003 (1M
  teacher strings) to 0.0017 (20.5M) (`Sr_watch`).
- Verdict credited to the whole subtree (`--down 1`, pilot, 8 seeds): no gain (0.29 against 0.23 at the end).
- Probes (registered before they ran; `S_arms_probe`, `S_arms_early_probe`):
  - P1 held: lowest median `teacher_probe` 0.222, `twin_probe` 0.242 (below 0.30); `rand_probe` 0.380 at 284,000
    probes and 1.18 at the end.
  - P2 held: at the frontier no probe arm opens level 3 (valid3 at the end: `teacher_probe` 0.339 [0.331, 0.385],
    `twin_probe` 0.348 [0.331, 0.494], `rand_probe` 0.342); 0/32 above 0.6 for each.
  - P3 held: per probe string no probe arm is below `readcredit` from 100,000 strings on.

## Control: a sharpened code (registered 05:32 UK, run afterwards; files `S_temper*`, `S_arms_sharp`, `S_arms_hard`, `H_watch`, `H_arms`)

| | prediction | outcome |
|---|---|---|
| H1 | S-late, `teacher`, logits x 2 above level 1: loss 0.35 to 0.45, strengths 0.70 and 0.48, read 0.652 and 0.384, `fix1` 0.32 to 0.38 | **failed**: loss 0.552 [0.511, 0.630] (lowest 0.503 after 58,000 strings), strengths 0.638 and 0.304, `fix1` 0.475; only the reading held (0.653, 0.381) |
| H2 | S-late, `teacher`, logits x 16 at every level: strengths 0.71 and 0.49, loss within 0.04 of H1's | **failed**: strengths 0.655 and 0.367; the loss rises to 0.787 [0.759, 0.859] (`rowsd1` 0.035 to 0.071) |
| H3 | S-late, `practice` and `flywheel`, logits x 2: lowest loss at or below 0.23 and 0.1 below H1's end; strengths above 0.85 | held: 0.209 and 0.213 (end 0.230, 0.227); strengths 0.94 and 0.91, 0.93 and 0.89 |
| H4 | S-late, `relapse`, logits x 2: back to H1's end value within 0.04 | held: 0.210 at the switch, 0.548 [0.519, 0.577] at the end |
| H5 | blank start, logits x 2: same plateaus, end within 0.06 of H1's end in 28 of 32 seeds | **failed, 0/32**: no seed forms level 2; 1.759 [1.706, 1.808] after 10.24M teacher strings (strength of level 2: 0.01) |

- Evaluation only (`temper`, 32 seeds per checkpoint, no training). S-late: the reader after Watching reads level 3
  with fidelity 0.260 and information 0.064 nats; with its logits x (1, 1.56, 2.43): 0.379 and 0.134 nats; with x 50
  (most probable state): 0.395 and 0.147 nats. After Practice and Sleep: 0.374 to 0.379 and 0.131 to 0.134 nats. Level
  2: 0.623, 0.652, 0.661; after Practice 0.647 to 0.650. The log score does not match (factor: -1.57; after Practice
  -1.05 to -1.09; predicted -1.07). S-early: level 3 is read at 0.017; with the factors 0.053, with x 50 0.080; after
  Practice and Sleep 0.375.
- Why H1, H2 and H5 failed (`judged_wake_sleep_rows.py`, 8 seeds, S-late checkpoints, 614,400 teacher strings with
  logits x 2 above level 1; file `S_rows`). The symmetric fixed point of `sharp_theory` is unstable. A triple of
  classes that breaks the rule has three candidate states. With the classic code how it is split among them is a
  neutral direction (the drift of the rows, here seen at every level: after classic Watching the mass a row puts on
  the class its state means is 0.874 at level 2 and 0.735 at level 3 on average, with a spread across rows of 0.040
  and 0.085). With a factor above one the split is unstable and each broken triple goes to one state. The mean mass
  rises as the symmetric theory says (0.890 and 0.814; theory 0.895 and 0.829), the spread grows to 0.117 and 0.184
  (level-3 rows between 0.48 and 1.00), and the share of valid triples a state writes hardly moves (0.686 to 0.696
  and 0.470 to 0.520; symmetric theory 0.731 and 0.607), because a table that is a product over children cannot
  write "the rule, or one particular error".
- From the state in which a blank start with the factor ends (level 1 only, 1.76), 3.07M further samples bring
  `teacher` to 1.763, `practice` to 1.667, `flywheel` to 1.670 and `exact` to 1.607: the arbitrary second-level code
  the factor has locked in is a hard start for every learner.

## One number per sample, and two checks on the reader (registered 05:57 and 06:16 UK, run afterwards; files `S_arms_scalar`, `S_arms_early_scalar`, `S_arms_argmax`, `S_arms_early_thin`)

32 seeds per arm; medians, ranges in brackets.

| | prediction | outcome |
|---|---|---|
| S1 | S-late, `scalar` (weight = product of the 13 group verdicts - 1, at every state that wrote): lowest loss below 0.35 and not below `practice` (0.213); expected 0.25 to 0.32 | held: 0.293 [0.259, 0.431] after 0.82M own samples; 0.371 after 3.07M. `scalar_fly`: 0.285 after 1.39M, 0.304 at the end |
| S2 | S-early, `scalar`: valid3 above 0.6 in at least half of the seeds, later than `practice` (2.55M) | held: 28 of 32 seeds after 3.42M, 31 of 32 after 6.14M; the median crosses 0.6 after 2.73M (`practice` 2.55M). `scalar_fly`: 32 of 32 after 3.42M, median crossing after 2.08M (`flywheel` 1.97M) |
| A1 | most probable state at every level: level-3 fidelity within 0.02 of 0.395 for the readers after Practice with Sleep, after Practice then Sleep, after more Watching and after Sleep only | held: 0.398 [0.378, 0.407], 0.398 [0.383, 0.411], 0.394 [0.332, 0.404], 0.394 [0.324, 0.407]. Drawn state: 0.375, 0.372, 0.262, 0.261 |
| T1 | S-early, `flywheel_thin` (stored strings re-read once per eight batches of own samples): median valid3 crosses 0.6 before 2.27M own samples; expected 2.0 to 2.1M | held: 2.03M own samples, i.e. 2.29M strings read, against 2.55M for `practice` with the reader frozen (`flywheel`: 1.97M own samples, 3.94M strings read). Lowest loss 0.161 (`flywheel` 0.148, `practice` 0.171) |

- One number per sample raises the deep rules as fast as one verdict per group (after 0.82M own samples: strengths 0.915
  and 0.737 against 0.920 and 0.746) and ends at the same strengths (0.943, 0.902). It costs noise: every table gets the
  verdicts of all 13 groups, and the token rows drift more (`rowsd1` 0.035 to 0.042; with group verdicts 0.037), so the
  loss is at its lowest earlier and higher (0.293 against 0.213) and rises faster afterwards. At the frontier with the
  reader frozen the loss ends at 0.536 while the deep rules are at 0.97 and 0.90 of the world's strength (`fix1` 0.110:
  the rest is the first level).
- The pair of frozen and following reader gives the same factor with one number per sample: 2.73M / 2.08M = 1.31
  (group verdicts: 2.55M / 1.97M = 1.30; lambda^6 law: 1.31).
- A1 settles what the reader's gain is where a level is read already: read with its most probable state, the reader after
  Practice is no better than the reader after Watching (0.398 against 0.394; information 0.149 against 0.147 nats).
  Practice changes how sharply the reader draws, not how it ranks the states.
- At the frontier the reader under Practice with Sleep is ahead of the reader that goes on Watching at equal counts:
  after 2.55M own samples fidelity 0.369, information 0.127 nats, log score -0.949; `teacher` after 2.85M samples
  (1.42M teacher strings, 1.42M own for Sleep) 0.141, 0.026 nats, -1.148. Later the log scores cross (after 6.1M:
  -1.110 against -0.958 after 6.8M), fidelity and information stay ahead (0.378 against 0.250; 0.133 against 0.059).
- `practice` does not add drift at the first level (`rowsd1` 0.035 at the start, 0.035 at the lowest loss, 0.037 at the
  end); the cost of the first level grows from 0.055 to 0.148 nats because the same rows cost more once the deep rules
  are sharp. An arm with the first level frozen during Practice was considered and not run for that reason.

## The cure from the literature: several weighted readings per teacher string (registered 07:00, 07:44, 08:00 and 08:07 UK, run afterwards; files `S_arms_rws`, `S_arms_early_rws`, `S_arms_rwsst`, `S_arms_rws4prac`, `S_arms_rws16prac`)

Reweighted wake-sleep (Bornschein and Bengio 2015) with the learner's own one-pass reader: P readings of every teacher string, each weighted
by p_W(x, z) / q_R(z | x), normalised per string. 32 seeds; medians [quartiles]. Strength = share of the world's rule strength the writer
writes at levels 2 and 3. "Readings" count every reading of a teacher string and every own sample once.

| arm (S-late, 3.07M teacher strings) | loss at the end | strength 2, 3 | loss with the token rows set right (`fix1`) | spread of the token rows |
|---|---|---|---|---|
| `teacher` (one reading) | 0.588 [0.584, 0.591] | 0.62, 0.23 | 0.524 | 0.038 |
| `practice` (1.39M / 3.07M own samples) | 0.213 / 0.232 [0.222, 0.242] | 0.94, 0.91 | 0.062 | 0.037 |
| `rws4` | 0.201 [0.199, 0.204] | 0.81, 0.61 | 0.188 | 0.011 |
| `rwsww4` (reader from the readings) | 0.189 [0.187, 0.191] | 0.82, 0.62 | 0.179 | 0.010 |
| `rws16` | 0.039 [0.038, 0.040] | 0.93, 0.88 | 0.036 | 0.005 |
| `rwsww16` | 0.039 [0.038, 0.040] | 0.94, 0.88 | 0.035 | 0.005 |
| `rws64` | 0.015 [0.014, 0.015] | 0.98, 0.97 | 0.012 | 0.004 |
| `rwsww64` | 0.015 [0.014, 0.016] | 0.98, 0.97 | 0.012 | 0.005 |
| `rwsst16` (stored strings, 1.54M read) | 0.049 [0.048, 0.051] | 0.93, 0.87 | 0.044 | 0.006 |
| `rwsstww16` (stored strings, no own sample) | 0.049 [0.047, 0.050] | 0.94, 0.87 | 0.042 | 0.006 |
| `exact` | 0.011 [0.010, 0.013] | 1.00, 1.00 | 0.009 | 0.004 |

| id | prediction | outcome |
|---|---|---|
| R1 | S-late, loss at the end ordered classic > P = 4 > P = 16 > P = 64 > exact; expected 0.30 to 0.45, 0.15 to 0.30, 0.05 to 0.15; `rwswwP` within 0.05 of `rwsP` | **order held, sizes failed**: the medians are ordered 0.588, 0.201, 0.039, 0.015, 0.011, and so are 28 of 32 seeds (in the other four `rws64` ends within 0.002 of `exact`); but 4, 16 and 64 readings end far below the expected ranges (31 of 32 seeds below each; the one inside is seed 18, see below). `rwswwP` minus `rwsP` per seed: -0.011 (-0.023 to -0.005), 0.000 (-0.005 to +0.005), 0.000 (-0.004 to +0.007) for 4, 16, 64 readings. The clause "if four readings end at or below 0.21 the note has to say so" applies: 31 of 32 seeds with either reader |
| R2 | S-early, `rws16`: level 3 opens no faster than under classic wake-sleep (valid3 crosses 0.4 after at least 0.7M teacher strings); ends above 0.47 | **failed** in its first part: valid3 crosses 0.4 after 0.21M teacher strings (`teacher`: 1.43M) and 0.6 after 0.39M, in 32 of 32 seeds; ends at 0.836 [0.833, 0.839] (second part held). Loss 0.039 [0.037, 0.040] |
| R3 | stored strings, 16 readings, with either reader: end below 0.07, within 0.02 of each other, no rise in the second half | **held**: 0.049 and 0.049; 31 of 32 seeds below 0.07 in both; end minus half time -0.001 and 0.000 |
| R4 | Practice after 1.54M strings of `rws4`: deep rules at or above 90 % and 85 %, loss between 0.07 and 0.15 | **held**: loss 0.219 at the switch, lowest 0.083 after 0.82M own samples, 0.090 [0.085, 0.094] at the end; rules from 0.80, 0.61 to 0.99, 0.91; 31 of 32 seeds in the range and with both rules above the marks (`rws4` that goes on: 0.207 at the same number of samples) |
| R5 | Practice after 1.02M strings of `rws16`: loss at the end within 0.015 of the loss at the switch (0.025 to 0.055) | **held**: 0.041 at the switch, lowest 0.030 after 0.22M own samples, 0.037 [0.033, 0.039] at the end; per seed the end is -0.005 from the switch (range -0.010 to +0.008), lower in 27 of 32 seeds, and lower at the lowest point in 32 of 32; rules from 0.93, 0.88 to 1.00, 0.94 |

What this shows.
- A standard method on teacher strings alone removes the stall that Practice removes. With 16 readings the deep rules end nearly where
  Practice puts them (0.93, 0.88 against 0.94, 0.91), and the loss far lower (0.039 against 0.21), because the weighted readings also set
  the token rows right (`rowsd1` 0.035 to 0.005), which no verdict sees: with the token rows set to the world's the two writers are at
  0.036 and 0.062. I had expected far less of the cure (R1), and nothing of it at a level that is not written (R2).
- No own sample is needed: the reader can learn from the same weighted readings (`rwsww`, the README's teacher-only reader of 15 Nov), with
  the same outcome. And no fresh string is needed either: the 131,072 stored strings read again do as well to within 0.01 nats (R3).
  So offline improvement past the stall does not need own samples in a learner that keeps its strings and may read each several times.
- Samples against readings. Level-3 rule at 0.8 of its strength, S-late: `practice` after 1.10M own samples (1.10M readings); `rws16` after
  0.22M teacher strings (0.44M samples with those for Sleep, 3.70M readings); `rwsww16` after 0.21M teacher strings (3.36M
  readings). Level 3 open (valid3 at 0.6), S-early: `practice` 2.55M own samples; `flywheel_thin` 2.02M (2.27M readings); `rws16` 0.39M
  teacher strings (0.78M samples, 6.60M readings). Practice needs about a third of the readings and 2.5 to 5 times the samples.
- Why R2 failed: the weight is silent about a rule that is not written, but it uses the rules below to clean the codes that reach the
  unwritten level. At the S-early checkpoint the class of a level-2 state is right with fidelity 0.622 in one reading and 0.681, 0.703,
  0.709 in 4, 16, 64 weighted readings (level 1: 0.850 and 0.879, 0.890, 0.892; 4 seeds, 20,000 strings each; effective readings 3.1,
  10.9, 41.3). At S-late (8 seeds): effective readings 3.1 of 4, 10.6 of 16, 40 of 64; level 2 0.626 to 0.697, 0.726, 0.733 and level 3
  0.261 to 0.342, 0.374, 0.378 for 4, 16, 64 readings.
- The two cures add up (R4, R5). Readings set right the rows and a part of the deep rules that grows with their number (level 3: 0.24,
  0.61, 0.88, 0.97 of the world's strength for 1, 4, 16, 64 readings); Practice sets right the rest of the deep rules whatever the reader
  (0.91, 0.91, 0.94 at level 3 and 0.94, 0.99, 1.00 at level 2 after Watching with 1, 4, 16 readings). Its gain in loss shrinks with the
  number of readings: 0.58 to 0.21, 0.22 to 0.083, 0.041 to 0.030.
- Long Practice creeps here as well (0.030 to 0.037 between 0.22M and 1.02M own samples after 16 readings), while `rowsd1` goes from 0.005
  to 0.007 and `fix1` from 0.026 to 0.030: the rows drift under the noise of Practice.
- Seed 18 is apart in every arm: its Watching ended at 0.663 instead of 0.58, with a level-2 code under which the world's table does not
  fit (`fix2` 0.82). 16 readings leave it at 0.18 (fresh or stored strings), Practice at 0.28 (0.24 with Sleep), 4 readings and then
  Practice at 0.23; the exact posterior repairs it (0.015).
- With 64 readings the cure is at the exact posterior for practical purposes (0.015 against 0.011; rules at 0.98 and 0.97).
- Loss below 0.22 (where Practice is at its lowest): `practice` after 0.89M own samples; `rws16` after 0.09M teacher strings (0.18M samples,
  1.56M readings); `rwsww16` after 0.09M teacher strings (1.38M readings); `rwsww4` after 0.76M teacher strings (3.03M readings); `rws4`
  after 1.45M teacher strings (2.91M samples, 7.26M readings).

## A larger tree: depth 4 (registered 08:24 UK, run afterwards; files `F4_watch`, `F4_arms`, `F4_arms_rws64`)

81 tokens, 40 groups, 13 of them above level 1 (depth 3: 4). Learners placed at the predicted fixed point of classic wake-sleep (rules at
100, 61, 24 and 1.7 % of their strength), then 2.05M teacher strings of Watching, then every arm for 2.05M own samples (`practice`,
`flywheel`, `sleep`) or 2.05M teacher strings (`exact`; `teacher` and `rwsP` with as many own samples for Sleep, 4.10M samples). 32 seeds.
Medians [quartiles]. `rws64` ran as a job of its own and took 80 to 90 minutes per seed (finished 10:30 UK).

During Watching the rules of levels 2 and 3 stay where the law puts them (0.614 and 0.235 of the world's strength; read 0.850, 0.621,
0.257). The fourth level does not hold: placed at 1.7 % (read 0.011), it is at 0.2 % [-0.5, 0.7] (read 0.0015) after 2.05M strings. The loss
rises from 1.855 to 1.924 and the spread of the token rows from 0.004 to 0.023 (drift of the rows).

| arm | loss at the end | strength 2, 3, 4 | read 2, 3, 4 | spread of the token rows |
|---|---|---|---|---|
| `teacher` | 1.953 [1.948, 1.960] | 0.62, 0.24, 0.00 | 0.621, 0.261, 0.00 | 0.028 |
| `sleep` | 1.924 [1.919, 1.927] | 0.62, 0.24, 0.00 | 0.620, 0.258, 0.00 | 0.023 |
| `practice` | 0.650 [0.632, 0.664]; lowest 0.633 after 1.25M | 0.98, 0.88, 0.00 | (frozen) | 0.024 |
| `flywheel` | 0.637 [0.625, 0.651]; lowest 0.617 after 1.25M | 0.98, 0.89, 0.00 | 0.648, 0.377, 0.002 | 0.024 |
| `rws4` | 1.174 [1.169, 1.178] | 0.75, 0.49, 0.01 | 0.637, 0.338, 0.012 | 0.016 |
| `rws16` | 0.536 [0.533, 0.539] | 0.85, 0.71, 0.39 | 0.644, 0.365, 0.103 | 0.006 |
| `rws64` | 0.215 [0.214, 0.217] | 0.91, 0.86, 0.67 | 0.647, 0.376, 0.122 | 0.005 |
| `exact` | 0.037 [0.034, 0.039] | 1.00, 1.00, 1.00 | (reader not trained) | 0.004 |

| id | prediction | outcome |
|---|---|---|
| R6a | `practice` restores levels 2 and 3 as at depth 3 (above 93 % and 80 %); level 4 stays below 10 % | **held**, 32 of 32: 98 % and 88 %; level 4 at 0.0 % (range -1.5 to 1.5) |
| R6b | `rws16` does less than at depth 3 and more than `rws4` did there: level 2 between 83 and 92 %, level 3 between 62 and 83 %, at least 8 points below `practice` at level 3 | **held**, 32 of 32: 85 % and 71 %; 17 points below `practice` at level 3 |
| R6c | `rws64` at depth 4 does about what `rws16` did at depth 3: level 2 at or above 90 %, level 3 at or above 84 % | **held**, 32 of 32: 91 % and 86 % (depth 3 with 16 readings: 93 and 88) |

- A fixed number of readings does less in the larger tree, the group verdicts do not: 16 readings restore levels 2 and 3 to 85 and 71 %
  (depth 3: 93 and 88), 4 readings to 75 and 49 % (81 and 61); `practice` to 98 and 88 % (S-late: 94 and 91; run F with the same start and
  budget: 100 and 89). Effective readings at the stall (8 seeds per depth, measured before the outcome; one learner before the
  registration): 2.3 of 4, 5.8 of 16, 16.9 of 64 at depth 4 against 3.1, 10.6, 39.7 at depth 3. Fidelity of the class in the weighted
  readings at depth 4: level 2 0.622 to 0.687, 0.721, 0.736; level 3 0.263 to 0.327, 0.361, 0.378; level 4 about 0.
- The clause "if `rws16` ends within 5 points of `practice` at level 3, the note must not say that group verdicts scale better" does not
  apply (17 points).
- At equal samples: for the level-2 rule `practice` is ahead of `rws16` from 0.2M samples on (0.88 against 0.81), for the level-3 rule
  from 0.7M on (0.72 against 0.68; before that `rws16` is ahead, 0.56 against 0.41 at 0.2M). In loss `practice` is below `rws16` between
  about 0.5M and 1.8M samples (0.633 against 0.689 at 1.2M) and above it before and after: at depth 3 it was above at every count.
  Level 3 at 0.8 of its strength: `practice` after 1.15M own samples, `flywheel` after 0.95M (1.90M readings); `rws16` never (0.71 after
  34.8M readings).
- The fourth level: neither Practice schedule starts it (0.0 % and 0.3 % after 2.05M own samples; no seed above 2.3 %), as the lambda^6 law
  says for a level read at 0.26 or 0.38 (190 or 25 times the samples of level 3). `rws16` starts it in all 32 seeds: 6.5 % after 1.5M
  samples, 25 % after 2.5M, 39 % [38, 40] after 4.1M (31 of 32 seeds above 20 %; read4 0.10), leveling off. `rws4` does not (1.4 %).
  `rws64` brings it to 67 % [66, 67] (range 55 to 68; 21 % after 1.2M samples, 63 % after 1.9M; read4 0.12). `exact` writes it at
  90 % after 0.59M teacher strings.
- `rws64` against `practice` at depth 4. Loss: `rws64` is below at every count (0.53 against 0.78 at 0.45M samples; 0.215 at the end).
  Level-2 rule: `practice` is ahead from 0.2M samples on and ends higher (0.98 against 0.91). Level-3 rule: `rws64` is ahead up to 1.6M
  samples, `practice` ends higher (0.88 against 0.86). Level 3 at 0.8 of its strength: `rws64` after 0.55M samples and 17.7M readings,
  `practice` after 1.15M samples and readings. In readings the cure has fallen further behind in the larger tree (depth 3: 3.4M to 3.7M
  against 1.1M).
- So the cure and Practice differ in what limits them. A fixed number of readings spreads over all groups and restores less of every rule
  as the tree grows, but reaches up; Practice restores a written rule fully whatever the size of the tree, but its pace at a level falls
  with the sixth power of how well the level below is read.

## Reading of the outcome
- Kill outcomes (a), (b), (c) of the protocol did not occur.
- L2 failed for a reason the theory had missed: a level-1 group fits its 54 row parameters to the 26 numbers of its
  own token triple, so the rows drift along 28 directions that no statistic of one group shows. Neither Watching nor
  Practice sees them; they cost 0.05 nats at the fixed point of classic wake-sleep and 0.15 once the deep rules are
  sharp.
- The first version of F4 failed for a reason found afterwards: a foreign string judged by its own shares gives a
  step that does not depend on the learner's writer (open loop).
- Long Practice creeps: after its lowest point the loss rises slowly in every Practice arm (0.213 to 0.232 between
  1.39M and 3.07M). Not explained beyond the drift above.
- The reader's gain where a level is already read is a sharpening: a factor on the logits of the Watching-only reader
  gives the same fidelity and information without any own sample. What a factor does not give: the reading of a
  level that is not written yet (S-early), and a learner that can watch with it (H1, H2, H5).
- After Practice the loss that is left splits by level as 0.148, 0.028 and 0.013 nats (`fix1`, `fix2`, `fix3` against
  0.213), that is 0.016, 0.009 and 0.013 nats per group: the drift of the rows is a property of every group, and the
  first level carries most of it because it has nine groups.
- The improving reader at the frontier: `flywheel` brings valid3 to 0.6 after 1.97M own samples, `practice` after
  2.55M, a factor 1.30; the lambda^6 law gives (0.651 / 0.622)^6 = 1.31 for the sharper level-2 code.
- Added after the runs on several readings (R1 to R6). The stall is not specific to teacher strings as such but to reading each of
  them once: the same one-pass reader used 16 times per string, with the readings weighted (reweighted wake-sleep), restores the deep
  rules about as far as Practice and the loss much further, with fewer samples, without own samples if the reader learns from the
  readings, and offline if the stored strings are read again. This is the README's stronger baseline (teacher-only reader; best
  generation given the student's recognition), which need not be beaten; I had underestimated it twice (R1 sizes, R2).
- What Practice keeps against that cure: about a third of the readings for the same deep rule at depth 3 and a fifteenth at depth 4;
  verdicts that stay local, so that it restores written rules equally well in the larger tree while a fixed number of readings
  restores less; and it adds to the cure (R4, R5). What it lacks: the token rows, and any reach beyond the level whose codes are
  read well (lambda^6 law: no fourth level within 2M own samples, where 16 and 64 readings bring it to 39 % and 67 %).
- Not run: a cure with one weight per subtree instead of one per reading (a particle filter on the tree), which should not lose
  effective readings as the tree grows; Watching with several readings from a blank start; Practice with no classic Sleep anywhere
  (reader from the weighted readings only).
