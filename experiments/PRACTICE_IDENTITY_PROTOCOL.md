# Practice identity and the tied two-level network

28 November 2026. Not pre-registered: written after the runs, in the order the decisions were taken (UK times).

## Identity (14:30-14:55)
Derived first, then checked. For a teacher uniform on S, a verdict 1_S and own samples credited with their writing state, the expected
practice update is sum_{x in S} p(x) phibar(x); watching with the exact posterior gives |S|^-1 sum_S phibar(x). Equal up to p(S) when p is flat
on S. Checks: `practice_identity.py` (exact enumeration, writers flat on S by construction, and random writers), `practice_identity_sampled.py`
(order-m world, one group of q^(m-1) states, q/m in (2,3) (2,4) (2,5) (3,3), shared random start 0.01 / 0.3 / 1 / 4, half own samples,
8 seeds, time to KL < 0.1). Prediction written before the sampled run: no practice variant beats teacher strings alone per sample.

## Tied network (14:55-15:45)
`tied_binding.py`. Two checks of three Z_3 blocks, tied (classes equal, 27 strings) or free (81). Two level-1 groups of 9 states wired to all
blocks, one level-2 group of 3 states; separate reader and writer; rule P <- P + eps (e - P), eps 0.003, start tilt 0.1, batches of 64.
Sequence of runs and what each changed:
1. pilot, 8 seeds, 6e5 samples, no schedule: free world practice 5/8, tied world nothing works.
2. accepted own samples no longer move the level-2 writer (the verdict checks level 1 only), 2e6 samples: tied world still nothing.
3. level 2 frozen until 1e6 samples (`--stage 1e6`), 16 seeds: tied practice 12/16, all teacher-driven arms <= 2/16.
4. robustness of the schedule, 16 seeds: `--slow2 0.1` (practice 6/16), `--gate2 1` and `4` (0-3/16 everywhere), `--pass_on 0.9`
   (practice 6, wake-sleep 7). Inhibition rates c 3 / 30 / 300 tried in the free world; c 3 works there.
5. main run: `--stage 1e6 --seeds 32 --samples 2e6`, all arms incl. equal-validity foreign and offline practice; shares of own samples
   (`'arm @ share'`) 16 seeds.
6. trap test `tied_binding_trap.py`: 1e6 samples of exact-posterior watching (level 2 frozen), then 1e6 more of the same, of practice, of sleep
   only, of practice with the learner's reader, 16 seeds. The drive norms it prints use level-2 state 0 instead of the mixture over level-2
   states and are not used in the note.

Solved = KL(teacher || writer) < 0.1 at 2e6 samples. KL exact by enumeration over the 729 strings.

## Reproduction
```bash
export OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
python3 practice_identity.py --out /var/tmp/jbauer/practice_identity/exact.json
python3 practice_identity_sampled.py --out /var/tmp/jbauer/practice_identity/sampled.json
python3 practice_identity_plot.py --exact /var/tmp/jbauer/practice_identity/exact.json --sampled /var/tmp/jbauer/practice_identity/sampled.json --out ../tex/figures/practice_identity
python3 tied_binding.py --out /var/tmp/jbauer/tied_binding/main.json --samples 2e6 --stage 1e6 --seeds 32 --arms '<arms of the note, | separated>'
python3 tied_binding_trap.py --out /var/tmp/jbauer/tied_binding/trap.json
python3 tied_binding_plot.py --dir /var/tmp/jbauer/tied_binding --out ../tex/figures/tied_binding
```
All outputs: `/nfs/gatsbystor/jbauer/generative-learning/results/practice_identity/`.

## Later runs (15:45-16:20)
7. novelty-weighted verdict (`'offline practice, novelty-weighted verdict'`, `'practice, novelty-weighted verdict'`): each check unit keeps a
   running share of own triples (rate 0.02 per batch); an accepted own sample is kept with probability min(1, w / 9),
   w = prod_c teacher share(t_c) / own share(t_c). 16 seeds, stage 1e6. Motivated by the identity's on-policy term after plain offline practice
   narrowed in the main run.
8. `--explain` (level 2 learns only from strings the level-1 code rewrites exactly), no stage, 16 seeds: fails.
9. `--part G2` / `--part R2` with `--stage 1e6`: the stage freezes only the writer's or only the reader's level 2, 16 seeds, tied world.
10. `--nosleep2` (own samples do not move the reader's level 2), no stage, 16 seeds.
11. `--learned_wiring`: the verifier counts all 20 triples of blocks and treats a triple as a check once it has shown <= 9 patterns in >= 100
    teacher strings. 32 seeds, stage 1e6, verdict arms.
12. Twin fixed to practise on its own samples in parallel (before, it only watched); rerun 32 seeds (`twin_practising.json`); the figure uses
    `main_v2.json` = main.json with the twin arm replaced by this rerun.
13. Rate separation instead of a schedule (16:20-16:45): `--slow2 0.03` and `0.01`, no stage, 16 seeds, tied world; then the main configuration
    becomes `--slow2 0.01` (32 seeds, all arms, both worlds; shares 16 seeds): `slow_main.json`, `slow_shares.json`. The figure is drawn from
    these with `--main slow_main.json --shares slow_shares.json --stage 0 --probe 3.4e5`.
14. Four checks in two tied pairs: `--C 4 --samples 3e6 --slow2 0.01 --seeds 16` (`c4.json`), KL exact on the valid strings.

## Can the delay emerge? (user, 28 Nov ~18:00: "try making the deep-layer delay emerge instead of setting it; whether the RHM's 1/sqrt(m) delay could help")
15. Productions of the level above: `--m2` (second check's class = first's + shift uniform on {0..m2-1}); canonical correlation computed
    before the runs (q 5: 1, .81, .54, .25). Every level at one rate (`--slow2 1`, no stage). q 3 m2 2 (16 seeds, 2e6), q 5 m2 1-4 and free
    (12 seeds, 3e6): `rhm_q3m2.json`, `rhm_q5m*.json`, `rhm_q5free.json`.
16. Four checks with every level at one rate (`--C 4`, 12 seeds, 3e6): `c4_noslow.json`.
17. Local practice (own samples for level 1 start at level 1, states drawn uniformly, level 2 not used and not moved by own samples) and its
    controls (verdict only, strict credit, twin samples, equal-validity foreign, local wake-sleep), q 3 m2 1, every level at one rate, 32
    seeds: `local_main.json`; four checks, 12 seeds, 3e6: `local_c4.json`. Figure `tied_binding_emerge_plot.py`.

## Three levels (user, 28 Nov ~23:15: "could you explore the third level case, please?")
Code `tied_binding3.py` (depth general: C = 2^(L-1) checks, a binary tree of levels above them; same rules as `tied_binding.py`), summary
`tied_binding3_summary.py`. Outputs: `/nfs/gatsbystor/jbauer/generative-learning/results/practice_identity/three_levels/`. Runs on gpu_lowp CPU
nodes (64 processes per job).
18. Checks (23:25-23:45): L = 2 reproduces `tied_binding.py` in distribution (same initial weights per seed; q 3 m 1, level 2 at 0.01, 32 seeds:
    practice 24/32 vs 28/32, sleep only 19/32 vs 14/32, both within binomial noise; `/var/tmp/jbauer/tied_binding3/eq_*.json`); exact-posterior
    sampler checked against enumeration; teacher probabilities sum to 1, teacher class frequencies match.
19. q 4 calibration, two levels (12 seeds, 3e6, `calib_q4L2.json`): level 1 alone is unreliable at q 4 (free world: ideal reader 5/12, local
    practice 3/12, most runs stuck at binding 0.6-0.8), so three levels at q 4 (`pilot_q4L3.json`, 8 seeds, 2e6) fail for every arm. Main
    three-level runs therefore at q 3, where ties are either equal classes (one production, correlation 1; a third level is then not needed,
    the world collapses onto one deep variable) or two productions (correlation 0.5).
20. Main (23:35-23:50): L 3, q 3, copy tree, worlds m = (m2, m3) in {(1,1), (1,2), (2,1), (2,2), (1,3), (3,3)}, every level at one rate,
    16 seeds, 3e6, 14 arms (`q3L3_*.json`); reference with levels 2 and 3 at 0.01 (`q3L3_slow.json`).
21. Diagnosis of level 2 (23:50, 3 seeds per arm, in the scratchpad): under local practice both level-2 groups read the same pair (or one reads a
    pair and the other a mixture); level 1 bound. Motivates level-2 judges (one unit per pair of checks, wiring given, counting six-block
    patterns of teacher strings; the level-2 writer learns from own samples that pass both judges) and lateral inhibition between the two
    level-2 reader groups (as at level 1 before, c 30): `judges_*.json` (23:54-).
22. Judges and inhibition (23:54-00:15, `judges_*.json`): level-2 judges do not make the two level-2 groups take the two pairs (two independent
    tied pairs: 0-1 of 16); inhibition at level 2 neither.
23. Timing (00:15-00:30): levels 2 and 3 frozen until 1e6 (`--stage 1e6`, `stage_*.json`) and levels 2 and 3 at 0.1 (`slow01_local.json`).
    Freezing rescues full-stack practice in the free world (13/16) and level-1 binding with two tied pairs (15/16), but level 2 still does
    not separate the pairs (0/16 under local practice): not a matter of timing. Own share 3/4 and 7/8 for local practice (`share.json`):
    the all-equal world still traps level 1.
24. Level 2 alone, level 1 given (00:30-00:50, local, `level2_duplication.py`, 48 seeds, 4e5 / 8e5 samples): one tied pair (the other pair's
    triples drawn independently) is read perfectly by one group in 48/48; with two tied pairs the better group's reading has median 0.58 (mixed
    codes) at every init scale (a 0.1, 1, 3), with the two groups reading one stream or independent streams. Both pairs read by distinct
    groups: watching 0/48, sleep only 7, practice with pair judges 10, ideal reader (exact posterior of the two-group writer) 12.
25. Figure `tied_binding3_plot.py` -> `tex/figures/tied_binding_three_levels.png`; note section "Three levels" in `tex/practice_identity.tex`.
