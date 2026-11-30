# Ratio verdict: a reader ahead passes its lead to a separate writer

29 November 2026, 23:39 GMT. Theory and pilot plan, before sampling.

Tests the route the README now names under "The learner's prior" (bullets added 29 Nov): the recognizer amortizes the
learner's own Bayesian recognition, can only be ahead computationally, needs a route from teacher strings that does not
pass through the stuck generator, and passes its lead on with a scalar verdict weighted as reader over writer
probability, because the reader's deep units need not be the writer's.

## World
One deep level. Root `z` uniform on `K` values; `s` child slots; slot `j` carries a symbol `h_j` in `v = K m` values,
`p_star(h_j | z) = (1 - eps)/m` on the `m` synonyms of `z` in that slot's random code, `eps / v` on every symbol. Reading is
a vote over `s` slots; writing must make all `s` slots agree and spread mass over the synonyms. All `v^s` strings are
enumerated, so every KL is exact.

## Learner
- Writer `p_W(h | z) = prod_j softmax(W_j[z])`, `p_W(z)` uniform on `K` units, small random start.
- Reader A (the route): prototypes `P_A[u, j, h]` on `K_r` units, sampled winner-take-all on teacher strings, instar
  update. It never sees the writer. Its implied density is `r_A(h) = sum_u pi_u prod_j P_A[u, j, h_j]`, the same family as
  the writer, so its stable fixed points are the writer's modes.
- Reader B (the writer's own credit): `q_B(z | h) = softmax(sum_j B_j[h_j] + b)`, trained by sleep on own samples
  `(z~, h~)`. Wake on a teacher string: draw `z^ ~ q_B(. | h)` and move `W[z^]` toward the string (classic wake-sleep).

## Practice (own samples)
Draw `z~` uniform, `h~ ~ p_W(. | z~)`. Verdict `R = log r_A(h~) - log p_W(h~) - baseline`; update
`W_j[z~] += eta R (e_{h~_j} - p_W(. | z~, j))`. This is the REINFORCE gradient of `-KL(p_W || r_A)`: its expected update
vanishes exactly at `p_W = r_A` (fixed point at the reader's law). Accept/reject control: `R = 1[log r_A(h~) >= tau]`,
`tau` the 10th percentile of `log r_A` over recent teacher strings; its expected update is the gradient of
`p_W(accepted)` and has no force toward coverage.

## Linearized expectation at the symmetric deep point (derived before running)
Write `p_W(h | z) = 1/v + delta_j(z, h)`. Exact-posterior wake: `d delta_j(z) / dt = (v / K) sum_{k != j} C_jk delta_k(z)`,
with `C_jk` the teacher cross-covariance of slots `j, k`. Practice with a label-free verdict:
`d delta_j(z) / dt = (1 / (K v)) sum_{k != j} B_jk delta_k(z)`, with `B_jk` the pairwise interaction of `log r_A` under
uniform slots, `B ~ Delta v C`, `Delta = log((1 - eps) v / (eps m))`. Both are first order in the writer's own deep
structure: no verdict that cannot name the writer's units breaks the symmetry at lower order (cf. practice identity, 28
Nov). So own samples can lead only through (i) the writer's credit on teacher strings being worse than its exact posterior
(classic wake-sleep: `q_B` lags the writer), or (ii) the writer sitting in a trap that teacher strings keep and the
reader's verdict does not (on-policy).

## Arms after Watching (`P1` teacher strings; reader A and the wake-sleep writer learn from the same strings)
own (ratio verdict), own accept/reject, teacher (same learner: A + wake-sleep), twin (an independently started twin
practising in parallel; its strings processed like teacher strings), exact (writer credited by its exact posterior, a
stronger learner), wired (writer credited by reader A's units, the README's teacher-only-reader baseline, need not be
beaten). Interleaved mixing fractions at fixed totals for the heatmap.

## Measures
Forward `KL(p_star || p_W)` (population loss, coverage), reverse `KL(p_W || p_star)` (validity), `KL(p_star || r_A)`,
reading of A and B (mutual information of the argmax unit with `z`, normalized by `H(z)`), learning curves for all.
Pilot seed 1 for design choices; confirmation seeds fixed in an amendment before running.

## 29 November 2026, 23:46 GMT. Pilot results (seed 1, 8 worlds) and the locked one-level panel
- Reader A gets ahead as intended: after 1,024 teacher strings it reads the root at 0.96 (normalized mutual information)
  and `KL(p_star || r_A) = 0.69` nats while the writer is still flat (forward KL 4.25 of 4.38 at the start).
- Own samples alone lose to teacher strings in the same learner at every Watching length tried (512, 1,024, 2,048) and
  every practice rate tried (reverse form 0.003-0.03, importance form 0.01-0.3). Teacher continuation (wake-sleep with
  sleep rate 0.1) reaches forward KL 0.12 by 8,192 strings; the best own run is 2.5 at 16,384. Both verdict forms raise
  validity (reverse KL) faster than coverage and drop modes: own strings never visit a root value no writer unit writes,
  so the finite-sample estimate of either ratio has no gradient toward it, although the expected update's fixed point is
  `p_W = r_A`.
- With a slow sleep reader (rate 0.01) teacher continuation stalls (4.09 at 8,192) and an interleaved half-own schedule
  (importance verdict) beats all-teacher (3.85 vs 4.09 at 8,192, 1.29 vs 2.28 at 16,384); with rate 0.03 it does not.
  This is the credit route of the protocol's linearization: own strings are credited by the writing state, teacher
  strings through the lagging sleep reader.
- Locked panel: seeds 101-104 (8 worlds each), Watching 1,024, continuation 16,384, practice rates 0.03 (reverse) and
  0.1 (importance, equal to the wake rate), sleep rates 0.1 and 0.01. Arms: own, own_fwd, accept, teacher, twin (twin
  practises with the importance rule), exact, wired, mixes at own fractions 1/8, 1/4, 1/2, 3/4 (importance verdict), and
  at 1/2 the no-verdict control (own_plain) and twin strings.

## 29 November 2026, 23:54 GMT. Locked panel 1 result, the narrowing fix, depth, and the final panels
- Panel 1 (seeds 101-104, 32 worlds, self-normalized weights): with sleep rate 0.1 no own arm beats all-teacher at any
  budget (mixes at 1/8 and 1/4 tie); with sleep rate 0.01 the half-own mix beats all-teacher (median forward KL 2.31 vs
  3.97 at 8,192, 0.28 vs 1.80 at 16,384), the no-verdict control (4.05, 2.25) and half-twin strings (4.44, 3.03). Own
  alone narrows in both.
- Narrowing comes from normalizing the weights within a batch of 8 (the update follows the best string of each batch).
  Since `E_{p_W}[r_A / p_W] = 1`, the unnormalized weight is unbiased; clipped at 10 it lets own strings alone lower the
  forward KL (4.2 -> 2.1, then a plateau from root values no unit writes). Clip 100 and no clip narrow again. Temperatures
  1.5-3 for the proposal do not help.
- Expected update of the importance verdict: `sum_h r_A(h) sum_z p_W(z | h) grad log p_W(z, h)`, i.e. exact-posterior
  wake on the reader's law. So own practice equals the `exact_rA` diagnostic (strings drawn from `r_A`, writer credited by
  its exact posterior) at the cost of the weights' variance; it can beat teacher strings only by the amortization gap of
  the sleep reader, never a learner credited by its exact posterior, and it has the same deep saddle (label-free).
- Two levels (`ratio_verdict_deep.py`, K 8, s2 4, s1 3, synonyms 2 and 2, 16 worlds): the sleep reader does not lag
  structurally; with sleep 0.1 all-teacher reaches 2.27 at 8,192 vs 2.24 for a quarter-own mix (tie), with sleep 0.01
  the half-own mix beats all-teacher (9.4 vs 14.8 at 16,384), no verdict (14.7) and twin (20.4).
- Final panels, clip 10 fixed: one level, seeds 301-304 (32 worlds), sleep 0.1, 0.03, 0.01, arms teacher, own_fwd, own,
  mixes 1/8-3/4, no-verdict and twin mixes at 1/2, twin, exact, wired, exact_rA. Two levels, seeds 401-402 (16 worlds),
  sleep 0.1 and 0.01, arms teacher, own_fwd, mixes 1/4 and 1/2, no-verdict and twin mixes at 1/2, exact, wired.

## 30 November 2026, 00:20 GMT. Results of the final panels; one exploratory run added after them
- Write-up: `tex/ratio_verdict.tex`, figure `tex/figures/ratio_verdict.png` (`experiments/ratio_verdict_plot.py`).
- One level (32 worlds, clip 10): fast sleep (0.1): all-teacher 0.60 / 0.11 nats at 4,096 / 8,192 further strings, mixes
  1/8 and 1/4 tie, own alone 3.00 / 2.63. Slow sleep (0.01): own alone 3.01 / 2.16 against all-teacher 4.25 / 4.00, loses
  at 16,384 (2.10 against 1.83); 3/4 mix 1.64 / 0.29 at 8,192 / 16,384 against 4.00 / 1.83, no verdict 4.04 / 2.13, half
  twin 4.34 / 3.15. Diagnostic `exact_rA` stops at 0.50 (reader's own error 0.69).
- Two levels (16 worlds, clip 10): with clipped weights the verdict is inert at depth; fast sleep: all-teacher 1.69 at
  8,192 against 2.51 for the quarter mix; slow sleep with 1,024 watched strings: nothing moves much by 16,384.
- Exploratory, added after the locked panels and not pre-registered (seed 401, 8 worlds, self-normalized weights, sleep
  0.01, 4,096 and 8,192 watched strings, new single-block KL diagnostic): the half mix leads all-teacher at 8,192 further
  strings (14.2 against 16.5 after 8,192 watched), no verdict 17.9, twin 21.9; tie at 16,384. Watching had not taught the
  writer the shallow level (block KL 4.46 of 4.61), so the lead is again where credit lags.

## Reproduction
~~~bash
py=$VENV_LOCAL/generative-learning/bin/python; out=$FAST_CACHE_DIR/ratio_verdict; export OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
A1="teacher own_fwd own mix:own_fwd:0.125 mix:own_fwd:0.25 mix:own_fwd:0.5 mix:own_fwd:0.75 mix:own_plain:0.5 mix:twin:0.5 twin exact wired exact_rA"
for b in 0.1 0.03 0.01; do for sd in 301 302 303 304; do $py experiments/ratio_verdict.py --seed $sd --worlds 8 --watch 1024 --cont 16384 --eta_p 0.03 --eta_f 0.1 --clip 10 --eta_b $b --arms $A1 --out $out/final1_b${b}_s$sd.npz; done; done
for b in 0.1 0.01; do for sd in 401 402; do $py experiments/ratio_verdict_deep.py --seed $sd --worlds 8 --K 8 --watch 1024 --cont 16384 --clip 10 --eta_b $b --arms teacher own_fwd mix:own_fwd:0.25 mix:own_fwd:0.5 mix:own_plain:0.5 mix:twin:0.5 exact wired --out $out/final2_b${b}_s$sd.npz; done; done
for b in 0.1 0.01; do for sd in 101 102 103 104; do $py experiments/ratio_verdict.py --seed $sd --worlds 8 --watch 1024 --cont 16384 --eta_p 0.03 --eta_f 0.1 --eta_b $b --arms own_fwd --out $out/panel1_b${b}_s$sd.npz; done; done  # panel (f): per-batch normalization
$py experiments/ratio_verdict_deep.py --seed 401 --worlds 8 --K 8 --watch 8192 --cont 16384 --eta_b 0.01 --checks 0 512 1024 2048 4096 8192 16384 --arms teacher own_fwd mix:own_fwd:0.5 mix:own_plain:0.5 mix:twin:0.5 --out $out/deepwatch_W8192_sn.npz
$py experiments/ratio_verdict_plot.py --source $out --figure tex/figures/ratio_verdict
~~~
Archived arrays (all panels and pilots): `/nfs/gatsbystor/jbauer/generative-learning/results/ratio_verdict/`.
