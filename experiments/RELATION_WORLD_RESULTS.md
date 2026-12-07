# Relation world: results

Run 7 Dec 2026, stopped the same morning at the user's request once the outcome was clear (theory first, then
simulations). Protocol: `RELATION_WORLD_PROTOCOL.md`. Script: `relation_world.py`. The counted runs (seeds 0 to 15,
2^22 strings) were stopped before they wrote their files, so the numbers below are read from the run logs in
`/nfs/gatsbystor/jbauer/generative-learning/results/relation_world/logs_stopped/`; `L4exact.json` and `L8settle.json`
there are complete. No figure.

## Answer
The world has the asymmetry it was built for: the verifier is exact after 32 teacher strings, and no teacher-only
learner with a one-pass reader writes a valid string. It is still not a model for the Spec:
1. **The judge alone writes the world.** The check memory, run as an attractor from a random string with no writer and
   no deep units, settles to valid strings with the teacher's distribution. Where local checks define validity, the
   checks are an energy model and need no practice.
2. **Practice does not finish.** With the verdict as third factor the writer passes 0.93 of the checks at every size and
   writes a valid string rarely (0 of 16 seeds above 0.95 at any size). The writer has to find which deep unit stands
   for which site; a wrong choice shows only when a loop of triangles closes, and no local rule tried undoes it.
3. **It narrows.** In population loss practice is the worst arm (KL 41 nats at 16 sites, against 3 for the
   autoencoder), because a pass/fail verdict rewards validity and not coverage.
4. **With a parse, Watching wins outright.** With the hub (every site one token from a reference) the teacher-only
   learners write valid strings and practice stays where it was.

## Numbers (medians over 16 seeds, strings without unit noise)
| sites | arm | checks passed | valid strings | seeds above 0.95 valid | KL(p_star, p_W), nats |
|---|---|---|---|---|---|
| 16 | `practice` | 0.942 | 0.28 | 0 | 40.6 |
| 16 | `cleanup` (9 seeds) | 0.947 | 0.44 | 0 | 51.1 |
| 16 | `sleep` | 0.841 | 0.03 | 0 | 11.0 |
| 16 | `ae` | 0.887 | 0.12 | 0 | 3.0 |
| 16 | `exact` (6 seeds, 2^20 strings) | 0.930 | 0.23 | 0 | 2.4 |
| 25 | `practice` | 0.933 | 0.06 | 0 | |
| 25 | `cleanup` (11 seeds) | 0.969 | 0.35 | 1 | |
| 25 | `sleep` | 0.819 | 0.00 | 0 | |
| 25 | `ae` | 0.851 | 0.00 | 0 | |
| 36 | `practice` | 0.932 | 0.01 | 0 | |
| 36 | `cleanup` (7 seeds) | 0.971 | 0.24 | 0 | |
| 36 | `sleep` | 0.788 | 0.00 | 0 | |
| 36 | `ae` | 0.815 | 0.00 | 0 | |
| 25 + hub | `practice` | 0.887 | 0.02 | 0 | |
| 25 + hub | `sleep` | 0.988 | 0.75 | 7 | |
| 25 + hub | `ae` | 1.000 | 1.00 | 9 | |

`settle` (no writer; share of valid strings after 160 / 320 / 1280 sweeps from a random string): 1.000 / 1.000 at 16
sites, 0.991 / 1.000 at 25, 0.906 / 0.995 at 36, 0.447 / 0.79 / 0.999 at 64 (16 seeds). At 16 sites 2^20 settled
strings reach every one of the 2^15 valid strings and fall 0.0227 bits short of uniform, the same as 2^20 teacher
strings (tuning seed).

Exploratory, tuning seeds only (900 and above), not counted: `grad` 0.94 to 0.97 of checks with 1 to 4 % of the
valid strings reached; `grad:10` 0.93; the relaxed objective with graded tokens ends in spurious optima (all tokens
equal, or 0.74 of checks with decorrelated tokens); `trial:1` (layout given) solves 1 seed in 6 to 10; a proposal of a
practiced writer settles faster at first than a random string, and needs as many sweeps for the last failing checks.

## Predictions
| | prediction | outcome |
|---|---|---|
| V1 | verifier exact from 32 strings | held: every check and no false one in every run |
| P1 | practice above 0.95 valid with coverage 1 in 12 of 16 seeds | failed: 0 of 16 at every size |
| K1 | kill: fewer than 8 of 16 at 25 sites | triggered |
| W1 | `sleep` below 0.05 valid at 25 and 36 sites | held: 16 of 16 |
| A1 | `ae` below 0.05 valid at 25 and 36 sites | held: 16 of 16 |
| K2 | kill: a watcher above 0.5 valid without the hub | not triggered |
| H1 | with the hub a watcher above 0.5 valid | held: `ae` median 1.00, `sleep` 0.75; practice never |
| X1 | exact posterior binds at 16 sites | failed: 0.93 of checks, as practice |
| P2, S1 | size scaling, surface test | not read (runs stopped) |
| F1, C1 | `foreign`, `drawn`, `nocap` | not run (stopped) |

## What it means
- A parse hands the writer its labels (hub: each deep unit is tied to a token, first-order Hebb does the rest). A
  verdict, and equally the exact posterior, leaves the writer to find them. That search is what stops both at 0.93.
- One-pass watchers stop below that for a counting reason: with units of order two a code covers patches of radius
  two, and the tokens between patches cannot be written.
- The limit named before running ("a learner with iterative inference needs no practice") applies to the judge itself.
