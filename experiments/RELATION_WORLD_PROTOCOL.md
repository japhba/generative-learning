# Relation world: protocol

Written 7 Dec 2026, 07:17 UK, before any run (the last section was added at 08:30, after the tuning and before the
counted runs). Script: `experiments/relation_world.py`.
Results: `/nfs/gatsbystor/jbauer/generative-learning/results/relation_world/`.

## Question
The DBM learner (`DBM_LEARNER_RESULTS.md`) passed its tests without a judgement: own strings helped because the reader
was biased. By the practice identity (`tex/practice_identity.tex`) a judgement can only matter where a teacher string
cannot be parsed into the writer's states while its validity can still be checked. In every world so far a reader
trained by Sleep closed that gap (grown verifier, 5 Dec). Is there a world where it cannot, for a reason that grows
with size, and does practice then work in a network?

## World
N hidden sites on a triangular lattice with periodic boundaries (L x L, six neighbors per site), u_a = +-1 uniform. One
token per lattice edge, x_ab = u_a u_b, so E = 3N tokens and 2^(N-1) valid strings of 2^E. A token states whether its two
sites agree. Tokens are unbiased and pairwise independent; the lowest structure is the product of the three tokens
around a triangle, which is +1.
- Checking is local: 2N triangle products.
- Writing is local given site units: every token is the product of two deep units.
- Parsing is not: a site is the product of the tokens along a path to a reference site.
In matrix form over GF(2): x = G u, H x = 0, with G (edge-site incidence) and H (triangles) sparse and every left
inverse of G dense.

`--hub` adds one site joined to all others (N more tokens): the same world with the deep code visible, since a site is
then one token away from the hub. Control: the gap should close.

## Why this world (claims to check, from first principles)
- U. A writer whose tokens are products of at most two deep units writes this world only as a site labelling (one unit
  per site, one site optionally pinned to a constant). Graphic matroids of 3-connected graphs have one graph (Whitney).
- R. A reader whose units are thresholds of sums of products of at most k tokens reads a site only within lattice
  distance k of the pinned site (a parity of d bits is no threshold of a polynomial of degree below d), and nothing
  without a pinned site (sites are odd under the global flip, tokens even).
- V. The verdict on a token, the product of the two other tokens of a triangle, is in the same class with k = 2.
So with units of order 2 on both sides the verdict covers every token, the parse covers a patch of radius 2: all
sites at L = 4, 19 of 25 at L = 5, 19 of 36 at L = 6, 19 of 64 at L = 8.

## Learner
- Writer: N_z = N deep units z = +-1 (uniform, private) and a constant unit; features phi = all products of two units;
  token e: P(x_e = +1 | z) = sigmoid(2 beta W_e . phi(z)), rows of W of unit norm (start: Gaussian rows, normalized).
- Verifier: third-order memory over all triples of tokens, stamped by stored teacher strings: a triple is a check if
  its product never changed. Its vote on token e of a string: mean over its checks of the product of the other two
  tokens, t_e in [-1, 1].
- Practice: draw z, write x, Delta W_e = lr t_e phi(z), normalize rows. Third factor = the vote; presynaptic state =
  the writing state. No teacher string after the stored ones.
- Fan-out cap: a deep unit whose summed squared weights exceed F is scaled down (F = 8; a site has 6 tokens).
- Parser (reader into the deep units): one layer over tokens and products of two tokens, trained by Sleep (delta rule
  on own samples with the writing state).

## Arms (same writer, same budget of strings)
- `practice`: 32 stored teacher strings for the verifier, then own samples only.
- `sleep`: classic wake-sleep without verdict. Sleep trains the parser, Wake: Delta W_e = lr x_e phi(z_hat) on fresh
  teacher strings parsed by it. Half of the strings own, half teacher.
- `ae`: reader and writer of the same two classes trained on fresh teacher strings by backprop (reconstruction,
  straight-through binary code, code moments pushed to those of uniform bits). Strongest teacher-only learner of
  matched depth.
- `exact`: Wake with the exact posterior over z (L <= 4 only): the ideal reader.
- `foreign`: practice rule on a twin's strings (the twin practices in parallel), parsed by the learner's own
  Sleep-trained parser; target = the verifier's vote on the twin's string.
- `drawn`: teacher strings credited to a freshly drawn z (content-free credit).
- `nocap`: practice without the fan-out cap.
- `frozen`: not run: the verifier does not change during practice in this world (see Limits).

## Measures
Check pass rate and share of valid strings among own samples, with the units' noise and without (x = sign); coverage =
dimension of (the code spanned by each token's strongest pair) intersected with the true code, over N - 1; RMS pair
correlation of own tokens against that of teacher strings (surface test); exact KL(p_star || p_W) at L <= 4;
for `ae` also the check pass rate of rewritten teacher strings.

## Predictions
- V1. From 32 stored teacher strings the verifier holds exactly the 2N triangles (3N more with the hub) and no false
  check, at every size, in at least 15 of 16 worlds.
- P1. `practice` from a blank start reaches a noise-free valid share above 0.95 with coverage 1 in at least 12 of 16
  seeds at L = 4, 5, 6 within 2^22 own samples.
- P2 (size). Own samples until the check pass rate exceeds 0.9 grow by less than a factor 4 from L = 4 to L = 6.
- W1 (stall). `sleep` ends with a noise-free valid share below 0.05 at L = 5 and 6 (no hub).
- A1. `ae` ends with a noise-free valid share of its own samples below 0.05 at L = 5 and 6; at L = 4 it can do better.
- H1 (control). With the hub, `sleep` or `ae` reaches a valid share above 0.5, and does so with fewer strings than
  `practice`.
- F1. `foreign` and `drawn` end with a valid share below 0.05 everywhere without the hub.
- C1. `nocap` reaches the same validity with coverage below 1 in at least half of the seeds.
- S1. At the end of `practice` the RMS pair correlation of own tokens is within a factor 1.5 of that of teacher strings.
- X1. `exact` binds at L = 4 and needs no more strings than `practice` to reach a check pass rate of 0.9.

## Kill criteria
- K1. `practice` reaches a valid share above 0.95 in fewer than 8 of 16 seeds at L = 5: the learner does not work.
- K2. `sleep` or `ae` reaches a valid share above 0.5 at L = 5 or 6 without the hub: claim R is wrong in practice.

## Limits known before running
- Own-specific through the writing state, as in every build since 23 Nov. What is new is only that no reader of
  matched depth can stand in for it, and that the gap is set by the lattice radius.
- An autoregressive writer needs no practice here (every token is free or the product of two earlier tokens), nor does
  a learner with iterative inference, nor a program that solves H x = 0.
- The verifier is finished after the stored strings. Practice improves the writer and, through Sleep, the parser of
  own strings; it does not make the verifier better, so "recognition and generation improve each other" is not tested.
- One level of deep units, uniform. Nothing above them to learn.

## Tuning allowed before the runs count
Learning rate, beta, F and batch size are set on `practice` at L = 4 with seeds 900 and above; all other arms then use
the same values. Seeds 0 to 15 are used for the counted runs only.

## Changes to the setup while running (7 Dec, 08:30 UK, after tuning on seeds 900 and above, before any counted run)
The tuning went well beyond the four numbers allowed above, because the practice rule as written did not bind. What
was changed, and what was only tried:
- **World: open boundaries instead of periodic ones.** On the torus two parities around the lattice are not products
  of triangles, so a writer could pass every check and write no valid string (seen in tuning). On the open patch the
  triangles span every check: E = 3L^2 - 4L + 1 tokens, 2(L-1)^2 triangles, radius L - 1. All predictions are read on
  this world. In V1 "2N triangles" becomes 2(L-1)^2.
- **`practice` is counted as written above** (unit-norm rows, mean vote, fan-out cap, lr 0.1, beta 4, F 8, batch 1024).
  P1, P2, C1, S1 and K1 are read on it.
- **Rules tried in tuning, all on the same writer** (none bound reliably; the last one is kept as the arm `trial`):
  two-sided equalization of fan-out; a soft start with capped row norm; the policy-gradient factor (1 - x_e m_e);
  2 to 8 times as many deep units; noise in proportion to the failing checks; rows on the L1 ball with one check per
  token and step and fan-out as a resource that potentiation needs (`trial`); the same with local fields, deep unit i
  reaching only tokens within distance rho of site i (`trial:1`, which gives away the layout).
- **Arms added** (not pre-registered, counted with the same seeds):
  - `grad`, `grad:10`: the writer as a plain network. Gradient ascent (Adam) on the expected number of passed checks
    with mean tokens m_e = tanh(W_e . phi(z)), from a small start; `grad:10` subtracts 10 times the squared token
    means and token-pair correlations (teacher strings have none). The network baseline of practice, as `ae` is that
    of Watching.
  - `cleanup`: the writer proposes a string, the token layer settles under the check memory (40 sweeps: a token flips
    if more of its checks fail than pass, a coin decides ties), and a plain Hebb rule ties the deep state to the
    settled tokens (no third factor).
  - `settle`: no writer and no deep units. A random string settles under the check memory. Tests the limit named
    above ("a learner with iterative inference needs no practice") on the judge itself.
- **Measures added:** `span` = GF(2) rank of the valid own strings over N - 1 (the strongest-pair coverage means
  nothing for dense rows); at L = 4 the share of the 2^15 valid strings reached over all 2^16 deep states and the
  bits by which their distribution falls short of uniform.
- `frozen` stays not run. `mix:<share>` exists in the script and is not run: with a verifier that is finished after 32
  strings there is no budget trade-off to map.
