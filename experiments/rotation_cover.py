"""A shared hidden orientation keeps the shallow verifier identifiable on own trials."""
import argparse
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

from rotation_depth import PROB, RULE, combined, flat_joint, protect, short_net, visible_laws
from rotation_practice import BASE, SHORT, COARSE, GRID, NOISE, PERIOD, Q, STEP, UNIT, Network, kl, read, setup, translations, update, wrap
from rotation_study import METRICS, Reference, metrics


FINE = 2*Q
POS = np.arange(FINE)
LIFT = (1+.96*np.cos(POS*STEP/2))/2
KA, KB = [NOISE[i, POS % Q]*LIFT for i in (2, 3)]
MARKS = (0, 4, 16, 32, 64, 128, 256, 384, 512, 768)
CLASSIC_MARKS = (0, 128, 512, 768, 1024)
ARMS = ("own", "teacher", "twin", "bounded", "frozen_reader", "frozen_writer", "classic", "classic_open",
        "protected_own", "protected_teacher", "protected_twin", "flat_own", "flat_teacher", "delayed", "unjudged")


def base(skip):
    z, y, d, h = np.ix_(GRID, GRID, POS, GRID)
    local = sum(KA[(y+t-h) % FINE]*KB[(y+t+d-h) % FINE] for t in (0, Q))
    upper = (h == z) if skip else NOISE[1, (h-z) % Q]
    site = (NOISE[0, -z % Q]*upper*local).sum(axis=-1)
    cue = COARSE[(np.arange(PERIOD)[None, :]-GRID[:, None]) % PERIOD]
    return site[:, None]*cue[:, :, None, None]


BASES = base(True), base(False)
VISIBLE = tuple(v.sum(axis=0) for v in BASES)


def blend(base, low, high):
    x, y = (low/(STEP/2)) % FINE, (high/STEP) % Q
    a, b = np.floor(x).astype(int), np.floor(y).astype(int)
    f, g = (x-a)[:, None, None], (y-b)[:, None, None]
    ang = GRID[None, :, None]-b[:, None, None]
    diff = POS[None, None, :]-a[:, None, None]
    q = ((1-g)*((1-f)*base[..., ang % Q, diff % FINE]+f*base[..., ang % Q, (diff-1) % FINE])+
         g*((1-f)*base[..., (ang-1) % Q, diff % FINE]+f*base[..., (ang-1) % Q, (diff-1) % FINE]))
    return np.moveaxis(q, -3, 0)


def laws(tables, low, high):
    return blend(tables[0], low, np.zeros_like(high)), blend(tables[1], low, high)


def project_law(p):
    return p[..., :Q]+p[..., Q:]


def project_net(net):
    return Network(np.exp(2j*np.angle(net.lower_r)), np.exp(2j*np.angle(net.lower_w)),
                   net.upper_r, net.upper_w, net.association)


def draw(low, high, u, deep, flat=False):
    z = -np.searchsorted(NOISE[0].cumsum(), u[0]) % Q
    x, y = low/(STEP/2), high/STEP
    a, b = np.floor(x).astype(int), np.floor(y).astype(int)
    h = np.where(deep, z+b+(u[1]<y-b)+np.searchsorted(NOISE[1].cumsum(), u[2]), z)
    h_b = h
    if flat:
        h_b = np.where(deep, z+b+(u[7]<y-b)+np.searchsorted(NOISE[1].cumsum(), u[8]), z)
        h_b = h_b + Q*(u[9]<.5)
    # The fair common lift and absolute reference can be integrated out for these inputs.
    anchor = h+np.searchsorted(KA.cumsum(), u[3])
    second = h_b+a+(u[4]<x-a)+np.searchsorted(KB.cumsum(), u[5])
    coarse = (z+np.searchsorted(COARSE.cumsum(), u[6])) % PERIOD
    return anchor % Q, (second-anchor) % FINE, coarse, z, h % Q, (second-h_b) % FINE


def render(word, left, lift, masks):
    y, d, c = word[:3]
    sizes = np.array((Q, PERIOD, FINE, FINE))[:, None]
    a = (left+y) % Q + Q*lift
    values = np.stack((left, left+c, a, a+d)) % sizes
    return np.stack((masks, (masks+values) % sizes))


def decode(raw):
    left, cue, anchor, second = (raw[1]-raw[0]) % np.array((Q, PERIOD, FINE, FINE))[:, None]
    return (anchor-left) % Q, (second-anchor) % FINE, (cue-left) % PERIOD


@lru_cache(maxsize=1)
def corners():
    keys = sorted({((a+i) % FINE, (a+s+j) % Q) for a in POS for s in (-1, 0, 1)
                   for i in (0, 1) for j in (0, 1)})
    matrices = [np.stack([np.roll(B, (b if deep else 0, a), axis=(-2, -1)).ravel() for a, b in keys])
                for deep, B in enumerate(BASES)]
    return {key: i for i, key in enumerate(keys)}, matrices


def bayes(words, used, extra=0):
    y, d, c = words
    n, watched = y.shape
    nodes, weights = np.polynomial.legendre.leggauss(watched+2+extra)
    f = (1+nodes)/2
    interp = np.stack(((1-f)**2, f*(1-f), f*(1-f), f**2))
    cells = [(a, (a+s) % Q) for a in POS for s in (-1, 0, 1)]
    offsets = ((0, 0), (0, 1), (1, 0), (1, 1))
    lp = np.empty((n, len(cells), len(f)))
    for k, (a, b) in enumerate(cells):
        obs = np.stack([np.where(used, VISIBLE[1][c, (y-b-j) % Q, (d-a-i) % FINE],
                                 VISIBLE[0][c, y, (d-a-i) % FINE]) for i, j in offsets], -1)
        lp[:, k] = np.log(obs @ interp).sum(axis=1)+np.log(weights)
    p = np.exp(lp-lp.max(axis=(1, 2), keepdims=True))
    p /= p.sum(axis=(1, 2), keepdims=True)
    contributions = p @ interp.T
    lookup, joint_tables = corners()
    mass = np.zeros((n, len(lookup)))
    for k, (a, b) in enumerate(cells):
        for t, (i, j) in enumerate(offsets):
            mass[:, lookup[(a+i) % FINE, (b+j) % Q]] += contributions[:, k, t]
    return [(mass @ table).reshape((n,)+BASES[0].shape) for table in joint_tables]


def law_of(net, flat=False):
    low, high = net.phases()
    if not flat:
        return laws(VISIBLE, low, high)
    short = visible_laws((2*low, high))[0]
    long = flat_joint(2*low, high).sum(axis=1)
    return tuple(np.tile(p, (1, 1, 1, 2))/2 for p in (short, long))


def assess(net, target, truth, pred, flat=False):
    gx = law_of(net, flat)
    pn = project_net(net)
    branches = []
    for i, (t, ref, law) in enumerate(zip(truth, pred, gx)):
        circ = metrics(pn if i else short_net(pn), (2*target[0], target[1] if i else np.zeros_like(target[1])),
                      t, ref, RULE, gx=law)
        circ[:, 8] = np.abs(wrap(np.angle(net.lower_w)-target[0]))
        projected = kl(project_law(t.px), project_law(law))
        branches.append(np.column_stack((circ, projected)))
    return np.stack(branches, axis=-2)


def classic(net, word, deep, wake, normalized):
    y, d, c, z, _, handed = word
    r = net.upper_r
    # Root credit uses the ordinary readout on projected positions.
    posterior, pair, branch, activity = read(2*np.angle(net.lower_r), np.where(deep, r, 0.), y, d%Q, c, RULE.concentration)
    if wake:
        corr = pair/activity if normalized else pair
        net.upper_w = np.where(deep, wrap(net.upper_w+RULE.rate*(corr*np.exp(-1j*net.upper_w)).imag), net.upper_w)
        # The observable fine difference also supplies the writer with a local, unbiased orientation cue.
        net.lower_w += np.exp(1j*d*STEP/2)
    else:
        expected = (np.exp(1j*(branch-r))*(posterior @ UNIT.conj())).imag
        net.upper_r = np.where(deep, wrap(r+RULE.rate*(np.sin(branch-r-z*STEP)-expected)), r)
        net.lower_r += np.exp(1j*handed*STEP/2)


def targets(rng, n):
    low = rng.uniform(-np.pi, np.pi, n)
    return low, wrap(2*low+STEP*rng.integers(-1, 2, n))


def study(seed, n, names, marks, watch=6, verdict=RULE.verdict):
    rng = np.random.default_rng(seed)
    rule = replace(RULE, verdict=verdict)
    target = targets(rng, n)
    truth = [Reference.build(p, RULE.concentration) for p in laws(BASES, *target)]
    fork = [setup(rng, n, rule) for _ in range(2)]
    hist, flags, observed = [], [], []
    watch_marks = np.arange(watch+1) if watch <= 32 else np.unique([0, watch, *(2**k for k in range(watch.bit_length()) if 2**k <= watch)])
    for t in range(watch+1):
        if t in watch_marks:
            hist.append([assess(net, target, truth, truth) for net in fork])
        if t < watch:
            deep = rng.random(n) < PROB
            w = draw(*target, rng.random((10, n)), deep)
            flags.append(deep)
            observed.append(w[:3])
            for net in fork:
                update(net, *w[:3], rule, deep=deep, cover=2)
    words = np.array(observed).transpose(1, 2, 0)
    flags = np.array(flags).T
    seen = flags.any(axis=1)
    pred = [Reference.build(p, RULE.concentration) for p in bayes(words, flags)]
    oracle = np.stack([np.stack((kl(t.px, b.px), (t.joint*np.log((t.joint/t.px[:, None]) /
                       (b.joint/b.px[:, None]))).sum(axis=(1, 2, 3, 4))), -1) for t, b in zip(truth, pred)], axis=1)
    direct = fork[0].copy()
    direct.lower_w = direct.lower_r = np.exp(1j*words[1]*STEP/2).sum(axis=1)
    direct.upper_w = direct.upper_r = wrap(2*np.angle(direct.lower_w))
    readout = assess(direct, target, truth, pred)
    arms = {k: [net.copy() for net in fork] for k in names}
    curves = {k: [] for k in names}
    source = []
    prev = [np.zeros(n), np.zeros(n)]
    mix_rng = np.random.default_rng([seed, 98])
    for t in range(max(marks)+1):
        if t in marks:
            for k, nets in arms.items():
                curves[k].append([assess(net, target, truth, pred, k.startswith("flat_")) for net in nets])
        if t == max(marks):
            break
        deep = rng.random(n) < PROB
        noises = rng.random((2, 10, n))
        teacher = [draw(*target, u, deep) for u in noises]
        own = [draw(*v.phases(), u, deep) for v, u in zip(arms["own"], noises)]
        if "protected_own" in arms:
            protected = [draw(*v.phases(), u, deep) for v, u in zip(arms["protected_own"], noises)]
        if "bounded" in arms:
            donors = [law_of(v) for v in arms["own"]]
            q = np.stack([combined([kl(s.px, law) for s, law in zip(truth, donor)], PROB) for donor in donors])
            lam = np.minimum(1., q/np.maximum(q[::-1], np.finfo(float).tiny))
            foreign = []
            for w, donor in zip(lam, donors[::-1]):
                v = w[:, None, None, None]
                foreign.append(combined([kl(s.px, v*law+(1-v)*s.px) for s, law in zip(truth, donor)], PROB))
            assert np.all(np.stack(foreign) <= q+1e-10)
            source.append(np.stack((q, foreign, lam), -1))
        for k, nets in arms.items():
            for i, net in enumerate(nets):
                if k.endswith("teacher"):
                    word = teacher[i]
                elif k == "own":
                    word = own[i]
                elif k == "twin":
                    word = own[1-i]
                elif k == "bounded":
                    use = mix_rng.random(n) < lam[i]
                    word = tuple(np.where(use, a, b) for a, b in zip(own[1-i], teacher[i]))
                elif k in ("protected_own", "protected_twin"):
                    word = protected[i if k == "protected_own" else 1-i]
                elif k.startswith("classic"):
                    wake = t % 2 == 0
                    word = teacher[i] if wake else draw(*net.phases(), noises[i], deep)
                    classic(net, word, deep, wake, k == "classic_open")
                    continue
                else:
                    word = draw(*net.phases(), noises[i], deep, flat=k == "flat_own")
                mode = k if k in ("delayed", "unjudged") else "regular"
                score = update(net, *word[:3], rule, deep=deep, cover=2, mode=mode, previous=prev[i])
                if k == "delayed":
                    prev[i] = score
                if k == "frozen_reader":
                    net.lower_r, net.upper_r = fork[i].lower_r.copy(), fork[i].upper_r.copy()
                if k == "frozen_writer":
                    net.lower_w, net.upper_w = fork[i].lower_w.copy(), fork[i].upper_w.copy()
                if k.startswith("protected_"):
                    protect(net, fork[i], seen)
                    for a in ("lower_r", "lower_w"):
                        np.testing.assert_array_equal(getattr(net, a), getattr(fork[i], a))
                    for a in ("upper_r", "upper_w"):
                        np.testing.assert_array_equal(getattr(net, a)[seen], getattr(fork[i], a)[seen])
    return {**{k: np.array(v) for k, v in curves.items()}, "source": np.array(source), "words": words,
            "flags": flags, "target": np.array(target), "oracle": oracle, "direct": readout,
            "watching": np.array(hist), "watch_marks": watch_marks, "marks": marks, "metrics": (*METRICS, "projected_kl")}


def budget(seed, n):
    totals = np.array([8, 16, 32, 64, 100, 128, 256, 512, 768])
    fractions = np.array([0., .125, .25, .5, .75, .875, 1.])
    rng = np.random.default_rng(seed)
    target = targets(rng, n)
    truth = laws(VISIBLE, *target)
    init = setup(rng, n, RULE)
    noise = rng.random((max(totals), 10, n))
    flags = rng.random((max(totals), n)) < PROB
    values = np.empty((len(totals), len(fractions), n))
    for i, total in enumerate(totals):
        for j, f in enumerate(fractions):
            net = init.copy()
            watch = total-round(total*f)
            for t in range(total):
                params = target if t < watch else net.phases()
                word = draw(*params, noise[t], flags[t])
                update(net, *word[:3], RULE, deep=flags[t], cover=2)
            values[i, j] = combined([kl(a, b) for a, b in zip(truth, law_of(net))], PROB)
    return dict(totals=totals, fractions=fractions, grid=values)


def compare_classic(seed, n, verdict=RULE.verdict, marks=CLASSIC_MARKS):
    """Powered population-only replication at the already tested long Watching fork."""
    rng = np.random.default_rng(seed)
    rule = replace(RULE, verdict=verdict)
    target = targets(rng, n)
    truth = laws(VISIBLE, *target)
    fork = [setup(rng, n, rule) for _ in range(2)]
    for _ in range(256):
        deep = rng.random(n) < PROB
        word = draw(*target, rng.random((10, n)), deep)
        for net in fork:
            update(net, *word[:3], rule, deep=deep, cover=2)
    nets = {k: [net.copy() for net in fork] for k in ("own", "teacher", "classic_open")}
    curves = {k: [] for k in nets}
    for t in range(max(marks)+1):
        if t in marks:
            for k, pair in nets.items():
                curves[k].append([combined([kl(a,b) for a,b in zip(truth, law_of(net))], PROB) for net in pair])
        if t < max(marks):
            deep = rng.random(n) < PROB
            noise = rng.random((2, 10, n))
            for i, eps in enumerate(noise):
                teacher = draw(*target, eps, deep)
                net = nets["own"][i]
                update(net, *draw(*net.phases(), eps, deep)[:3], rule, deep=deep, cover=2)
                update(nets["teacher"][i], *teacher[:3], rule, deep=deep, cover=2)
                net = nets["classic_open"][i]
                wake = t % 2 == 0
                classic(net, teacher if wake else draw(*net.phases(), eps, deep), deep, wake, True)
    return {**{k: np.array(v) for k, v in curves.items()}, "marks": marks}


def audit():
    rng = np.random.default_rng(291801)
    low, high = targets(rng, 3)
    projected = (translations(SHORT, 2*low, high*0), translations(BASE, 2*low, high))
    for lifted, ordinary in zip(laws(BASES, low, high), projected):
        np.testing.assert_allclose(lifted.sum(axis=(1, 2, 3, 4)), 1., atol=1e-13)
        np.testing.assert_allclose(project_law(lifted), ordinary, atol=1e-13)
    r = np.repeat(low[:1], 150000)
    h = np.repeat(high[:1], len(r))
    for deep in (False, True):
        word = draw(low, high, rng.random((10, 3)), deep)
        masks = np.stack([rng.integers(q, size=3) for q in (Q, PERIOD, FINE, FINE)])
        raw = render(word, rng.integers(Q, size=3), rng.integers(2, size=3), masks)
        np.testing.assert_array_equal(decode(raw), word[:3])
        for flat in (False, True):
            word = draw(r, h, rng.random((10, len(r))), deep, flat)
            test = setup(rng, 1, RULE)
            test.lower_w = np.exp(1j*low[:1])
            test.upper_w = high[:1]
            p = law_of(test, flat)[int(deep)][0]
            if flat:
                np.testing.assert_allclose((p*np.exp(1j*POS*STEP/2)).sum(), 0., atol=1e-13)
            for feature in (np.exp(1j*POS*STEP/2)[None, None, :], UNIT[None, :, None],
                            np.exp(1j*(GRID[:, None]*STEP+POS*STEP/2))[None]):
                f = np.broadcast_to(feature, p.shape)
                np.testing.assert_allclose(f[word[2], word[0], word[1]].mean(), (p*f).sum(), atol=.014)
    used = rng.random((3, 5)) < PROB
    w = np.array([draw(low, high, rng.random((10, 3)), m)[:3] for m in used.T]).transpose(1, 2, 0)
    for b1, b2 in zip(bayes(w, used), bayes(w, used, extra=4)):
        np.testing.assert_allclose(b1, b2, atol=1e-13)
        np.testing.assert_allclose(b1.sum(axis=(1, 2, 3, 4)), 1., atol=1e-13)
    print("Lifted law, exact projection, shared and flat samplers, and posterior quadrature passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("audit", "budget", "study", "classic"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int, default=291941)
    parser.add_argument("--worlds", type=int, default=384)
    parser.add_argument("--watch", type=int, default=6)
    parser.add_argument("--marks", nargs="+", type=int)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--verdict", choices=("better", "tuning", "previous_word"), default=RULE.verdict,
                        help="shallow response for the study and classic suites")
    args = parser.parse_args()
    if args.marks is None:
        args.marks = CLASSIC_MARKS if args.suite == "classic" else MARKS
    if args.suite not in ("study", "classic") and args.verdict != RULE.verdict:
        parser.error("alternative verdicts apply to the study and classic suites")
    if args.suite == "audit":
        audit()
    else:
        if args.out is None:
            parser.error("supply --out for study results")
        if args.suite == "classic":
            parts = [compare_classic(np.random.SeedSequence([args.seed, off]).generate_state(1)[0],
                                     min(64, args.worlds-off), args.verdict, args.marks)
                     for off in tqdm(range(0, args.worlds, 64), desc="normalized wake")]
            result = {k: (parts[0][k] if k=="marks" else np.concatenate([p[k] for p in parts], axis=2))
                      for k in parts[0]}
        elif args.suite == "budget":
            result = budget(args.seed, args.worlds)
        else:
            parts = [study(np.random.SeedSequence([args.seed, off]).generate_state(1)[0],
                           min(32, args.worlds-off), args.arms, args.marks, args.watch, args.verdict)
                     for off in tqdm(range(0, args.worlds, 32), desc="shared orientation")]
            result = {}
            for k in parts[0]:
                vals = [p[k] for p in parts]
                if k in ("marks", "watch_marks", "metrics") or (k == "source" and not vals[0].size):
                    result[k] = vals[0]
                else:
                    axis = 0 if k in ("oracle", "direct", "flags") else 1 if k in ("words", "target") else 2
                    result[k] = np.concatenate(vals, axis=axis)
        if args.suite in ("study", "classic"):
            result["verdict"] = args.verdict
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out, deep_probability=PROB, **result)
