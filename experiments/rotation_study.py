"""Exact evaluation and equal-budget comparisons for the four-view rotation model."""
import argparse
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

from rotation_practice import (ANGLE, BASE, COARSE, COARSE_ACTIVITY, GRID, NOISE, PERIOD, Q,
                              SHORT, SHORT_VISIBLE, STEP, UNIT, VISIBLE, Rule, decode, draw, kl, read,
                              setup, shifted, surface, translations, update, wrap)


MARKS = (0, 1, 4, 8, 16, 32, 64, 96, 128, 192, 256)
METRICS = ("kl", "root_kl", "accuracy", "tv", "bayes_kl", "bayes_root_kl", "teacher_activity",
           "own_activity", "low_error", "high_error", "reader_error")
ARMS = ("own", "teacher", "twin", "bounded", "frozen_reader", "frozen_writer", "classic",
        "classic_open", "teacher_refresh", "unjudged", "delayed", "open_own", "open_teacher",
        "moment_own", "moment_teacher", "upper_swap", "lower_swap")
PRIMARY_RULE = Rule(18., 1.2, "better", "association")


@lru_cache(maxsize=1)
def shifted_joints():
    low, high = np.meshgrid(ANGLE, ANGLE, indexing="ij")
    # Integer rolls avoid floating-point cell-boundary ambiguity.
    return np.stack([np.roll(BASE, (b, a), axis=(-2, -1))
                     for a, b in np.ndindex(low.shape)]).reshape(Q*Q, -1)


def bayes(words, family, extra=0, deep=None):
    """Exact positive quadrature within each phase cell, followed by mixing JOINT laws."""
    y, d, c = words
    n, watch = y.shape
    tied = family in ("repeated", "soft")
    order = (watch+2 if tied else (watch+3)//2) + extra
    nodes, weights = np.polynomial.legendre.leggauss(order)
    f, weights = (nodes+1)/2, weights/2
    if tied:
        f, g, quad = f, f, weights
    else:
        f, g = (p.ravel() for p in np.meshgrid(f, f, indexing="ij"))
        quad = np.outer(weights, weights).ravel()
    interp = np.array([(1-f)*(1-g), (1-f)*g, f*(1-g), f*g])
    offsets = ((0, 0), (0, 1), (1, 0), (1, 1))
    if tied:
        shifts = (-1, 0, 1) if family == "soft" else (0,)
        cells = [(i, (i+s) % Q) for i in GRID for s in shifts]
    else:
        cells = list(np.ndindex(Q, Q))
    logpost = np.empty((n, len(cells), len(quad)))
    for k, (a, b) in enumerate(cells):
        corners = np.stack([VISIBLE[c, (y-b-j) % Q, (d-a-i) % Q] for i, j in offsets], -1)
        if deep is not None:
            short = np.stack([SHORT_VISIBLE[c, y, (d-a-i) % Q] for i, j in offsets], -1)
            corners = np.where(deep[..., None], corners, short)
        logpost[:, k] = np.log(corners @ interp).sum(axis=1) + np.log(quad)
    logpost -= logpost.max(axis=(1, 2), keepdims=True)
    post = np.exp(logpost)
    post /= post.sum(axis=(1, 2), keepdims=True)
    corner_mass = post @ interp.T
    mass = np.zeros((n, Q, Q))
    for k, (a, b) in enumerate(cells):
        for t, (i, j) in enumerate(offsets):
            mass[:, (a+i) % Q, (b+j) % Q] += corner_mass[:, k, t]
    long_joint = (mass.reshape(n, -1) @ shifted_joints()).reshape((n,) + BASE.shape)
    if deep is None:
        return long_joint
    short_corners = np.stack([np.roll(SHORT, a, axis=-1).ravel() for a in GRID])
    return (mass.sum(axis=2) @ short_corners).reshape((n,) + SHORT.shape), long_joint


@dataclass
class Reference:
    joint: np.ndarray
    px: np.ndarray
    moment: np.ndarray
    constant: np.ndarray
    negative_entropy: np.ndarray

    @classmethod
    def build(cls, joint, kappa):
        px = joint.sum(axis=1)
        moment = (joint*UNIT[None, :, None, None, None]).sum(axis=1)
        base = (kappa*np.cos(ANGLE) + np.log(COARSE_ACTIVITY)).T
        negative_entropy = (joint*np.log(joint/px[:, None])).sum(axis=(1, 2, 3, 4))
        c = negative_entropy-(joint*base[None, :, :, None, None]).sum(axis=(1, 2, 3, 4))
        return cls(joint, px, moment, c, negative_entropy)


def read_table(net, kappa):
    """The midpoint of two grid positions takes only 2Q phases at fixed reader weights."""
    low = np.angle(net.lower_r)
    branch = np.arange(2*Q)*STEP/2 - low[:, None]/2
    phase = branch - net.upper_r[:, None]
    nom = (np.log(COARSE_ACTIVITY)[None, :, None] + kappa*np.cos(ANGLE) +
           kappa*np.cos(phase[:, None, :, None]-ANGLE))
    logz = np.logaddexp.reduce(nom, axis=-1)
    winner = nom.argmax(axis=-1)
    # Use the same wrapped midpoint (including at the branch cut) as the circuit.
    actual = ANGLE[None, :, None] + wrap(ANGLE-low[:, None])[:, None, :]/2
    slot = np.rint((actual+low[:, None, None]/2)/(STEP/2)).astype(int) % (2*Q)
    i = np.arange(len(low))[:, None, None, None]
    c = np.arange(PERIOD)[None, :, None, None]
    return (logz[i, c, slot[:, None]], winner[i, c, slot[:, None]],
            np.exp(-1j*(actual-net.upper_r[:, None, None])))


def metrics(net, target, truth, predictive, rule, visible=VISIBLE, gx=None):
    if gx is None:
        gx = translations(visible, *net.phases())
    logz, winner, relative = read_table(net, rule.concentration)
    copies = gx.shape[-1]//Q
    if copies > 1:
        logz, winner, relative = [np.tile(value, (1,)*(value.ndim-1)+(copies,)) for value in (logz, winner, relative)]
    activity = np.exp(logz-2*rule.concentration)/np.exp(2*rule.concentration*(np.cos(ANGLE)-1)).sum()
    def root_kl(ref):
        return ref.constant + (ref.px*logz - rule.concentration*(ref.moment*relative[:, None]).real).sum(axis=(1, 2, 3))
    correct = np.take_along_axis(truth.joint, winner[:, None], axis=1).sum(axis=(1, 2, 3, 4))
    low, high = target
    err = lambda x: np.abs(wrap(x))
    return np.stack((kl(truth.px, gx), root_kl(truth), correct, np.abs(truth.px-gx).sum(axis=(1, 2, 3))/2,
                     kl(predictive.px, gx), root_kl(predictive), (truth.px*activity).sum(axis=(1, 2, 3)),
                     (gx*activity).sum(axis=(1, 2, 3)), err(np.angle(net.lower_w)-low),
                     err(net.upper_w-high), err(net.upper_r-high)), -1)


def classic(net, word, rule, wake, normalized, deep=True):
    y, d, c, z, h = word
    r = net.upper_r
    posterior, pair, branch, activity = read(np.angle(net.lower_r), np.where(deep, r, 0.), y, d, c, rule.concentration)
    if wake:
        if normalized:
            pair /= activity
        net.upper_w = np.where(deep, wrap(net.upper_w + rule.rate*(pair*np.exp(-1j*net.upper_w)).imag), net.upper_w)
        net.lower_w += np.exp(1j*((y+d)*STEP-branch))
    else:
        # Local score of the normalized root population with a sampled teaching state.
        pred = (np.exp(1j*(branch-r))*(posterior @ UNIT.conj())).imag
        net.upper_r = np.where(deep, wrap(r+rule.rate*(np.sin(branch-r-z*STEP)-pred)), r)
        net.lower_r += UNIT[(y+d-h) % Q]


def moment_step(net, word, rule):
    y, d, *_ = word
    for name in ("upper_r", "upper_w"):
        angle = getattr(net, name)
        setattr(net, name, wrap(angle+rule.rate*np.sin(y*STEP-angle)))
    net.lower_w += UNIT[d]
    net.lower_r += UNIT[d]


def watch_networks(seed, n, watch, family, rule, independent_start):
    rng = np.random.default_rng([seed, 1])
    low = rng.uniform(-np.pi, np.pi, n)
    high = low.copy() if family == "repeated" else rng.uniform(-np.pi, np.pi, n)
    nets = [setup(np.random.default_rng([seed, 10+i]), n, rule, independent_start) for i in range(2)]
    truth = Reference.build(translations(BASE, low, high), rule.concentration)
    marks = np.array(sorted({0, watch, *(t for t in (1, 2, 4, 8, 16) if t <= watch)}))
    history, words = [], []
    for t in range(watch+1):
        if t in marks:
            history.append([metrics(net, (low, high), truth, truth, rule) for net in nets])
        if t < watch:
            word = draw(low, high, rng.random((7, n)))[:3]
            words.append(word)
            for net in nets:
                update(net, *word, rule, watch=True)
    return (low, high), nets, truth, np.array(words).transpose(1, 2, 0), marks, np.array(history)


def study(seed, n, watch, family, rule, names, marks, independent_start):
    target, fork, truth, words, watch_marks, watching = watch_networks(seed, n, watch, family, rule, independent_start)
    pred = Reference.build(bayes(words, family), rule.concentration)
    oracle = np.stack((kl(truth.px, pred.px), (truth.joint*np.log((truth.joint/truth.px[:, None]) /
                      (pred.joint/pred.px[:, None]))).sum(axis=(1, 2, 3, 4))), -1)
    fitter = fork[0].copy()
    fitter.lower_w = fitter.lower_r = UNIT[words[1]].sum(axis=1)
    fitter.upper_w = fitter.upper_r = np.angle(UNIT[words[0]].sum(axis=1))
    direct = metrics(fitter, target, truth, pred, rule)
    arms = {name: [net.copy() for net in fork] for name in names}
    curves = {name: [] for name in names}
    prev = [np.zeros(n), np.zeros(n)]
    source_quality = []
    streams = [np.random.default_rng([seed, 80+i]) for i in range(2)]
    mix_rng = np.random.default_rng([seed, 90])
    for t in range(max(marks)+1):
        if t in marks:
            for name, pair in arms.items():
                curves[name].append([metrics(net, target, truth, pred, rule) for net in pair])
        if t == max(marks):
            break
        noise = [r.random((7, n)) for r in streams]
        phases = [net.phases() for net in arms["own"]]
        own = [draw(*ph, u) for ph, u in zip(phases, noise)]
        teachers = [draw(*target, u) for u in noise]
        if "bounded" in arms:
            laws = [translations(VISIBLE, *p) for p in phases]
            quality = np.array([kl(truth.px, law) for law in laws])
            mix = np.minimum(1., quality/np.maximum(quality[::-1], np.finfo(float).tiny))
            foreign_kl = np.array([kl(truth.px, weight[:, None, None, None]*law +
                                      (1-weight[:, None, None, None])*truth.px)
                                   for weight, law in zip(mix, laws[::-1])])
            assert np.all(foreign_kl <= quality+1e-10)
            source_quality.append(np.stack((quality, foreign_kl, mix), -1))
        for name, pair in arms.items():
            for i, net in enumerate(pair):
                mode = "regular"
                if name == "own":
                    word = own[i]
                elif name in ("teacher", "teacher_refresh", "open_teacher", "moment_teacher"):
                    word = teachers[i]
                elif name == "twin":
                    word = own[1-i]
                elif name == "bounded":
                    take = mix_rng.random(n) < mix[i]
                    word = tuple(np.where(take, a, b) for a, b in zip(own[1-i], teachers[i]))
                elif name in ("upper_swap", "lower_swap"):
                    left, right = (i, 1-i) if name == "upper_swap" else (1-i, i)
                    word = draw(phases[left][0], phases[right][1], noise[i])
                elif name.startswith("classic"):
                    wake = t % 2 == 0
                    word = teachers[i] if wake else draw(*net.phases(), noise[i])
                    classic(net, word, rule, wake, name == "classic_open")
                    continue
                else:
                    word = draw(*net.phases(), noise[i])
                if name.startswith("moment"):
                    moment_step(net, word, rule)
                    continue
                if name in ("delayed", "unjudged", "teacher_refresh"):
                    mode = name
                if name.startswith("open_"):
                    mode = "open"
                verdict = update(net, *word[:3], rule, mode=mode, previous=prev[i])
                if name == "delayed":
                    prev[i] = verdict
                if name == "frozen_reader":
                    net.lower_r, net.upper_r = fork[i].lower_r.copy(), fork[i].upper_r.copy()
                if name == "frozen_writer":
                    net.lower_w, net.upper_w = fork[i].lower_w.copy(), fork[i].upper_w.copy()
    return {**{key: np.array(val) for key, val in curves.items()}, "watching": watching,
            "watch_marks": watch_marks, "marks": marks, "metrics": METRICS, "target": np.stack(target),
            "oracle": oracle, "direct": direct, "words": words, "source": np.array(source_quality)}


def budgets(seed, n, family, rule):
    totals = np.array([8, 16, 32, 64, 100, 128, 192, 256])
    fractions = np.array([0., .125, .25, .5, .75, .875, 1.])
    rng = np.random.default_rng([seed, 1])
    low = rng.uniform(-np.pi, np.pi, n)
    high = low.copy() if family == "repeated" else rng.uniform(-np.pi, np.pi, n)
    truth = translations(VISIBLE, low, high)
    init = setup(np.random.default_rng([seed, 2]), n, rule)
    noise = rng.random((totals.max(), 7, n))
    curves = np.empty((len(totals), len(fractions), n))
    for i, total in enumerate(totals):
        for j, frac in enumerate(fractions):
            net = init.copy()
            watch = total-round(total*frac)
            for t in range(total):
                src = (low, high) if t < watch else net.phases()
                y, d, c, _, _ = draw(*src, noise[t])
                update(net, y, d, c, rule, watch=t<watch)
            curves[i, j] = kl(truth, translations(VISIBLE, *net.phases()))
    return dict(totals=totals, fractions=fractions, grid=curves)


def audit():
    rng = np.random.default_rng(941700)
    low, high = rng.uniform(-np.pi, np.pi, (2, 5))
    truth = translations(BASE, low, high)
    np.testing.assert_allclose(truth.sum(axis=(1, 2, 3, 4)), 1., atol=1e-13)
    # Independent sum over actual free (z,h) paths, including the coarse cue.
    for i, (a, b) in enumerate(zip(low, high)):
        for _ in range(10):
            z, y, d = rng.integers(Q, size=3)
            c = rng.integers(PERIOD)
            by_path = (NOISE[0, -z % Q]*COARSE[(c-z) % PERIOD]*shifted(NOISE[1], b, GRID-z)*
                       NOISE[2, (y-GRID) % Q]*shifted(NOISE[3], a, y+d-GRID)).sum()
            np.testing.assert_allclose(by_path, truth[i, z, c, y, d], rtol=1e-12)
    net = setup(rng, 5, PRIMARY_RULE)
    ref = Reference.build(truth, PRIMARY_RULE.concentration)
    out = metrics(net, (low, high), ref, ref, PRIMARY_RULE)
    c, y, d = np.indices(VISIBLE.shape)
    for i in range(5):
        q, _, _, activity = read(np.angle(net.lower_r[i]), net.upper_r[i], y, d, c, PRIMARY_RULE.concentration)
        direct = (truth[i]*np.log((truth[i]/ref.px[i])/q.transpose(3, 0, 1, 2))).sum()
        np.testing.assert_allclose([out[i, 1], out[i, 6]], [direct, (activity*ref.px[i]).sum()], atol=1e-12)
    words = np.stack([draw(low, high, rng.random((7, 5)))[:3] for _ in range(4)]).transpose(1, 2, 0)
    for mask_deep in (True, False):
        word = draw(low, high, rng.random((7, 5)), mask_deep)
        masks = np.stack([rng.integers(k, size=5) for k in (Q, PERIOD, Q, Q)])
        raw = surface(word, rng.integers(Q, size=5), masks)
        np.testing.assert_array_equal(decode(raw), word[:3])
    for family in ("independent", "repeated"):
        b = bayes(words, family)
        np.testing.assert_allclose(b.sum(axis=(1, 2, 3, 4)), 1., atol=1e-13)
        np.testing.assert_allclose(b, bayes(words, family, extra=3), atol=2e-14)
    used = rng.random(words.shape[1:]) < .25
    for actual, refined in zip(bayes(words, "soft", deep=used), bayes(words, "soft", deep=used, extra=3)):
        np.testing.assert_allclose(actual.sum(axis=(1, 2, 3, 4)), 1., atol=1e-13)
        np.testing.assert_allclose(actual, refined, atol=2e-14)
    # The two output views on each side are independent given z,h.
    eye = NOISE[0, (GRID[:, None]-GRID) % Q]
    other = NOISE[2, (GRID[:, None]-GRID) % Q]
    coarse = COARSE[(np.arange(PERIOD)[:, None]-GRID) % PERIOD]
    shifted_fine = shifted(NOISE[3], low[0], GRID[:, None]-GRID)
    joint_zh = shifted(NOISE[1], high[0], GRID[None, :]-GRID[:, None])/Q
    cross = (np.kron(eye, other)*joint_zh.ravel()) @ np.kron(coarse, shifted_fine).T
    assert np.linalg.matrix_rank(cross) == Q*PERIOD
    print("Joint, conditional loss, smooth activity, two posterior quadratures, and view rank passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("study", "budget", "audit"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int, default=291904)
    parser.add_argument("--worlds", type=int, default=480)
    parser.add_argument("--chunk", type=int, default=32)
    parser.add_argument("--watch", type=int, default=24)
    parser.add_argument("--family", choices=("independent", "repeated"), default="independent")
    parser.add_argument("--witness", choices=("association", "shallow"), default="association")
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    parser.add_argument("--marks", type=int, nargs="+", default=MARKS)
    parser.add_argument("--independent-start", action="store_true")
    args = parser.parse_args()
    if args.suite == "audit":
        audit()
        return
    if args.out is None:
        parser.error("supply --out for study results")
    rule = Rule(18., 1.2, "better", args.witness)
    if args.suite == "budget":
        result = budgets(args.seed, args.worlds, args.family, rule)
    else:
        chunks = []
        for off in tqdm(range(0, args.worlds, args.chunk), desc=args.family+" / "+args.witness):
            chunks.append(study(np.random.SeedSequence([args.seed, off]).generate_state(1)[0],
                                min(args.chunk, args.worlds-off), args.watch, args.family, rule, args.arms,
                                np.array(args.marks), args.independent_start))
        result = {}
        for key in chunks[0]:
            values = [part[key] for part in chunks]
            if key in ("metrics", "marks", "watch_marks") or (key == "source" and not values[0].size):
                result[key] = values[0]
            else:
                axis = 0 if key in ("oracle", "direct") else 1 if key in ("target", "words") else 2
                result[key] = np.concatenate(values, axis=axis)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **result)


if __name__ == "__main__":
    main()
