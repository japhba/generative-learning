"""Depth-dependent transfer, including a fork with every watched route held fixed."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

from rotation_practice import (ANGLE, BASE, COARSE, COARSE_ACTIVITY, GRID, NOISE, PERIOD, Q, SHORT,
                              SHORT_VISIBLE, STEP, UNIT, VISIBLE, Network, draw, kl, read, setup,
                              shifted, translations, update, wrap)
from rotation_study import METRICS, PRIMARY_RULE, Reference, bayes, classic, metrics


RULE = replace(PRIMARY_RULE, witness="shallow")
PROB = .25
MARKS = (0, 4, 16, 32, 64, 128, 256, 384, 512, 768)
ARMS = ("own", "teacher", "twin", "bounded", "frozen_reader", "frozen_writer", "classic", "classic_open",
        "protected_own", "protected_teacher", "protected_twin", "delayed", "unjudged", "open_own", "open_teacher")


def short_net(net):
    zero = np.zeros(len(net.upper_w))
    return Network(net.lower_r, net.lower_w, zero, zero, net.association)


def references(laws):
    return [Reference.build(j, RULE.concentration) for j in laws]


DIFFUSE_VISIBLE = np.broadcast_to(VISIBLE.mean(axis=-2, keepdims=True), VISIBLE.shape)
EQUAL_TUNING = (RULE.concentration, RULE.concentration)
PRIOR_TUNING = (16., 1/(1/20 + 1/36 + 2*STEP**2/3))


def gain_word(net, noise, deep):
    y, d, c, z, h = draw(np.angle(net.lower_w), np.angle(net.upper_w), noise, deep)
    shift = np.where(deep & (noise[7] >= np.abs(net.upper_w)), (Q*noise[8]).astype(int)-h, 0)
    return (y+shift) % Q, d, c, z, (h+shift) % Q


def gain_update(net, word, deep, mode, previous, tuning):
    y, d, coarse = word[:3]
    low, r = np.angle(net.lower_r), np.angle(net.upper_r)
    _, pair, branch, activity = read(low, r, y, d, coarse, *tuning)
    verdict = (np.cos(branch-low) > np.cos(r-low)).astype(float)
    applied = verdict
    if mode == "unjudged":
        applied = np.ones_like(verdict)
    elif mode == "delayed":
        applied = previous
    elif mode == "open":
        pair, activity = pair/activity, np.ones_like(activity)
    strength = .8*deep*applied
    net.upper_r += strength*(pair-activity*net.upper_r)
    net.upper_w += strength*(pair-activity*net.upper_w)
    net.lower_r += UNIT[d]
    net.lower_w += UNIT[d]
    return verdict


def gain_classic(net, word, deep, wake, normalized, tuning):
    y, d, c, z, h = word
    _, pair, branch, activity = read(np.angle(net.lower_r), np.angle(net.upper_r), y, d, c, *tuning)
    if wake:
        if normalized:
            pair, activity = pair/activity, np.ones_like(activity)
        net.upper_w += .8*deep*(pair-activity*net.upper_w)
        net.lower_w += np.exp(1j*((y+d)*STEP-branch))
    else:
        net.upper_r += .8*deep*(np.exp(1j*(branch-z*STEP))-net.upper_r)
        net.lower_r += UNIT[(y+d-h) % Q]


def gain_laws(net):
    low = np.angle(net.lower_w)
    short, tuned = visible_laws((low, np.angle(net.upper_w)))
    g = np.abs(net.upper_w)[:, None, None, None]
    flat = translations(DIFFUSE_VISIBLE, low, np.zeros(len(low)))
    return short, g*tuned+(1-g)*flat


def gain_metrics(net, target, truth, ref, tuning=EQUAL_TUNING):
    low, r = np.angle(net.lower_r), np.angle(net.upper_r)
    left_k, k = tuning
    g = np.abs(net.upper_r)[:, None, None, None]
    grid = np.arange(2*Q)*STEP/2-low[:, None]/2-r[:, None]
    right = np.exp(k*(np.cos(grid[:, :, None]-ANGLE)-1))
    left = COARSE_ACTIVITY*np.exp(left_k*(np.cos(ANGLE)-1))
    flat = np.exp(k*(np.cos(ANGLE)-1)).mean()
    raw = left[None, :, None]*((1-g)*flat+g*right[:, None])
    q = raw/raw.sum(axis=-1, keepdims=True)
    branch = ANGLE[None, :, None]+wrap(ANGLE-low[:, None])[:, None, :]/2
    slot = np.rint((branch+low[:, None, None]/2)/(STEP/2)).astype(int) % (2*Q)
    idx = np.arange(len(low))[:, None, None, None], np.arange(PERIOD)[None, :, None, None], slot[:, None]
    logq = np.moveaxis(np.log(q)[idx], -1, 1)
    accuracy = np.take_along_axis(truth.joint, q.argmax(axis=-1)[idx][:, None], axis=1).sum(axis=(1, 2, 3, 4))
    activity = ((left[None, :, None]*right[:, None]).sum(axis=-1)/
                np.exp((left_k+k)*(np.cos(ANGLE)-1)).sum())[idx]
    gx = gain_laws(net)[1]
    loss = lambda t: t.negative_entropy - (t.joint*logq).sum(axis=(1, 2, 3, 4))
    return np.stack((kl(truth.px, gx), loss(truth), accuracy, np.abs(truth.px-gx).sum(axis=(1, 2, 3))/2,
                     kl(ref.px, gx), loss(ref), (truth.px*activity).sum(axis=(1, 2, 3)),
                     (gx*activity).sum(axis=(1, 2, 3)), np.abs(wrap(np.angle(net.lower_w)-target[0])),
                     np.abs(wrap(np.angle(net.upper_w)-target[1])), np.abs(wrap(r-target[1]))), -1)


def both_metrics(net, target, truth, reference, diffuse=False, tuning=EQUAL_TUNING):
    short = metrics(short_net(net), (target[0], np.zeros_like(target[1])), truth[0], reference[0], RULE, SHORT_VISIBLE)
    if diffuse:
        long = gain_metrics(net, target, truth[1], reference[1], tuning)
        gains = np.stack((np.abs(net.upper_w), np.abs(net.upper_r)), -1)
        return np.stack((np.column_stack((short, gains)), np.column_stack((long, gains))), axis=-2)
    long = metrics(net, target, truth[1], reference[1], RULE)
    # Short and long task losses remain separately available in the file.
    return np.stack((short, long), axis=-2)


def visible_laws(phases):
    low, high = phases
    return translations(SHORT_VISIBLE, low, np.zeros_like(high)), translations(VISIBLE, low, high)


def combined(values, probability):
    return (1-probability)*values[0] + probability*values[1]


def directions(rng, n, family):
    low = rng.uniform(-np.pi, np.pi, n)
    high = (wrap(low+STEP*rng.integers(-1, 2, n)) if family == "soft"
            else rng.uniform(-np.pi, np.pi, n))
    return low, high


def protect(net, fork, seen):
    net.lower_r[:] = fork.lower_r
    net.lower_w[:] = fork.lower_w
    net.upper_r[seen] = fork.upper_r[seen]
    net.upper_w[seen] = fork.upper_w[seen]


def study(seed, n, watch, family, prob, arms, marks, diffuse=False, tuning=EQUAL_TUNING):
    rng = np.random.default_rng([seed, 5])
    target = directions(rng, n, family)
    zero = np.zeros(n)
    true_joints = translations(SHORT, target[0], zero), translations(BASE, *target)
    truth = references(true_joints)
    fork = [setup(np.random.default_rng([seed, 10+i]), n, RULE) for i in range(2)]
    if diffuse:
        for net in fork:
            net.upper_r = .15*np.exp(1j*net.upper_r)
            net.upper_w = .15*np.exp(1j*net.upper_w)
    def propose(net, noise, depth):
        return gain_word(net, noise, depth) if diffuse else draw(*net.phases(), noise, depth)
    watching, words, selectors = [], [], []
    for t in range(watch+1):
        watching.append([both_metrics(net, target, truth, truth, diffuse, tuning) for net in fork])
        if t < watch:
            depth = rng.random(n) < prob
            selectors.append(depth)
            word = draw(*target, rng.random((7, n)), deep=depth)[:3]
            words.append(word)
            for net in fork:
                if diffuse:
                    gain_update(net, word, depth, "regular", None, tuning)
                else:
                    update(net, *word, RULE, watch=True, deep=depth)
    words = np.array(words).transpose(1, 2, 0)
    used = np.array(selectors).T
    seen = used.any(axis=1)
    predictive = references(bayes(words, family, deep=used))
    oracle = np.stack([np.stack((kl(t.px, b.px), (t.joint*np.log((t.joint/t.px[:, None]) /
                       (b.joint/b.px[:, None]))).sum(axis=(1, 2, 3, 4))), -1) for t, b in zip(truth, predictive)], axis=1)
    direct = fork[0].copy()
    direct.lower_w = direct.lower_r = UNIT[words[1]].sum(axis=1)
    direct.upper_w = direct.upper_r = np.angle(direct.lower_w)
    readout = both_metrics(direct, target, truth, predictive)
    nets = {name: [net.copy() for net in fork] for name in arms}
    saved = {name: [] for name in arms}
    source = []
    prev = [np.zeros(n), np.zeros(n)]
    trial_rng = np.random.default_rng([seed, 56])
    mix_rng = np.random.default_rng([seed, 57])
    counts = np.zeros(n, dtype=int)
    depths = []
    for step in range(max(marks)+1):
        if step in marks:
            depths.append(counts.copy())
            for name, pair in nets.items():
                saved[name].append([both_metrics(net, target, truth, predictive, diffuse, tuning) for net in pair])
        if step == max(marks):
            break
        depth = trial_rng.random(n) < prob
        counts += depth
        noise = trial_rng.random((2, 9 if diffuse else 7, n))
        own = [propose(net, eps, depth) for net, eps in zip(nets["own"], noise)]
        teacher = [draw(*target, eps, depth) for eps in noise]
        if "protected_own" in nets:
            own_protected = [propose(net, eps, depth) for net, eps in zip(nets["protected_own"], noise)]
        if "bounded" in nets:
            laws = [gain_laws(net) if diffuse else visible_laws(net.phases()) for net in nets["own"]]
            quality = np.stack([combined([kl(t.px, s) for t, s in zip(truth, law)], prob) for law in laws])
            lam = np.minimum(1., quality/np.maximum(quality[::-1], np.finfo(float).tiny))
            better = []
            for coeff, donor in zip(lam, laws[::-1]):
                v = coeff[:, None, None, None]
                better.append(combined([kl(t.px, v*s+(1-v)*t.px) for t, s in zip(truth, donor)], prob))
            assert np.all(np.array(better) <= quality+1e-10)
            source.append(np.stack((quality, better, lam), -1))
        for name, pair in nets.items():
            for i, net in enumerate(pair):
                if name == "own":
                    word = own[i]
                elif name in ("teacher", "protected_teacher", "open_teacher"):
                    word = teacher[i]
                elif name == "twin":
                    word = own[1-i]
                elif name in ("protected_own", "protected_twin"):
                    word = own_protected[i if name == "protected_own" else 1-i]
                elif name == "bounded":
                    take = mix_rng.random(n) < lam[i]
                    word = tuple(np.where(take, a, b) for a, b in zip(own[1-i], teacher[i]))
                elif name.startswith("classic"):
                    wake = step % 2 == 0
                    word = teacher[i] if wake else propose(net, noise[i], depth)
                    if diffuse:
                        gain_classic(net, word, depth, wake, name == "classic_open", tuning)
                    else:
                        classic(net, word, RULE, wake, name == "classic_open", deep=depth)
                    continue
                else:
                    word = propose(net, noise[i], depth)
                mode = name if name in ("unjudged", "delayed") else "open" if name.startswith("open_") else "regular"
                verdict = (gain_update(net, word, depth, mode, prev[i], tuning) if diffuse else
                           update(net, *word[:3], RULE, mode=mode, deep=depth, previous=prev[i]))
                if name == "delayed":
                    prev[i] = verdict
                if name == "frozen_reader":
                    net.lower_r, net.upper_r = fork[i].lower_r.copy(), fork[i].upper_r.copy()
                if name == "frozen_writer":
                    net.lower_w, net.upper_w = fork[i].lower_w.copy(), fork[i].upper_w.copy()
                if name.startswith("protected_"):
                    protect(net, fork[i], seen)
                    assert np.array_equal(net.lower_w, fork[i].lower_w) and np.array_equal(net.lower_r, fork[i].lower_r)
                    assert np.array_equal(net.upper_w[seen], fork[i].upper_w[seen])
                    assert np.array_equal(net.upper_r[seen], fork[i].upper_r[seen])
    return {**{k: np.array(v) for k, v in saved.items()}, "source": np.array(source),
            "words": words, "flags": used, "depths": np.array(depths), "watching": np.array(watching),
            "oracle": oracle, "direct": readout, "target": np.array(target), "marks": marks,
            "metrics": (*METRICS, "writer_gain", "reader_gain") if diffuse else METRICS}


def budget(seed, n):
    totals = np.array([8, 16, 32, 64, 100, 128, 256, 512, 768])
    fractions = np.array([0., .125, .25, .5, .75, .875, 1.])
    rng = np.random.default_rng(seed)
    target = directions(rng, n, "soft")
    truth = visible_laws(target)
    init = setup(rng, n, RULE)
    noises = rng.random((max(totals), 7, n))
    depths = rng.random((max(totals), n)) < PROB
    values = np.empty((len(totals), len(fractions), n))
    for i, total in enumerate(totals):
        for j, f in enumerate(fractions):
            net = init.copy()
            w = total-round(f*total)
            for t in range(total):
                ph = target if t<w else net.phases()
                word = draw(*ph, noises[t], depths[t])
                update(net, *word[:3], RULE, watch=t<w, deep=depths[t])
            values[i, j] = combined([kl(t, g) for t, g in zip(truth, visible_laws(net.phases()))], PROB)
    return dict(totals=totals, fractions=fractions, grid=values)


def flat_joint(low, high):
    """Remove the shared h draw while exactly preserving each right observation given z."""
    upper = shifted(NOISE[1], high[:, None], GRID)
    left = upper @ NOISE[2, (GRID[None, :]-GRID[:, None]) % Q]
    second = shifted(NOISE[3], low[:, None, None], GRID[None, :]-GRID[:, None])
    right = (upper[:, :, None]*second).sum(axis=1)
    z, y, d = np.ix_(GRID, GRID, GRID)
    fine = NOISE[0, -z % Q]*left[:, (y-z) % Q]*right[:, (y+d-z) % Q]
    coarse = COARSE[(np.arange(PERIOD)[None, :]-GRID[:, None]) % PERIOD]
    return fine[:, :, None]*coarse[None, :, :, None, None]


def flat_compare(seed, n):
    rng = np.random.default_rng(seed)
    target = directions(rng, n, "soft")
    truth = visible_laws(target)
    fork = setup(rng, n, RULE)
    for _ in range(6):
        flag = rng.random(n) < PROB
        update(fork, *draw(*target, rng.random((7, n)), flag)[:3], RULE, watch=True, deep=flag)
    arms = {name: fork.copy() for name in ("tree_own", "tree_teacher", "flat_own", "flat_teacher")}
    result = {name: [] for name in arms}
    marks = (0, 16, 64, 128, 256, 512)
    for step in range(max(marks)+1):
        if step in marks:
            for name, net in arms.items():
                short, long = visible_laws(net.phases())
                if name.startswith("flat"):
                    long = flat_joint(*net.phases()).sum(axis=1)
                result[name].append(combined((kl(truth[0], short), kl(truth[1], long)), PROB))
        if step == max(marks):
            break
        flag = rng.random(n) < PROB
        eps, other = rng.random((2, 7, n))
        other[0] = eps[0]
        teacher = draw(*target, eps, flag)
        for name, net in arms.items():
            if name.endswith("teacher"):
                word = teacher
            else:
                word = draw(*net.phases(), eps, flag)
                if name == "flat_own":
                    y, d, c, z, h = word
                    y2, d2 = draw(*net.phases(), other, flag)[:2]
                    word = y, np.where(flag, (y2+d2-y) % Q, d), c, z, h
            update(net, *word[:3], RULE, deep=flag)
    return {**{k: np.array(v) for k, v in result.items()}, "marks": marks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("study", "budget", "flat"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=291921)
    parser.add_argument("--worlds", type=int, default=512)
    parser.add_argument("--chunk", type=int, default=32)
    parser.add_argument("--watch", type=int, default=6)
    parser.add_argument("--deep-prob", type=float, default=PROB)
    parser.add_argument("--family", choices=("soft", "independent"), default="soft")
    parser.add_argument("--diffuse", action="store_true")
    parser.add_argument("--calibrated", action="store_true", help="Use prior-predicted long-route sensory variances.")
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    parser.add_argument("--marks", type=int, nargs="+", default=MARKS)
    a = parser.parse_args()
    if a.calibrated and not a.diffuse:
        parser.error("--calibrated uses the diffuse circuit")
    if a.suite == "flat":
        out = flat_compare(a.seed, a.worlds)
    elif a.suite == "budget":
        out = budget(a.seed, a.worlds)
    else:
        runs = [study(np.random.SeedSequence([a.seed, off]).generate_state(1)[0], min(a.chunk, a.worlds-off),
                      a.watch, a.family, a.deep_prob, a.arms, a.marks, a.diffuse, PRIOR_TUNING if a.calibrated else EQUAL_TUNING)
                for off in tqdm(range(0, a.worlds, a.chunk), desc=a.family+" / depth")]
        out = {}
        for k in runs[0]:
            vals = [r[k] for r in runs]
            if k in ("marks", "metrics") or (k == "source" and not vals[0].size):
                out[k] = vals[0]
            else:
                axis = 0 if k in ("flags", "oracle", "direct") else 1 if k in ("words", "target", "depths") else 2
                out[k] = np.concatenate(vals, axis=axis)
    out["deep_probability"] = a.deep_prob
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **out)


if __name__ == "__main__":
    main()
