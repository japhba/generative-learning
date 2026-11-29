"""A deep Gaussian reader and writer learn the intersection of two sensory constraints."""
import argparse
import itertools
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm


LEFT, HIDDEN, SENSOR = 1/3, 1/96, 2/3
DIFFERENCE = 2*SENSOR
VAR = np.array([LEFT + SENSOR/2, LEFT + HIDDEN + SENSOR/2])
PROBE = 4.
SLOPES = np.array([-.8, -.4, .4, .8])
TAU, OFFSET, INITIAL = 3.2, .18, np.sqrt(LEFT)
RATE, DEEP = .9, .25
MARKS = (0, 4, 16, 32, 64, 128, 256, 512, 1024)
MAIN_ARMS = ('own', 'teacher', 'twin', 'bounded', 'reflected', 'freeze_r', 'freeze_w', 'classic', 'classic_fast')
CLASSIC_RATES = {'classic': 1., 'weak_classic': 1., 'classic_decay': 1., 'classic_half': .5,
                 'classic_fast': 1.5, 'classic_double': 2., 'collapsed': 1., 'wake': 1., 'sleep': 1.}
FLATTEN = {'flat_own': 'both', 'flat_noise': 'noise', 'flat_polarity': 'polarity'}
ARMS = ('own', 'teacher', 'twin', 'bounded', 'reflected', 'freeze_r', 'freeze_w', 'freeze_upper_r',
        'freeze_upper_w', 'protected_own', 'protected_teacher', 'swap_high', 'swap_low', 'open_teacher',
        'open_own', 'no_slopes', 'blind', 'delayed', *FLATTEN, *CLASSIC_RATES)
METRICS = ('visible_kl', 'root_kl', 'bayes_writer_excess', 'bayes_reader_excess', 'shallow_writer_mse',
           'deep_writer_sq', 'deep_reader_sq', 'slope_reader_sq', 'true_activity', 'own_activity', 'tv',
           'verdict_cosine', 'reader_writer_gap_sq')
erf = np.vectorize(math.erf, otypes=[float])


def sq(x):
    return np.sum(x*x, axis=-1)


def templates(a, b):
    return np.stack((b-PROBE*a, b+PROBE*a), axis=-2)


def lines(c):
    return (c[..., 1, :]-c[..., 0, :])/(2*PROBE), c.mean(axis=-2)


def residual(x, a, b):
    return x - a*x[..., ::-1] - b


def vertex(c):
    a, b = lines(c)
    return (b + a*b[..., ::-1])/(1-a.prod(axis=-1, keepdims=True))


@dataclass
class Law:
    c: np.ndarray
    high: np.ndarray


@dataclass
class Net:
    r: Law
    w: Law
    nr: np.ndarray
    nw: np.ndarray
    previous: np.ndarray

    def copy(self):
        return Net(*(Law(v.c.copy(), v.high.copy()) for v in (self.r, self.w)),
                   self.nr.copy(), self.nw.copy(), self.previous.copy())


def start(rng, n, coupling):
    w, separate = rng.normal(0, INITIAL, (2, n, 2))
    r = coupling*w+np.sqrt(1-coupling**2)*separate
    cr, cw = rng.normal(0, .3, (2, n, 2, 2))
    return Net(Law(cr, r), Law(cw, w), np.ones((n, 2)), np.ones((n, 2)), np.zeros(n, dtype=bool))


def target_law(rng, n, broken):
    high = rng.normal(0, TAU, (n, 2))
    a = rng.choice(SLOPES, size=(n, 2))
    linked = rng.normal(0, TAU, (n, 2)) if broken else high
    b = residual(linked, a, 0) + rng.normal(0, OFFSET, (n, 2))
    return Law(templates(a, b), high)


def twice(x):
    return np.concatenate((x, x))


def swap(x):
    return np.roll(x, len(x)//2, axis=0)


def paired_law(law):
    return Law(twice(law.c), twice(law.high))


def schedule(rng, n, p):
    return rng.integers(0, 2, n), rng.choice([-1, 1], n), rng.random(n) < p


def noise(rng, n):
    return rng.normal(size=(5, n, 2)), rng.choice([-1, 1], n)


def draw(law, cue, random, flatten=''):
    """Condition out the two ancillary left measurements. u and h are for classic sleep only."""
    j, s, deep = cue
    eps, independent_s = random
    u = np.sqrt(LEFT)*eps[0]
    h = u + deep[:, None]*(law.high + np.sqrt(HIDDEN)*eps[1])
    other_h = (u + deep[:, None]*(law.high + np.sqrt(HIDDEN)*eps[4])
               if flatten in ('both', 'noise') else h)
    polarity = independent_s if flatten in ('both', 'polarity') else s
    a = h + np.sqrt(SENSOR)*eps[2]
    b = other_h + polarity[:, None]*law.c[np.arange(len(j)), j] + np.sqrt(SENSOR)*eps[3]
    return s[:, None]*(b-a), (a+b)/2, u, h


def learn_template(c, count, j, value):
    idx = np.arange(len(j)), j
    count[idx] += 1
    c[idx] += (value-c[idx])/count[idx][:, None]


def read(net, cue, mid):
    j, s, m = cue
    x = mid - s[:, None]*net.r.c[np.arange(len(j)), j]/2
    err = x - m[:, None]*net.r.high
    variance = VAR[m.astype(int), None]
    root = (LEFT/variance)*err
    h = m[:, None]*net.r.high + ((LEFT+HIDDEN*m[:, None])/variance)*err
    return x, root, h, np.exp(-sq(err)/(2*variance[:, 0]))


def practice(net, cue, sensory, rate, mode=''):
    j, _, deep = cue
    d, mid = sensory
    x, root, _, activity = read(net, cue, mid)
    a, b = lines(net.r.c)
    if mode == 'no_slopes':
        a = np.zeros_like(a)
    better = sq(residual(x, a, b)) < sq(residual(net.r.high, a, b))
    signal = better
    if mode == 'blind':
        signal = np.ones_like(better)
    elif mode == 'delayed':
        signal = net.previous.copy()
    elif mode == 'open':
        activity = np.ones_like(activity)
    np.copyto(net.previous, better, where=deep)
    gain = (rate*deep*signal*activity)[:, None]
    translation = x-root
    net.w.high += gain*(translation-net.w.high)
    net.r.high += gain*(translation-net.r.high)
    learn_template(net.r.c, net.nr, j, d)
    learn_template(net.w.c, net.nw, j, d)


def classic(net, cue, word, rate, wake, mode):
    j, s, m = cue
    d, mid, u, h = word
    x, read_u, read_h, activity = read(net, cue, mid)
    if wake:
        gain = rate*m*(activity if mode=='weak_classic' else 1)
        credit = x-read_u if mode=='collapsed' else read_h-read_u
        net.w.high += gain[:, None]*(credit-net.w.high)
        learn_template(net.w.c, net.nw, j, s[:, None]*(mid-read_h)+d/2)
    else:
        net.r.high += (rate*m)[:, None]*((h-u)-(read_h-read_u))
        idx = np.arange(len(m)), j
        net.nr[idx] += 1
        net.r.c[idx] += s[:, None]*(read_h-h)/net.nr[idx][:, None]


def risks(law, reference, p, recognition=False):
    dc = sq(law.c-reference.c).mean(axis=-1)
    dt = sq(law.high-reference.high)
    prob = np.array([1-p, p])
    if recognition:
        k = LEFT/VAR
        f = k*k/(2*LEFT*(1-k))
        return np.dot(prob, f)*dc/4 + p*f[1]*dt
    return (1/(2*DIFFERENCE)+np.dot(prob, 1/VAR)/8)*dc + p/(2*VAR[1])*dt


def television(law, ref, p):
    dc, dh = law.c-ref.c, law.high-ref.high
    out = 0.
    for m, pm in enumerate((1-p, p)):
        for s in (-1, 1):
            dist = sq(dc)/DIFFERENCE + sq(m*dh[:, None, :] + s*dc/2)/VAR[m]
            out += pm/2 * erf(np.sqrt(dist/8)).mean(axis=1)
    return out


def activity(net, source):
    dc = source.c-net.r.c
    dh = source.high-net.r.high
    return sum(.25*np.exp(-sq(dh[:, None]+s*dc/2)/(4*VAR[1])).mean(axis=1) for s in (-1, 1))


def metrics(net, truth, post, p):
    a, b = lines(net.r.c)
    error = residual(net.r.high, a, b)
    descent = -error + (a*error)[:, ::-1]
    actual = truth.high-net.r.high
    norm = np.sqrt(sq(descent)*sq(actual))
    # The direction to truth is undefined in the intervention that puts the reader exactly there.
    cosine = np.divide((descent*actual).sum(axis=-1), norm, out=np.full_like(norm, np.nan), where=norm>0)
    return np.stack((risks(net.w, truth, p), risks(net.r, truth, p, True),
                     risks(net.w, post, p), risks(net.r, post, p, True),
                     sq(net.w.c-truth.c).mean(axis=1), sq(net.w.high-truth.high), sq(net.r.high-truth.high),
                     sq(lines(net.r.c)[0]-lines(truth.c)[0]), activity(net, truth), activity(net, net.w),
                     television(net.w, truth, p), cosine, sq(net.r.high-net.w.high)), axis=-1)


def encode(sensory, shares):
    code = .5 + np.arctan(sensory)/np.pi
    return np.stack((shares[0], shares[1], (code+shares[0]+shares[1]) % 1))


def decode(raw):
    return np.tan(np.pi*((raw[2]-raw[0]-raw[1]) % 1 - .5))


def posterior(cues, words, broken=False):
    """Gaussian conjugacy conditional on two discrete slopes. Integrate all 16 hypotheses."""
    j, s, m = (np.asarray(x) for x in zip(*cues))
    d, mid = (np.asarray(x) for x in zip(*words))
    t = PROBE*(2*j-1)
    iv = 1/VAR[m.astype(int)]
    wb = 1/DIFFERENCE+iv/4
    cross = (m*s*iv/2).sum(axis=0)
    wh = (m*iv).sum(axis=0)
    yb = d/DIFFERENCE+(s*iv/2)[..., None]*mid
    yh = ((m*iv)[..., None]*mid).sum(axis=0)
    utb = (t*wb).sum(axis=0)
    uth = (t*m*s*iv/2).sum(axis=0)
    yt = (t[..., None]*yb).sum(axis=0)
    tt = (t*t*wb).sum(axis=0)
    strength = wb.sum(axis=0)
    yb = yb.sum(axis=0)
    eye = np.eye(2)
    high = np.column_stack((eye, np.zeros((2, 2))))
    logp, angles, intercept, center = [], [], [], []
    for a in itertools.product(SLOPES, repeat=2):
        a = np.asarray(a)
        mat = eye-np.diag(a)@eye[::-1]
        if broken:
            # The independent vertex used for the lines can be integrated into the intercept prior.
            base = np.column_stack((np.zeros((2, 2)), eye))
            prior = np.zeros((4, 4))
            prior[:2, :2] = eye/TAU**2
            prior[2:, 2:] = np.linalg.inv(TAU**2*mat@mat.T+OFFSET**2*eye)
        else:
            base = np.column_stack((mat, eye))
            prior = np.diag([1/TAU**2]*2+[1/OFFSET**2]*2)
        prec = (prior + strength[:, None, None]*(base.T@base) + wh[:, None, None]*(high.T@high)
                + cross[:, None, None]*(high.T@base+base.T@high))
        natural = (yb-utb[:, None]*a)@base + (yh-uth[:, None]*a)@high
        mu = np.linalg.solve(prec, natural[..., None])[..., 0]
        lack = -2*(yt@a)+tt*sq(a)
        logp.append((np.linalg.slogdet(prior)[1]-np.linalg.slogdet(prec)[1]-lack+(mu*natural).sum(axis=1))/2)
        center.append(mu@high.T)
        intercept.append(mu@base.T)
        angles.append(a)
    prob = np.exp(logp-np.max(logp, axis=0))
    prob /= prob.sum(axis=0)
    return Law(templates(prob.T@np.array(angles), (prob[..., None]*intercept).sum(axis=0)),
               (prob[..., None]*center).sum(axis=0))


def study(seed, n, watch, marks, arms, p=DEEP, rate=RATE, coupling=0., broken=False, align='none'):
    rng = np.random.default_rng(seed)
    truth = target_law(rng, n, broken)
    target = paired_law(truth)
    fork = start(rng, 2*n, coupling)
    def paired(x):
        return x.reshape(2, n, -1)
    hist, watch_cues, observed = [], [], []
    watch_marks = sorted({0, watch, *(2**k for k in range(watch.bit_length()) if 2**k < watch)})
    for t in range(watch+1):
        if t in watch_marks:
            hist.append(paired(metrics(fork, target, target, p)))
        if t < watch:
            cue = schedule(rng, n, p)
            obs = draw(truth, cue, noise(rng, n))[:2]
            watch_cues.append(cue)
            observed.append(obs)
            practice(fork, tuple(map(twice, cue)), tuple(map(twice, obs)), rate)
    post = paired_law(posterior(watch_cues, observed, broken))
    if align=='upper':
        fork.r.high[:], fork.w.high[:] = target.high, target.high
    elif align=='lower':
        fork.r.c[:], fork.w.c[:] = target.c, target.c
    seen = twice(np.any(np.array([row[2] for row in watch_cues]), axis=0))
    comparator = Law(fork.w.c, vertex(fork.w.c))
    records = dict(watch=np.array(hist), watch_marks=np.array(watch_marks), marks=np.array(marks),
                   seen=seen[:n], target_c=truth.c, target_high=truth.high,
                   posterior_c=post.c[:n], posterior_high=post.high[:n],
                   oracle_point=paired(risks(post, target, p)), oracle_root=paired(risks(post, target, p, True)),
                   direct=paired(risks(comparator, target, p)), fork_high=np.stack((fork.r.high, fork.w.high), axis=1),
                   metrics=np.array(METRICS), seed=seed, rate=rate, coupling=coupling, prob=p, hidden=HIDDEN,
                   initial=INITIAL, align=align)
    learners = {k: fork.copy() for k in arms}
    traces = {k: [] for k in arms}
    source_sum = np.zeros((2*n, 3))
    for t in tqdm(range(max(marks)+1), desc="Continuation", leave=False, disable=None):
        if t in marks:
            for name, net in learners.items():
                traces[name].append(paired(metrics(net, target, post, p)))
        if t == max(marks):
            break
        cue = schedule(rng, 2*n, p)
        # Route, probe and polarity frequencies are identical even trial by trial across donor twins.
        cue = tuple(twice(v[:n]) for v in cue)
        random = noise(rng, 2*n)
        teacher = draw(target, cue, random)
        writer = learners['own'].w
        donor = Law(writer.c.copy(), writer.high.copy())
        own = draw(donor, cue, random)
        for k, net in learners.items():
            mode = ''
            if k in CLASSIC_RATES:
                wake = k=='wake' or (k!='sleep' and t%2==0)
                word = teacher if wake else draw(net.w, cue, random)
                eta = rate/(1+t*p/8) if k=='classic_decay' else rate*CLASSIC_RATES[k]
                classic(net, cue, word, eta, wake, k)
                continue
            if k in ('teacher', 'open_teacher', 'protected_teacher'):
                w = teacher
            elif k == 'own':
                w = own
            elif k == 'twin':
                w = tuple(map(swap, own))
            elif k == 'bounded':
                loss = risks(donor, target, p)
                twin_loss = swap(loss)
                use_twin = (twin_loss <= loss)[:, None]
                source_sum += np.column_stack((loss, np.where(use_twin[:, 0], twin_loss, 0), use_twin))
                if t+1 in marks:
                    records['quality_'+str(t+1)] = paired(source_sum/(t+1))
                w = tuple(np.where(use_twin, swap(x), y) for x, y in zip(own, teacher))
            elif k == 'reflected':
                reflection = Law(2*target.c-donor.c, 2*target.high-donor.high)
                assert np.allclose(risks(reflection, target, p), risks(donor, target, p), atol=1e-12, rtol=1e-12)
                w = draw(reflection, cue, random)
            elif k in ('swap_high', 'swap_low'):
                law = Law(donor.c, swap(donor.high)) if k=='swap_high' else Law(swap(donor.c), donor.high)
                w = draw(law, cue, random)
            elif k in FLATTEN:
                w = draw(net.w, cue, random, FLATTEN[k])
            else:
                w = draw(net.w, cue, random)
            if k.startswith('open_'):
                mode = 'open'
            elif k in ('no_slopes', 'blind', 'delayed'):
                mode = k
            practice(net, cue, w[:2], rate, mode)
            if k=='freeze_r':
                net.r.c[:], net.r.high[:] = fork.r.c, fork.r.high
            if k=='freeze_w':
                net.w.c[:], net.w.high[:] = fork.w.c, fork.w.high
            if k=='freeze_upper_r':
                net.r.high[:] = fork.r.high
            if k=='freeze_upper_w':
                net.w.high[:] = fork.w.high
            if k.startswith('protected_'):
                for v, old in zip((net.r, net.w), (fork.r, fork.w)):
                    v.c[:] = old.c
                    v.high[seen] = old.high[seen]
                    assert np.array_equal(v.high[seen], old.high[seen]) and np.array_equal(v.c, old.c)
    records.update({k: np.array(v) for k, v in traces.items()})
    return records


def allocation(seed, n, out):
    totals = np.array([64, 100, 128, 256, 512, 1024])
    fractions = np.linspace(0, 1, 5)
    watched = np.rint((1-fractions[:, None])*totals).astype(int)
    rng = np.random.default_rng(seed)
    truth = target_law(rng, n, False)
    target = paired_law(truth)
    net = start(rng, 2*n, 0.)
    forks = {}
    for t in range(totals.max()+1):
        if t in watched:
            forks[t] = net.copy()
        if t < totals.max():
            cue = schedule(rng, n, DEEP)
            obs = draw(truth, cue, noise(rng, n))[:2]
            practice(net, tuple(map(twice, cue)), tuple(map(twice, obs)), RATE)
    grid = np.empty((2, len(fractions), len(totals), 2, n, 2))
    for w in tqdm(np.unique(watched), desc="Watching budgets", disable=None):
        indices = np.argwhere(watched==w)
        ends = totals[indices[:, 1]]-w
        gen = np.random.default_rng([seed, int(w), 117])
        own, twin = forks[w].copy(), forks[w].copy()
        for t in range(ends.max()+1):
            for fi, ti in indices[ends==t]:
                for row, v in enumerate((own, twin)):
                    grid[row, fi, ti] = np.stack((risks(v.w, target, DEEP),
                                                  risks(v.r, target, DEEP, True)), -1).reshape(2, n, 2)
            if t < ends.max():
                cue = tuple(map(twice, schedule(gen, n, DEEP)))
                obs = draw(own.w, cue, noise(gen, 2*n))[:2]
                practice(own, cue, obs, RATE)
                practice(twin, cue, tuple(map(swap, obs)), RATE)
    np.savez_compressed(out, grid=grid, watched=watched, totals=totals, fractions=fractions,
                        seed=seed, hidden=HIDDEN, initial=INITIAL)


def run(args):
    data = study(args.seed, args.worlds, args.watch, args.marks, tuple(args.arms),
                 args.p, args.rate, args.coupling, args.broken, args.align)
    np.savez_compressed(args.out, **data)
    for k in args.arms:
        vals = data[k].mean(axis=(1, 2))
        print(k, 'visible', vals[:, 0].round(3), 'endpoint root / Bayesian excesses', vals[-1, 1:4].round(4))
    print('Watching visible, root, shallow squared error, deep squared error:')
    print(data['watch'].mean((1, 2))[:, [0, 1, 4, 5]].round(3))
    print('Posterior point writer/root and direct solve at fork:',
          *(round(data[k].mean(), 5) for k in ('oracle_point','oracle_root','direct')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=82401)
    parser.add_argument('--worlds', type=int, default=4096)
    parser.add_argument('--watch', type=int, default=128)
    parser.add_argument('--marks', type=int, nargs='+', default=MARKS)
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=MAIN_ARMS)
    parser.add_argument('--p', type=float, default=DEEP)
    parser.add_argument('--rate', type=float, default=RATE)
    parser.add_argument('--coupling', type=float, default=0.)
    parser.add_argument('--hidden', type=float, default=HIDDEN)
    parser.add_argument('--initial', type=float, default=INITIAL)
    parser.add_argument('--allocation', action='store_true')
    parser.add_argument('--broken', action='store_true')
    parser.add_argument('--align', choices=('none', 'upper', 'lower'), default='none')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    HIDDEN = args.hidden
    INITIAL = args.initial
    VAR[1] = LEFT+HIDDEN+SENSOR/2
    if args.allocation:
        allocation(args.seed, args.worlds, args.out)
    else:
        run(args)
