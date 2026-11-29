"""Local learning of displacements in a stochastic ring network."""
import argparse
from dataclasses import dataclass
import numpy as np


Q = 20
STEP = 2 * np.pi / Q
GRID = np.arange(Q)
ANGLE = STEP * GRID
UNIT = np.exp(1j * ANGLE)
PERIOD = 4
COARSE = np.exp(np.cos(2*np.pi*np.arange(PERIOD)/PERIOD))
COARSE /= COARSE.sum()
COARSE_ACTIVITY = COARSE[(np.arange(PERIOD)[:, None]-GRID) % PERIOD] / COARSE.max()
# Left reference, upper transition, and the two lower views.
KAPPA = (16., 20., 18., 18.)


def tuning(kappa):
    mass = np.exp(kappa * (np.cos(ANGLE) - 1))
    return mass / mass.sum()


NOISE = np.array([tuning(k) for k in KAPPA])


def cell(phase):
    x = (phase / STEP) % Q
    lo = np.floor(x).astype(int)
    return lo % Q, x - lo


def wrap(x):
    return np.angle(np.exp(1j * x))


def shifted(base, phi, index):
    lo, frac = cell(phi)
    return (1-frac)*base[(index-lo) % Q] + frac*base[(index-lo-1) % Q]


def base_joint(skip=False):
    """Joint of z-left, coarse-left modulo its period, anchor-left, and second-anchor."""
    z, y, d, h = np.ix_(GRID, GRID, GRID, GRID)
    transition = (h == z) if skip else NOISE[1, (h-z) % Q]
    sites = (NOISE[0, (-z) % Q] * transition *
             NOISE[2, (y-h) % Q] * NOISE[3, (y+d-h) % Q]).sum(axis=-1)
    coarse = COARSE[(np.arange(PERIOD)[None, :]-GRID[:, None]) % PERIOD]
    return sites[:, None] * coarse[:, :, None, None]


BASE = base_joint()
VISIBLE = BASE.sum(axis=0)
SHORT = base_joint(skip=True)
SHORT_VISIBLE = SHORT.sum(axis=0)


def translations(base, low, high):
    """Bilinear interpolation is part of the stochastic writer, including at evaluation."""
    a, f = cell(low)
    b, g = cell(high)
    y = GRID[None, :, None] - b[:, None, None]
    d = GRID[None, None, :] - a[:, None, None]
    f, g = f[:, None, None], g[:, None, None]
    result = ((1-g)*((1-f)*base[..., y % Q, d % Q] + f*base[..., y % Q, (d-1) % Q]) +
              g*((1-f)*base[..., (y-1) % Q, d % Q] + f*base[..., (y-1) % Q, (d-1) % Q]))
    return np.moveaxis(result, -3, 0)


def draw(low, high, noise, deep=True):
    """Return visible relative coordinates and hidden indices reserved for classic sleep."""
    perturb = [np.searchsorted(p.cumsum(), u) for p, u in zip(NOISE, noise[:4])]
    a, f = cell(low)
    b, g = cell(high)
    # Set the reference symbol to zero by equivariance. z and h remain random given the word.
    z = -perturb[0] % Q
    h = (z + b + (noise[4] < g) + perturb[1]) % Q
    h = np.where(deep, h, z)
    y = (h + perturb[2]) % Q
    d = (h + a + (noise[5] < f) + perturb[3] - y) % Q
    coarse = (z + np.searchsorted(COARSE.cumsum(), noise[6])) % PERIOD
    return y, d, coarse, z, h


def surface(word, left, masks):
    """Render each observation as two independent-looking landmarks in its own alphabet."""
    y, d, c, _, _ = word
    sizes = np.array([Q, PERIOD, Q, Q])[:, None]
    values = np.stack((left, c+left, y+left, y+d+left)) % sizes
    return np.stack((masks, (masks+values) % sizes))


def decode(raw):
    left, coarse, anchor, second = (raw[1]-raw[0]) % np.array([Q, PERIOD, Q, Q])[:, None]
    return (anchor-left) % Q, (second-anchor) % Q, (coarse-left) % PERIOD


@dataclass
class Network:
    lower_r: np.ndarray
    lower_w: np.ndarray
    upper_r: np.ndarray
    upper_w: np.ndarray
    association: np.ndarray
    last_long_score: np.ndarray | None = None

    def copy(self):
        return Network(*(None if v is None else v.copy() for v in vars(self).values()))

    def phases(self):
        return np.angle(self.lower_w), self.upper_w


@dataclass(frozen=True)
class Rule:
    concentration: float = 18.
    rate: float = .65
    verdict: str = "positive"
    witness: str = "association"
    spread: float = .22


def setup(rng, n, rule, independent_start=False):
    high = rng.uniform(-np.pi, np.pi, n)
    partner = rng.uniform(-np.pi, np.pi, n) if independent_start else high + rule.spread*rng.normal(size=n)
    lower = .4*np.exp(1j*rng.uniform(-np.pi, np.pi, (2, n)))
    # The first long word establishes the comparison for a learner using sensory history.
    last_long = np.ones(n) if rule.verdict == "previous_word" else None
    return Network(*lower, partner, high, np.zeros(n, dtype=complex), last_long)


def read(low, high, y, d, coarse, kappa, right_kappa=None):
    """Coincident input to a ring of root neurons. All angles are relative to the left cue."""
    branch = y*STEP + .5*wrap(d*STEP-low)
    mismatch = branch - high
    right_kappa = kappa if right_kappa is None else right_kappa
    afferent = (COARSE_ACTIVITY[coarse] * np.exp(kappa*(np.cos(ANGLE)-1)) *
                np.exp(right_kappa*(np.cos(mismatch[..., None]-ANGLE)-1)))
    peak = np.exp((kappa+right_kappa)*(np.cos(ANGLE)-1)).sum()
    amp = afferent.sum(axis=-1)
    # This complex quantity is the summed pre/post phase product of the active synapses.
    pair = np.exp(1j*branch) * (afferent @ UNIT.conj()) / peak
    return afferent / amp[..., None], pair, branch, amp / peak


def update(net, y, d, coarse, rule, *, watch=False, mode="regular", previous=None, deep=True, cover=1):
    low, high = cover*np.angle(net.lower_r), net.upper_r
    _, pair, branch, activity = read(low, np.where(deep, high, 0.), y, d % Q, coarse, rule.concentration)
    trial = np.exp(1j*branch)
    if rule.witness == "association":
        if watch or mode == "teacher_refresh":
            net.association += trial
        reference = np.angle(net.association)
    else:
        reference = low
    agreement = np.cos(branch-reference)
    if rule.verdict == "centered":
        verdict = agreement - np.cos(high-reference)
    elif rule.verdict == "better":
        verdict = (agreement > np.cos(high-reference)).astype(float)
    elif rule.verdict == "increase":
        verdict = np.maximum(0, agreement - np.cos(high-reference))
    elif rule.verdict == "signed":
        verdict = agreement
    elif rule.verdict == "tuning":
        verdict = np.exp((rule.concentration / 8) * (agreement - 1))
    elif rule.verdict == "previous_word":
        verdict = (agreement > net.last_long_score).astype(float)
        np.copyto(net.last_long_score, agreement, where=deep)
    else:
        verdict = (1+agreement)/2
    if mode == "unjudged":
        verdict = np.ones_like(verdict)
    elif mode == "delayed":
        verdict, previous = previous.copy(), verdict
    elif mode == "open":
        pair = pair / activity
    writer_phase = net.upper_w
    net.upper_r = np.where(deep, wrap(high + rule.rate*verdict*(pair*np.exp(-1j*high)).imag), high)
    net.upper_w = np.where(deep, wrap(writer_phase + rule.rate*verdict*(pair*np.exp(-1j*writer_phase)).imag), writer_phase)
    local = UNIT[d] if cover == 1 else np.exp(1j*d*STEP/cover)
    net.lower_r += local
    net.lower_w += local
    return previous if mode == "delayed" else verdict


def kl(p, q):
    return (p*(np.log(p)-np.log(q))).sum(axis=(-1, -2, -3))


def quick(seed, n, watch, steps, rule, family, independent_start=False):
    source = np.random.default_rng([seed, 1])
    low = source.uniform(-np.pi, np.pi, n)
    high = source.uniform(-np.pi, np.pi, n) if family == "independent" else low.copy()
    nets = [setup(np.random.default_rng([seed, 10+i]), n, rule, independent_start) for i in range(2)]
    for _ in range(watch):
        y, d, coarse, _, _ = draw(low, high, source.random((7, n)))
        for net in nets:
            update(net, y, d, coarse, rule, watch=True)
    arms = {a: [net.copy() for net in nets] for a in ("own", "teacher", "twin", "frozen_reader", "frozen_writer")}
    px = translations(VISIBLE, low, high)
    for step in range(max(steps)+1):
        if step in steps:
            scores = {k: np.stack([kl(px, translations(VISIBLE, *net.phases())) for net in pair]) for k, pair in arms.items()}
            errors = {k: np.mean([1-np.cos(net.upper_r-high) for net in pair]) for k, pair in arms.items()}
            print(step, np.round([v.mean() for v in scores.values()], 3), "reader", np.round(list(errors.values()), 3),
                  "win", round((scores["own"]<scores["teacher"]).mean(), 3))
        if step == max(steps):
            break
        noises = [source.random((7, n)) for _ in range(2)]
        own = [draw(*net.phases(), eps) for net, eps in zip(arms["own"], noises)]
        for arm, pair in arms.items():
            for i, net in enumerate(pair):
                if arm == "own":
                    word = own[i]
                elif arm == "teacher":
                    word = draw(low, high, noises[i])
                elif arm == "twin":
                    word = own[1-i]
                else:
                    word = draw(*net.phases(), noises[i])
                update(net, *word[:3], rule)
                if arm == "frozen_reader":
                    net.lower_r, net.upper_r = nets[i].lower_r.copy(), nets[i].upper_r.copy()
                elif arm == "frozen_writer":
                    net.lower_w, net.upper_w = nets[i].lower_w.copy(), nets[i].upper_w.copy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=291866)
    parser.add_argument("--worlds", type=int, default=96)
    parser.add_argument("--watch", type=int, default=12)
    parser.add_argument("--steps", type=int, nargs="+", default=(0, 16, 32, 64, 128, 256, 512))
    parser.add_argument("--concentration", type=float, default=18)
    parser.add_argument("--rate", type=float, default=.65)
    parser.add_argument("--witness", choices=("association", "shallow"), default="association")
    parser.add_argument("--verdict", choices=("positive", "centered", "signed", "better", "increase", "tuning", "previous_word"),
                        default="positive")
    parser.add_argument("--family", choices=("independent", "repeated"), default="independent")
    parser.add_argument("--independent-start", action="store_true")
    args = parser.parse_args()
    rule = Rule(args.concentration, args.rate, args.verdict, args.witness)
    quick(args.seed, args.worlds, args.watch, args.steps, rule, args.family, args.independent_start)
