"""Exact finite-state comparison for the two-level binary chain in the accompanying note."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import product
from pathlib import Path
import csv

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = Path("/nfs/gatsbystor/jbauer/generative-learning/posterior_chain_practice")
FIGURES = ROOT / "tex/notes/figures"
SIGNS = np.array(list(product((-1, 1), repeat=2)))
WORDS = np.array(list(product((-1, 1), repeat=3)))
EDGES = WORDS[:, :-1] * WORDS[:, 1:]
WORD_GROUPS = [np.flatnonzero((EDGES == e).all(axis=1)) for e in SIGNS]
METRICS = ("population_kl", "writer_bayes_kl", "reader_bayes_kl", "reader_teacher_kl", "top_weight_mse",
           "middle_alignment", "top_alignment", "root_accuracy", "own_deep_pass", "teacher_deep_pass")
ARMS = ("Own", "Fresh teacher", "Twin", "Quality-capped twin", "Frozen reader", "Frozen writer", "Frozen middle")


def kl(p, q):
    return (p * np.log(p / q)).sum(axis=-1)


def binary_kl(p, q):
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))


class Chain:
    def __init__(self, alpha=.85, kappa=.9, beta=.9, long_prob=.65, magnitude=.98, agreement=.95, watch_count=2):
        self.watch_count = watch_count
        self.alpha, self.kappa, self.beta = alpha, kappa, beta
        self.long_prob, self.magnitude, self.agreement = long_prob, magnitude, agreement
        edge_sign = np.column_stack((SIGNS[:, 0], SIGNS.prod(axis=1)))
        self.likelihood = ((1 + alpha * WORDS[:, 0]) / 2
                           * ((1 + kappa * edge_sign[:, None] * EDGES) / 2).prod(axis=2))
        self.root_given_world = (1 + beta * SIGNS[:, [-1]] * WORDS[:, -1]) / 2
        self.teacher = self.likelihood[-1]
        self.short_teacher = ((1 + kappa * SIGNS) / 2).prod(axis=1)
        self.canonical_means = alpha * kappa ** np.arange(1, 3)

    @cache
    def evidence(self, counts):
        return tuple(np.tanh(np.arctanh(self.kappa) * np.asarray(counts)))

    def reverse_prior(self, u, t):
        # Normalize the two possible predecessor weights directly, including near saturation.
        u1, u2 = u
        a, b = SIGNS.T
        numerator = (1 + u1 * a) * (1 + t[1] * a * b)
        other = (1 - u1 * a) * (1 - t[1] * a * b)
        return (1 + u2 * b) / 2 * numerator / (numerator + other)

    @cache
    def law(self, u, t):
        weights = self.reverse_prior(u, t)
        joint = weights[:, None] * self.likelihood
        visible = joint.sum(axis=0)
        root = (joint * self.root_given_world).sum(axis=0) / visible
        return visible, root

    @cache
    def deep_pass(self, reader, t):
        # A local read of each canonical latent from its visible sign. Both must pass.
        sign = WORDS[:, 1:] * reader
        local = (1 + self.canonical_means) * (1 + sign) / (2 * (1 + self.canonical_means * sign))
        # Compare the two priors for the upper orientation after reading the actual middle sign.
        middle, top = reader
        proposed = t[1] * middle
        b = np.array([1., -1.])
        conditional_middle = (middle + t[1] * b) / (1 + proposed * b)
        likelihood = (1 + self.canonical_means[0] * WORDS[:, [1]] * conditional_middle) / 2
        d = (likelihood[:, 0] - likelihood[:, 1]) / likelihood.sum(axis=1)
        slope = (1 - d*d) / ((1 + d*proposed) * (1 + d*top))
        return local.prod(axis=1) * np.minimum(1., slope)

    @cache
    def advance(self, state, t, depth, arm="Own"):
        reader, writer = state
        def step(u):
            first = t[0] if depth >= 1 and arm != "Frozen middle" else u[0]
            second = t[1] * u[0] if depth == 2 else u[1]
            return first, second
        return (reader if arm == "Frozen reader" else step(reader),
                writer if arm == "Frozen writer" else step(writer))

    def initial(self):
        for a in SIGNS:
            for b in SIGNS:
                prob = np.where(a == b, self.agreement, 1 - self.agreement).prod() / len(SIGNS)
                if prob:
                    yield (tuple(self.magnitude * a), tuple(self.magnitude * b)), prob

    @cache
    def metrics(self, state, t):
        reader, writer = state
        optimum = (t[0], t[0] * t[1])
        bayes, h_bayes = self.law(optimum, t)
        current, _ = self.law(writer, t)
        _, h_read = self.law(reader, t)
        short = ((1 + self.kappa * SIGNS * t) / 2).prod(axis=1)
        long = self.long_prob
        decision = np.sign(h_read - .5)
        accuracy = self.teacher @ (.5 + decision * (self.root_given_world[-1] - .5))
        gate = self.deep_pass(reader, t)
        return np.array([long * kl(self.teacher, current) + (1 - long) * kl(self.short_teacher, short),
                         long * kl(bayes, current), bayes @ binary_kl(h_bayes, h_read),
                         self.teacher @ binary_kl(self.root_given_world[-1], h_read), (writer[1] - optimum[1])**2,
                         *writer, accuracy, current @ gate, self.teacher @ gate])

    def watching(self, short_only=False):
        # The sign gauge makes every true world equivalent to (++). Both twins see exactly the same history.
        checkpoints = [((0, 0), 1., dict(self.initial()))]
        for _ in range(self.watch_count):
            children = []
            for counts, prob, cohort in checkpoints:
                for e, pe in zip(SIGNS, self.short_teacher):
                    nc = (counts[0] + e[0], counts[1] + e[1])
                    children.append((nc, prob * pe * (1. if short_only else 1 - self.long_prob), cohort))
                if short_only:
                    continue
                for i, e in enumerate(EDGES):
                    nc = (counts[0] + e[0], counts[1] + e[1])
                    t = self.evidence(nc)
                    updated = defaultdict(float)
                    for state, pr in cohort.items():
                        deep = self.deep_pass(state[0], t)[i]
                        for depth, accepted in [(1, 1 - deep), (2, deep)]:
                            updated[self.advance(state, t, depth)] += pr * accepted
                    children.append((nc, prob * self.long_prob * self.teacher[i], updated))
            checkpoints = children
        assert np.isclose(sum(weight for _, weight, _ in checkpoints), 1.)
        return checkpoints

    def single_arm(self, counts, initial, arm, horizon):
        t = self.evidence(counts)
        states = initial.copy()
        curve = []
        for step in range(horizon + 1):
            curve.append(sum(p * self.metrics(s, t) for s, p in states.items()))
            if step == horizon:
                break
            new = defaultdict(float)
            for state, p in states.items():
                reader, writer = state
                visible = self.law(writer, t)[0]
                deep = visible @ self.deep_pass(reader, t)
                rates = (1 - self.long_prob, self.long_prob * (1 - deep), self.long_prob * deep)
                for depth, rate in enumerate(rates):
                    new[self.advance(state, t, depth, arm)] += p * rate
            states = new
        return np.array(curve)

    def twin_arms(self, counts, cohorts, horizon):
        # Condition on the *same* watched word and length before taking the independent product.
        t = self.evidence(counts)
        reachable = set(s for _, cohort in cohorts for s in cohort)
        frontier = list(reachable)
        while frontier:
            state = frontier.pop()
            for depth in (1, 2):
                nxt = self.advance(state, t, depth)
                if nxt not in reachable:
                    reachable.add(nxt)
                    frontier.append(nxt)
        states = sorted(reachable)
        n = len(states)
        index = {s: i for i, s in enumerate(states)}
        after = np.array([[index[self.advance(s, t, depth)] for s in states] for depth in (1, 2)])
        outcome = np.stack([self.deep_pass(r, t) for r, _ in states])
        emissions = np.stack([self.law(w, t)[0] for _, w in states])
        own_pass = (outcome * emissions).sum(axis=1)
        rec_on_donor = outcome @ emissions.T
        both = outcome @ (outcome * emissions).T
        rec_on_teacher = outcome @ self.teacher
        scores = np.stack([self.metrics(s, t) for s in states])
        replace = scores[:, [0]] < scores[None, :, 0]
        # On replacement the donor still practices on its own draw. Its gate is independent of the recipient's.
        capped_rec = np.where(replace, rec_on_teacher[:, None], rec_on_donor)
        capped_both = np.where(replace, rec_on_teacher[:, None] * own_pass, both)
        initial = np.zeros((n, n))
        for weight, cohort in cohorts:
            row = np.zeros(n)
            for state, p in cohort.items():
                row[index[state]] = p
            initial += weight * np.outer(row, row)
        destinations = [(i[:, None] * n + j).ravel() for i in after for j in after]
        result = {}
        for arm, rec, common in [("Twin", rec_on_donor, both), ("Quality-capped twin", capped_rec, capped_both)]:
            chances = (1 - rec - own_pass + common, own_pass - common, rec - common, common)
            assert min(p.min() for p in chances) > -1e-12
            joint = initial.copy()
            curve = []
            for step in range(horizon + 1):
                curve.append(joint.sum(axis=1) @ scores)
                if step == horizon:
                    break
                nxt = (1 - self.long_prob) * joint
                for dest, chance in zip(destinations, chances):
                    nxt += self.long_prob * np.bincount(dest, weights=(joint * chance).ravel(), minlength=n*n).reshape(n, n)
                joint = nxt
            assert np.isclose(joint.sum(), initial.sum())
            result[arm] = np.array(curve)
        return result

    def fresh(self, checkpoints, horizon):
        states = defaultdict(float)
        for counts, weight, cohort in checkpoints:
            for state, p in cohort.items():
                states[counts, state] += weight * p
        curve = []
        for step in range(horizon + 1):
            curve.append(sum(p * self.metrics(s, self.evidence(c)) for (c, s), p in states.items()))
            if step == horizon:
                break
            new = defaultdict(float)
            for (counts, state), p in states.items():
                for edges, rates in self.teacher_events(state[0], counts):
                    next_counts = (counts[0] + edges[0], counts[1] + edges[1])
                    t = self.evidence(next_counts)
                    for depth, rate in enumerate(rates):
                        new[next_counts, self.advance(state, t, depth)] += p * rate
            states = new
        assert np.isclose(sum(states.values()), 1.)
        return np.array(curve)

    @cache
    def teacher_events(self, reader, counts):
        result = []
        for edges, ids in zip(SIGNS, WORD_GROUPS):
            new_counts = (counts[0] + edges[0], counts[1] + edges[1])
            deep = self.deep_pass(reader, self.evidence(new_counts))
            prob = self.teacher[ids].sum()
            passed = self.teacher[ids] @ deep[ids]
            rates = ((1 - self.long_prob) * prob, self.long_prob * (prob - passed), self.long_prob * passed)
            result.append((edges, rates))
        return result

    def study(self, steps, fresh_steps, short_only=False):
        checkpoints = self.watching(short_only)
        grouped = defaultdict(list)
        for counts, weight, cohort in checkpoints:
            grouped[counts].append((weight, cohort))
        result = {arm: np.zeros((steps + 1, len(METRICS))) for arm in ARMS if arm != "Fresh teacher"}
        for counts, cohorts in grouped.items():
            marginal = defaultdict(float)
            for weight, cohort in cohorts:
                for s, p in cohort.items():
                    marginal[s] += weight * p
            for arm in ("Own", "Frozen reader", "Frozen writer", "Frozen middle"):
                result[arm] += self.single_arm(counts, marginal, arm, steps)
            for arm, curve in self.twin_arms(counts, cohorts, steps).items():
                result[arm] += curve
        result["Fresh teacher"] = self.fresh(checkpoints, fresh_steps)
        return result


class ClassicWakeSleep:
    """Ungated wake with exact expected complete-data score, sleep with a sampled latent label."""

    def __init__(self, chain):
        self.chain = chain
        self.edge_likelihood = np.stack([chain.likelihood[:, group].sum(axis=1) for group in WORD_GROUPS], axis=1)
        weights = defaultdict(float)
        for counts, p, cohort in chain.watching():
            for (reader, writer), mass in cohort.items():
                weights[counts, reader, writer] += p * mass
        counts, readers, writers = (np.asarray(values) for values in zip(*weights))
        self.start = np.array(list(weights.values())), counts, np.arctanh(readers), np.arctanh(writers)

    @staticmethod
    def reverse_scores(logits, coupling):
        a, b = SIGNS.T
        lower = logits[:, [0]] + coupling[:, None] * b
        top = logits[:, [1]]
        law = np.exp(-np.logaddexp(0., -2*b*top) - np.logaddexp(0., -2*a*lower))
        score = np.stack((a - np.tanh(lower), b - np.tanh(top)), axis=2)
        return law, score

    def outcomes(self, state, phase, rate):
        mass, counts, reader, writer = state
        chain = self.chain
        scale = np.arctanh(chain.kappa)
        if phase == "W":
            for edge, prob in zip(SIGNS, chain.short_teacher):
                yield mass * (1 - chain.long_prob) * prob, counts + edge, reader, writer
            for i, edge in enumerate(SIGNS):
                new_counts = counts + edge
                coupling = scale * new_counts[:, 1]
                inference, _ = self.reverse_scores(reader, coupling)
                _, scores = self.reverse_scores(writer, coupling)
                inferred = inference * self.edge_likelihood[:, i]
                inferred /= inferred.sum(axis=1, keepdims=True)
                grad = np.einsum("nt,ntd->nd", inferred, scores)
                yield mass * chain.long_prob * chain.short_teacher[i], new_counts, reader, writer + rate * grad
        else:
            yield mass * (1 - chain.long_prob), counts, reader, writer
            coupling = scale * counts[:, 1]
            source, _ = self.reverse_scores(writer, coupling)
            inference, scores = self.reverse_scores(reader, coupling)
            for i in range(len(SIGNS)):
                inferred = inference * self.edge_likelihood[:, i]
                inferred /= inferred.sum(axis=1, keepdims=True)
                mean_score = np.einsum("nt,ntd->nd", inferred, scores)
                for j in range(len(SIGNS)):
                    joint = source[:, j] * self.edge_likelihood[j, i]
                    grad = scores[:, j, :] - mean_score
                    yield mass * chain.long_prob * joint, counts, reader + rate * grad, writer

    def population_risk(self, state):
        mass, counts, _, writer = state
        chain = self.chain
        scale = np.arctanh(chain.kappa)
        prior, _ = self.reverse_scores(writer, scale * counts[:, 1])
        long = prior @ chain.likelihood
        t = np.tanh(scale * counts)
        short = ((1 + chain.kappa * SIGNS * t[:, None]) / 2).prod(axis=-1)
        return mass @ (chain.long_prob * kl(chain.teacher, long) + (1 - chain.long_prob) * kl(chain.short_teacher, short))

    def loss(self, schedule, wake_rate, sleep_rate):
        state = self.start
        # A final sleep changes only the reader, so can be marginalized in a writer-risk calculation.
        effective = schedule.rstrip("S")
        if not effective:
            return self.population_risk(state)
        for phase in effective[:-1]:
            branches = self.outcomes(state, phase, wake_rate if phase == "W" else sleep_rate)
            state = tuple(np.concatenate(values) for values in zip(*branches))
        assert np.isclose(state[0].sum(), 1.)
        return sum(self.population_risk(branch) for branch in self.outcomes(state, effective[-1], wake_rate))


def check_posterior(chain):
    for counts in product(range(-2, 3), repeat=2):
        t = chain.evidence(counts)
        m = (t[0], t[0] * t[1])
        pi = ((1 + t[0] * SIGNS[:, 0]) * (1 + t[1] * SIGNS.prod(axis=1))) / 4
        np.testing.assert_allclose(chain.reverse_prior(m, t), pi)
        direct = (1 + chain.alpha * WORDS[:, 0]) / 2 * ((1 + chain.kappa * EDGES * t) / 2).prod(axis=1)
        p, root = chain.law(m, t)
        np.testing.assert_allclose(p, direct)
        updated = (t + chain.kappa * EDGES) / (1 + chain.kappa * EDGES * t)
        np.testing.assert_allclose(root, (1 + chain.beta * WORDS[:, -1] * updated.prod(axis=1)) / 2)
        assert chain.advance((m, m), t, 2) == (m, m)


def baseline_rates():
    common = (.25, 1, 2, 3, 4, 6, 8, 10, 12, 16, 24, 32, 64, 128)
    rates = [(schedule, w, w) for schedule in ("WWWW", "WSWS", "SWSW") for w in common]
    rates += list(product(("WSWS", "SWSW"), (4, 8, 10, 12, 14, 16, 24), (0, 1, 4, 8, 12, 16, 32)))
    return sorted(set(rates))


@cache
def classic_model():
    return ClassicWakeSleep(Chain())


def evaluate_rates(spec):
    schedule, wake, sleep = spec
    return *spec, classic_model().loss(schedule, wake, sleep)


def figure(curves):
    fig, axes = plt.subplots(2, 2, layout="constrained")
    controls = (("Own", "Fresh teacher", "Twin", "Wake–sleep"),
                ("Own", "Frozen reader"), ("Own", "Frozen writer"), ("Own", "Frozen middle"))
    panels = ((0, "Population KL"), (1, "Writer posterior KL"),
              (2, "Latent reader posterior KL"), (4, "Upper-weight MSE"))
    for ax, names, (metric, ylabel) in zip(axes.flat, controls, panels):
        for name in names:
            ax.plot(curves[name][:, metric], label=name)
        ax.set(xlabel="Trials after Watching", ylabel=ylabel)
        ax.set_ylim(bottom=0)
        ax.legend()
    base = FIGURES / "posterior_chain_practice"
    with plt.rc_context({"svg.fonttype": "none", "svg.hashsalt": "posterior-chain-practice"}):
        fig.savefig(base.with_suffix(".svg"), transparent=True, metadata={"Date": None})
    fig.savefig(base.with_suffix(".png"), facecolor="white")
    plt.close(fig)


def main():
    chain = Chain()
    check_posterior(chain)
    ordinary = chain.study(10, 5)
    short = chain.study(4, 4, short_only=True)
    weak_chain = Chain(magnitude=.55)
    weak = weak_chain.study(4, 4)
    DATA.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        grid = list(pool.map(evaluate_rates, baseline_rates()))
    best = {}
    for schedule, wake, sleep, risk in grid:
        if schedule not in best or risk < best[schedule][2]:
            best[schedule] = wake, sleep, risk
    model = classic_model()
    best_curves = {}
    for schedule, (wake, sleep, risk) in best.items():
        print(schedule, wake, sleep, risk)
        best_curves[schedule] = [model.loss(schedule[:n], wake, sleep) for n in range(len(schedule) + 1)]
    with (DATA / "curves.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("regime", "source", "step", "wake_rate", "sleep_rate", *METRICS))
        for regime, curves in [("all", ordinary), ("short_watch", short), ("weaker_start", weak)]:
            for name, curve in curves.items():
                for step, values in enumerate(curve):
                    writer.writerow((regime, name, step, "", "", *values))
        for schedule, wake, sleep, risk in grid:
            writer.writerow(("baseline_grid", schedule, len(schedule), wake, sleep, risk, *[""] * (len(METRICS) - 1)))
        for schedule, risk_curve in best_curves.items():
            for step, risk in enumerate(risk_curve):
                wake, sleep, _ = best[schedule]
                writer.writerow(("best_baseline", schedule, step, wake, sleep, risk, *[""] * (len(METRICS) - 1)))
    winner = min(("WSWS", "SWSW"), key=lambda schedule: best[schedule][2])
    figure(ordinary | {"Wake–sleep": np.array(best_curves[winner])[:, None]})
    for description, curves in [("All checkpoints", ordinary), ("All Watching examples short", short), ("Weaker start", weak)]:
        print(description)
        for name in ARMS:
            print(name, np.round(curves[name][4], 5))


if __name__ == "__main__":
    main()
