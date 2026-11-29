"""Exact Practice updates for a Gaussian latent and the finite shared-orientation ring."""
import argparse
from dataclasses import replace
from io import StringIO
from math import erfc
from pathlib import Path

import numpy as np
from numpy.polynomial.hermite_e import hermegauss

from rotation_cover import BASES, VISIBLE, blend, project_law
from rotation_depth import RULE
from rotation_practice import PERIOD, Q, STEP, Network, kl, read, update, wrap
from rotation_study import Reference, metrics


def weighted_moments(distance, mean, variance, k, power):
    """Unnormalized moments of u under N(mean, variance) times (deep * shallow)^power."""
    precision = 1 / variance + power * (1 + k)
    center = (mean / variance + power * k * distance) / precision
    energy = (center - mean) ** 2 / variance + power * (center ** 2 + k * (center - distance) ** 2)
    mass = np.exp(-energy / 2) / np.sqrt(variance * precision)
    return mass, mass * center, mass * (center ** 2 + 1 / precision)


def population_gain(distance, multiplier, posterior_variance, k, rate):
    """Expected true-law KL reduction. Source mean minus reader is multiplier * (truth - reader)."""
    variance = 1 + multiplier ** 2 * posterior_variance
    mean = multiplier * distance
    _, first, second = weighted_moments(distance, mean, variance, k, 1)
    squared_step = weighted_moments(distance, mean, variance, k, 2)[2]
    return rate * (distance * first + multiplier * posterior_variance * second) / (2 * variance) - rate ** 2 * squared_step / 8


def preceding_word_drift(distance, mean):
    """Expected signed step at a fixed checkpoint with an independent preceding score, eta = 1."""
    distance, mean = np.broadcast_arrays(distance, mean)
    def normal_cdf(x):
        return np.vectorize(erfc, otypes=[float])(-x / np.sqrt(2)) / 2
    # After multiplying by deep activity, u has variance 1/2. Split at the kink in |u-D|.
    nodes, weights = np.polynomial.legendre.leggauss(64)
    lower, upper = mean / 2 - 10, mean / 2 + 10
    middle = np.clip(distance, lower, upper)
    def integrate(a, b):
        u = ((a + b)[..., None] + (b - a)[..., None] * nodes) / 2
        gap = (distance - mean)[..., None]
        radius = np.abs(u - distance[..., None])
        opens = normal_cdf(gap - radius) + normal_cdf(-gap - radius)
        return (b - a) * ((u * opens * np.exp(-(u - mean[..., None] / 2) ** 2)) @ weights) / (2 * np.sqrt(np.pi))
    return np.exp(-mean ** 2 / 4) * (integrate(lower, middle) + integrate(middle, upper)) / (2 * np.sqrt(2))


def two_steps(distance, k, rate, order):
    """Integrate both Own draws, updating the proposal distribution after the first."""
    noise, weight = hermegauss(order)
    weight = weight / np.sqrt(2 * np.pi)
    pair_weight = weight[:, None] * weight[None, :]
    def advance(reader, writer, proposal):
        residual = proposal - reader
        activity = np.exp(-(residual ** 2 + k * (proposal - distance) ** 2) / 2)
        inferred_offset = (proposal + reader) / 2
        return (reader + rate * activity * (inferred_offset - reader),
                writer + rate * activity * (inferred_offset - writer))
    first_reader, first_writer = advance(0., 0., noise[:, None])
    def risk(offset):
        return (pair_weight * (offset - distance) ** 2).sum() / 2
    reader, writer = advance(first_reader, first_writer, first_writer + noise[None, :])
    _, writer_control = advance(0., first_writer, first_writer + noise[None, :])
    reader_control, _ = advance(first_reader, 0., noise[None, :])
    return np.array([risk(reader), risk(writer), risk(writer_control), risk(reader_control)])


def mean_flow(distance, k, times):
    """Integrate the three exact mean drifts in time measured in learning-rate units."""
    def drift(state):
        shared, writer, reader = state
        def rates(r, w):
            mass, first, _ = weighted_moments(distance - r, w - r, 1., k, 1)
            return first / 2, first / 2 - (w - r) * mass
        return np.array([rates(shared, shared)[0], rates(0., writer)[1], rates(reader, 0.)[0]])
    state = np.zeros((len(times), 3))
    for i, dt in enumerate(np.diff(times)):
        x = state[i]
        a = drift(x)
        b = drift(x + dt * a / 2)
        c = drift(x + dt * b / 2)
        d = drift(x + dt * c)
        state[i + 1] = x + dt * (a + 2 * b + 2 * c + d) / 6
    return state


def ring_risks(phases, truth):
    """Population visible KL and conditional root KL on the long route."""
    risks = []
    for batch in np.array_split(phases, (len(phases) + 31) // 32):
        zeros = np.zeros_like(batch)
        low = np.ones_like(batch, dtype=complex)
        net = Network(low, low, batch, batch, zeros)
        px = blend(VISIBLE[1], zeros, batch)
        risks.append(metrics(net, (zeros, zeros), truth, truth, RULE, gx=px)[:, :2])
    return np.concatenate(risks)


def ring_steps():
    """Sum over every Practice observation and every test word/root at each fixed checkpoint."""
    deep = VISIBLE[1]
    truth = Reference.build(BASES[1][None], RULE.concentration)
    cue, anchor, difference = np.indices((PERIOD, Q, Q))
    rows = []
    for shift in range(1, Q // 2):
        # The offset avoids exact ties of the published strict comparator on this grid.
        distance = (shift + .25) * STEP
        phase = -distance
        source_centers = np.array([phase, 0., -phase])
        laws = blend(deep, np.zeros(3), source_centers)
        source_kl = kl(deep, laws)
        np.testing.assert_allclose(source_kl[0], source_kl[2], atol=1e-12)
        np.testing.assert_allclose(source_kl[1], 0., atol=1e-12)
        _, pair, branch, _ = read(0., phase, anchor, difference, cue, RULE.concentration)
        tangent = RULE.rate * (pair * np.exp(-1j * phase)).imag
        before = ring_risks(np.array([phase]), truth)[0]
        def gain_for_step(step):
            phases, inverse = np.unique(wrap(phase + step), return_inverse=True)
            return before - ring_risks(phases, truth)[inverse.reshape(cue.shape)]
        source_mass = project_law(laws)
        gates = ((np.cos(branch) > np.cos(phase)),
                 np.exp((RULE.concentration / 8) * (np.cos(branch) - 1)))
        gains = [np.einsum('scyd,cyda->sa', source_mass, gain_for_step(tangent * gate)) for gate in gates]
        # Integrate the preceding score explicitly. A rejected trial leaves both losses fixed.
        _, score_id = np.unique(np.cos(branch).ravel(), return_inverse=True)
        opened = gain_for_step(tangent)
        ranked = []
        for p in source_mass:
            score_mass = np.bincount(score_id, weights=p.ravel())
            lower = np.r_[0., score_mass.cumsum()[:-1]][score_id].reshape(cue.shape)
            ranked.append(np.einsum('cyd,cyda->a', p * lower, opened))
        gains.append(ranked)
        rows.append((distance, np.stack(gains)))
    return rows


def audit(distance, k, rate, posterior_variance):
    # Independent integration over the unknown teacher and over a proposed word.
    nodes, weights = hermegauss(96)
    weights = weights / np.sqrt(2 * np.pi)
    target = distance + np.sqrt(posterior_variance) * nodes[:, None]
    for multiplier in (0, 1, 2):
        trial = multiplier * target + nodes[None, :]
        delta = rate * trial * np.exp(-(trial ** 2 + k * (trial - distance) ** 2) / 2) / 2
        direct = weights @ (target * delta - delta ** 2 / 2) @ weights
        np.testing.assert_allclose(direct, population_gain(distance, multiplier, posterior_variance, k, rate), atol=1e-13)
    two = two_steps(distance, k, rate, 80)
    np.testing.assert_allclose(two, two_steps(distance, k, rate, 120), rtol=1e-12, atol=1e-12)
    assert two[2] > two[1] and two[3] > two[0]
    cdf = .5 * np.array([erfc(-x / np.sqrt(2)) for x in nodes])
    ranked_limit = weights @ (nodes * np.exp(-nodes ** 2 / 2) * cdf) / 2
    np.testing.assert_allclose(ranked_limit, 1 / (4 * np.sqrt(6 * np.pi)), atol=1e-13)
    np.testing.assert_allclose(preceding_word_drift(12., 0.), ranked_limit, atol=1e-13)
    # A joint response from three nonparallel cells recovers the multivariate drift.
    axes = np.array([[1., 0.], [.6, .8], [-.8, .6]])
    precision = np.array([.3, .5, .7])
    centers = np.array([.4, -.7, .1])
    reader = np.array([-.9, .2])
    errors = centers - axes @ reader
    matrix = 2 * np.eye(2) + (axes.T * precision) @ axes
    slope = axes.T @ (precision * errors)
    center = np.linalg.solve(matrix, slope)
    mass = np.exp(-(precision @ errors ** 2 - center @ slope) / 2) / np.sqrt(np.linalg.det(matrix))
    draws = np.stack(np.meshgrid(nodes, nodes, indexing="ij"), axis=-1)
    exponent = (draws ** 2).sum(axis=-1) + ((draws @ axes.T - errors) ** 2) @ precision
    direct = np.einsum('ij,ij,ijd->d', np.outer(weights, weights), np.exp(-exponent / 2), draws) / 2
    np.testing.assert_allclose(direct, mass * center / 2, atol=1e-13)
    rule = replace(RULE, verdict="previous_word")
    first = np.full(2, 4)
    zero = np.zeros(2, dtype=int)
    low = np.ones(2, dtype=complex)
    memory = np.ones(2)
    net = Network(low.copy(), low.copy(), -.3 * low.real, -.3 * low.real, low.copy(), memory)
    update(net, first, zero, zero, rule, deep=np.array([True, False]), cover=2)
    np.testing.assert_allclose(memory, [np.cos(4 * STEP), 1.])
    np.testing.assert_allclose(net.upper_r, -.3)
    score = update(net, zero, zero, zero, rule, deep=True, cover=2)
    np.testing.assert_array_equal(score, [1., 0.])
    np.testing.assert_allclose(memory, 1.)
    return two


def figure(path, smooth, ranked, classic, late, distance, k, rate, posterior_variance):
    import matplotlib.pyplot as plt
    from rotation_review import averaged, curve

    fig, axes = plt.subplots(3, 2, figsize=2 * np.array(plt.rcParams["figure.figsize"]), layout="constrained")
    (gain, writing), (comparison, reading), (freeze, baseline) = axes
    grid = np.linspace(0., 6., 301)
    for multiplier, label in enumerate(("Own", "Fresh teacher", "Equal-KL donor")):
        gain.plot(grid, population_gain(grid, multiplier, posterior_variance, k, rate), label=label)
    gain.axhline(0., color="0.65", ls=":")
    gain.set(title="One trial in the Gaussian model", xlabel="Initial deep error relative to Watching (noise SDs)",
             ylabel="One-step population KL gain (nats)")
    gain.legend()
    offsets = np.linspace(0., 9., 226)
    for mean, name, color in ((np.zeros_like(offsets), "Own", "C0"), (offsets, "Teacher", "C1")):
        comparison.plot(offsets, preceding_word_drift(offsets, mean), color=color, label=name + ", last word")
        moment = weighted_moments(offsets, mean, 1., k, 1)[1]
        comparison.plot(offsets, moment / 2, "--", color=color, label=name + ", absolute")
    comparison.set(title="Comparing successive shallow responses", xlabel="Initial deep error (noise SDs)",
                   ylabel="Expected signed update")
    comparison.legend()
    times = np.linspace(0., 240., 961)
    state = mean_flow(distance, k, times)
    np.testing.assert_allclose(state, mean_flow(distance, k, np.linspace(0., 240., 1921))[::2], atol=1e-7)
    limits = distance * np.array([1., k / (3 + 2 * k), k / (1 + k)])
    np.testing.assert_allclose(state[-1], limits, atol=3e-3)
    for i, label in enumerate(("Both plastic", "Writer, reader frozen", "Reader, writer frozen")):
        freeze.plot(times, (distance - state[:, i]) ** 2 / 2, label=label)
    freeze.set(title="Freezing one Gaussian circuit", xlabel="Practice time in the mean dynamics",
               ylabel="Excess Bayesian KL (nats)")
    freeze.legend(loc="center right")
    watch = int(ranked["watch_marks"][-1])
    steps = ranked["marks"] + watch
    for data, text, style in ((ranked, "last word", "-"), (smooth, "absolute", "--")):
        curve(writing, data["watch_marks"], averaged(data, "watching")[..., 0], "_nolegend_", "0.4", style)
        for arm, name, color in (("own", "Own", "C0"), ("teacher", "Teacher", "C1")):
            curve(writing, steps, averaged(data, arm)[..., 0], name + ", " + text, color, style)
    curve(reading, ranked["watch_marks"], averaged(ranked, "watching")[..., 2], "Watching", "0.4")
    for arm, name, color in (("own", "Own", "C0"), ("teacher", "Fresh teacher", "C1"), ("twin", "Practicing twin", "C2")):
        curve(reading, steps, averaged(ranked, arm)[..., 2], name, color)
    for ax, title, ylabel in ((writing, "Two shallow plasticity signals on the ring", "Population KL (nats per word)"),
                              (reading, "Hidden-root inference with the last-word comparison", "Teacher-root accuracy")):
        ax.axvline(watch, color="0.6", ls=":")
        ax.set(title=title, xlabel="Total strings", ylabel=ylabel, xscale="symlog", xlim=(0, steps[-1]))
        ax.set_xticks([0, watch, 32, 128, 512], ["0", str(watch), "32", "128", "512"])
        ax.legend()
    writing.set_yscale("log")
    for arm, label, color in (("own", "Own", "C0"), ("teacher", "Fresh teacher", "C1"),
                              ("classic_open", "Normalized classic wake", "C3")):
        curve(baseline, late["marks"], late[arm], label, color)
        baseline.plot(classic["marks"], classic[arm].mean(axis=(1, 2)), ls="none", marker="o", mfc="none", color=color)
    baseline.set(title="The stronger wake–sleep baseline on the ring", xlabel="Practice words after 256 watched",
                 ylabel="Population KL (nats per word)", yscale="log")
    baseline.legend()
    fig.savefig(path.with_suffix(".png"), facecolor="white")
    with plt.rc_context({"svg.fonttype": "none", "svg.hashsalt": "rotation-theory"}), StringIO() as svg:
        fig.savefig(svg, format="svg", transparent=True, metadata={"Date": None})
        lines = (line.rstrip() for line in svg.getvalue().splitlines())
        path.with_suffix(".svg").write_text("\n".join(lines) + "\n")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, help="directory containing the confirmed ring verdict and classic studies")
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    if args.figure and not args.results:
        parser.error("the combined figure requires --results")
    distance, k, rate, posterior_variance = 4., .25, 1., .25
    print("Drift crossover in sensory SDs:", np.sqrt(2 * (2 + k) / (1 - k) * np.log((1 + k) / k)))
    for multiplier, label in enumerate(("Own", "Fresh teacher", "Equal-KL donor")):
        print(label, "one-step population KL gain:", population_gain(distance, multiplier, posterior_variance, k, rate))
    twin = .5 * (population_gain(distance, 0, posterior_variance, k, rate) + population_gain(distance, 2, 0., k, rate))
    print("Independent two-start twin, one-step population KL gain:", twin)
    print("Two-step Bayesian excess KL (both R/W, writer with R frozen, reader with W frozen):",
          audit(distance, k, rate, posterior_variance))
    print("Ring long-route KL gains. Each source reports writer then root. Columns: Own, fresh teacher, equal-KL donor.")
    for distance_rad, gains in ring_steps():
        print(f"{distance_rad:.4f} rad, strict {gains[0].tolist()}, smooth {gains[1].tolist()}, ranked {gains[2].tolist()}")
    if args.results:
        from rotation_review import audit_saved, interval, report
        with (np.load(args.results / "smooth_verdict.npz") as smooth,
              np.load(args.results / "ranked_verdict.npz") as ranked,
              np.load(args.results / "ranked_classic.npz") as classic,
              np.load(args.results / "ranked_late.npz") as late):
            for data, verdict in ((smooth, "tuning"), (ranked, "previous_word")):
                assert data["verdict"] == verdict
                audit_saved(data)
                print(verdict)
                report(data, 512)
            for data in (classic, late):
                assert data["verdict"] == "previous_word"
                np.testing.assert_array_equal(data["own"][0], data["classic_open"][0])
                diff = (data["classic_open"][-1] - data["own"][-1]).mean(0)
                print("Classic minus Own at", data["marks"][-1], diff.mean(), interval(diff))
            if args.figure:
                figure(args.figure, smooth, ranked, classic, late, distance, k, rate, posterior_variance)
