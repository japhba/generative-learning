"""Summarize paired worlds and draw learning curves from the archived NPZ files."""
import argparse
import io
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load(location, stem):
    if location.is_dir():
        return np.load(location / (stem+".npz"))
    with zipfile.ZipFile(location) as archive:
        return np.load(io.BytesIO(archive.read("confirmed/"+stem+".npz")))


def averaged(data, name):
    a = data[name]
    if "deep_probability" in data and name not in ("source", "grid"):
        p = float(data["deep_probability"])
        return (1-p)*a[..., 0, :]+p*a[..., 1, :]
    return a


def interval(worlds, comparisons=1):
    rng = np.random.default_rng(432029)
    estimates = [worlds[rng.integers(len(worlds), size=(500, len(worlds)))].mean(1) for _ in range(40)]
    tail = .025/comparisons
    return np.quantile(np.concatenate(estimates), [tail, 1-tail])


def report(data, endpoint):
    t = list(data["marks"]).index(endpoint)
    own = averaged(data, "own")
    controls = [("teacher", 0), ("twin", 0), ("frozen_reader", 4), ("frozen_writer", 5)]
    for name, m in controls:
        if name in data:
            delta = (averaged(data, name)[t, ..., m]-own[t, ..., m]).mean(0)
            print(name, data["metrics"][m], np.round([delta.mean(), *interval(delta, 4)], 4))
    print("Watching", np.round(own[0].mean((0, 1))[:6], 4))
    for name in ("own", "teacher", "twin", "bounded", "frozen_reader", "frozen_writer", "classic",
                 "classic_open", "open_teacher", "open_own", "unjudged", "delayed", "protected_own",
                 "protected_teacher", "protected_twin"):
        if name in data:
            scores = averaged(data, name)[t]
            print(name, np.round(scores.mean((0, 1))[:6], 4), "median KL", round(np.median(scores[..., 0]), 4))
    print("Own wins", (own[t, ..., 0] < averaged(data, "teacher")[t, ..., 0]).mean(),
          "improves", (own[t, ..., 0] < own[0, ..., 0]).mean())
    if "protected_own" in data:
        unseen = ~data["flags"].any(axis=1)
        for name in ("protected_own", "protected_teacher", "protected_twin"):
            z = averaged(data, name)[t]
            print(name, "unvisited", unseen.sum(), np.round(z[:, unseen].mean((0, 1))[:6], 4))
        pworld = averaged(data, "protected_own")[t, ..., 0].mean(0)
        for name in ("own", "protected_teacher", "protected_twin"):
            ref = own[0, ..., 0].mean(0) if name == "own" else averaged(data, name)[t, ..., 0].mean(0)
            print("protected contrast", name, np.round([np.mean(ref-pworld), *interval(ref-pworld)], 4))
    if "source" in data and data["source"].size:
        s = data["source"][:endpoint]
        print("source KL own, foreign, twin fraction", s.mean((0, 1, 2)), "maximum bound violation", (s[..., 1]-s[..., 0]).max())
    if "oracle" in data:
        print("Bayes to teacher", averaged(data, "oracle").mean(0), "direct fit", averaged(data, "direct").mean(0)[:6])


def audit_saved(data):
    own = data["own"]
    assert np.isfinite(own).all() and np.min(own[..., :2]) >= -1e-10
    for arm in ("teacher", "twin", "bounded", "frozen_reader", "frozen_writer"):
        np.testing.assert_allclose(own[0], data[arm][0], atol=1e-13)
    for arm, fixed in (("frozen_writer", (0, 4)), ("frozen_reader", (1, 2, 5))):
        for m in fixed:
            x = data[arm][..., m]
            np.testing.assert_allclose(x, np.broadcast_to(x[0], x.shape), atol=1e-13)
    seen = data["flags"].any(axis=1)
    for arm in ("protected_own", "protected_teacher", "protected_twin"):
        x = data[arm]
        short = x[..., 0, :6]
        np.testing.assert_allclose(short, np.broadcast_to(short[0], short.shape), atol=1e-13)
        visited = x[:, :, seen, 1, :6]
        np.testing.assert_allclose(visited, np.broadcast_to(visited[0], visited.shape), atol=1e-13)
    source = data["source"]
    assert np.all(source[..., 1] <= source[..., 0]+1e-10)


def curve(ax, x, runs, label, color, style="-"):
    worlds = runs.mean(axis=1)
    mean = worlds.mean(axis=1)
    half = 1.96*worlds.std(axis=1, ddof=1)/np.sqrt(worlds.shape[1])
    ax.fill_between(x, mean-half, mean+half, color=color, alpha=.15)
    ax.plot(x, mean, style, label=label, color=color)


def figure(main, budget, dest):
    # All text, line and marker sizes inherit the Matplotlib defaults.
    fig, axes = plt.subplots(2, 3, figsize=np.array(plt.rcParams["figure.figsize"])*2, layout="constrained")
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    watch = main["flags"].shape[1]
    step = main["marks"]+watch
    observed = averaged(main, "watching")
    for ax, metric, label in ((axes[0, 0], 0, "Population KL (nats / word)"),
                              (axes[0, 1], 2, "Teacher-root accuracy")):
        curve(ax, np.arange(watch+1), observed[..., metric], "Watching", "0.4")
        for i, (a, text) in enumerate((("own", "Own"), ("teacher", "Fresh teacher"), ("twin", "Twin"))):
            curve(ax, step, averaged(main, a)[..., metric], text, colors[i])
        ax.axvline(watch, color="0.6", linestyle=":")
        ax.set(xscale="symlog", xlim=(0, step[-1]), xlabel="Total strings", ylabel=label)
        if metric == 0:
            ax.set_yscale("log")
        ax.set_xticks([0, 6, 32, 128, 512], ["0", "6", "32", "128", "512"])
        ax.legend()
    ax = axes[0, 2]
    for arm, metric, label, color, style in (
            ("own", 4, "Writer", colors[0], "-"), ("frozen_reader", 4, "Writer, reader frozen", colors[0], "--"),
            ("own", 5, "Reader", colors[3], "-"), ("frozen_writer", 5, "Reader, writer frozen", colors[3], "--")):
        curve(ax, main["marks"], averaged(main, arm)[..., metric], label, color, style)
    ax.set(xlabel="Strings after Watching", ylabel="KL from Bayesian prediction (nats)")
    ax.legend()
    ax = axes[1, 0]
    for i, (a, label) in enumerate((("protected_own", "Own"), ("protected_teacher", "Fresh teacher"),
                                    ("protected_twin", "Twin"))):
        loss = averaged(main, a)[..., 0]
        curve(ax, main["marks"], loss[0]-loss, label, colors[i])
    ax.set(xlabel="Strings after Watching", ylabel="KL reduction from fork (nats)", title="Watched routes fixed")
    ax.legend()
    ax = axes[1, 1]
    z = budget["grid"].mean(-1).T
    im = ax.pcolormesh(np.log2(budget["totals"]), budget["fractions"], z, shading="nearest", norm="log", cmap="viridis_r")
    ax.set_xticks(np.log2(budget["totals"][::2]), budget["totals"][::2])
    ax.set_yticks([0, .25, .5, .75, 1])
    ax.set(xlabel="Total strings", ylabel="Fraction spent on Own")
    fig.colorbar(im, ax=ax, label="Population KL (nats)")
    ax = axes[1, 2]
    m = list(main["metrics"]).index("projected_kl")
    for arm, label, color, style in (("own", "Tree, own", colors[0], "-"),
                                     ("teacher", "Tree, teacher", colors[1], "-"),
                                     ("flat_own", "Flat, own", colors[0], "--"),
                                     ("flat_teacher", "Flat, teacher", colors[1], "--")):
        curve(ax, main["marks"], averaged(main, arm)[..., m], label, color, style)
    ax.set(xlabel="Strings after Watching", ylabel="Projected population KL (nats)", title="Shared hidden orientation")
    ax.legend()
    fig.savefig(dest.with_suffix(".png"), facecolor="white")
    fig.savefig(dest.with_suffix(".svg"), transparent=True)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("location", type=Path)
    p.add_argument("--figure", type=Path)
    a = p.parse_args()
    with load(a.location, "cover") as main, load(a.location, "cover_budget") as budget:
        audit_saved(main)
        report(main, 512)
        t = list(main["marks"]).index(512)
        for name in ("own", "teacher", "flat_own", "flat_teacher"):
            scores = averaged(main, name)[t].mean((0, 1))
            print("full and projected KL", name, scores[[0, -1]])
        print("100-string allocation grid", budget["fractions"], budget["grid"][list(budget["totals"]).index(100)].mean(-1))
        if a.figure:
            figure(main, budget, a.figure)
    for name, mark in (("depth", 512), ("confirmation", 128), ("diffuse", 1024), ("calibrated", 1024)):
        with load(a.location, name) as data:
            print(name)
            report(data, mark)
    with load(a.location, "cover_classic") as data:
        own, baseline = data["own"][-1], data["classic_open"][-1]
        print("Independent normalized-wake replication", own.mean(), baseline.mean(),
              interval((baseline-own).mean(0)))
