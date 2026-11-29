"""Independent Gaussian checks, paired world summaries, and learning curves for the intersection study."""
import argparse
import io
import itertools
from pathlib import Path
import zipfile

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

import constraint_intersection as ci


PRIMARY = (('teacher', 0), ('twin', 0), ('bounded', 0), ('reflected', 0),
           ('classic', 0), ('freeze_r', 2), ('freeze_w', 3))


def posterior_check(broken):
    rng = np.random.default_rng(901)
    world = ci.target_law(rng, 1, broken)
    cues = [ci.schedule(rng, 1, .5) for _ in range(7)]
    data = [ci.draw(world, cue, ci.noise(rng, 1))[:2] for cue in cues]
    estimate = ci.posterior(cues, data, broken)
    # Independent reference in (high, intercept) coordinates. Integrate the whole
    # observed vector by building its marginal covariance, then Gaussian-condition.
    means, logw = [], []
    for slopes in itertools.product(ci.SLOPES, repeat=2):
        a = np.array(slopes)
        mat = np.eye(2)-np.diag(a)@np.eye(2)[::-1]
        hh = ci.TAU**2*np.eye(2)
        hb = np.zeros_like(hh) if broken else hh@mat.T
        bb = mat@hh@mat.T+ci.OFFSET**2*np.eye(2)
        prior = np.block([[hh, hb], [hb.T, bb]])
        design, obs, variance = [], [], []
        for (j, s, deep), (d, mid) in zip(cues, data):
            t = ci.PROBE*(2*j[0]-1)
            design.extend([np.column_stack((np.zeros((2, 2)), np.eye(2))),
                           np.column_stack((deep[0]*np.eye(2), s[0]*np.eye(2)/2))])
            obs.extend([d[0]-t*a, mid[0]-s[0]*t*a/2])
            variance.extend([ci.DIFFERENCE]*2+[ci.VAR[int(deep[0])]]*2)
        design, obs = np.vstack(design), np.concatenate(obs)
        cov = design@prior@design.T+np.diag(variance)
        solved = np.linalg.solve(cov, obs)
        mu = prior@design.T@solved
        logw.append(-.5*(np.linalg.slogdet(cov)[1]+obs@solved))
        means.append(np.r_[mu[:2], ci.templates(a, mu[2:]).ravel()])
    prob = np.exp(logw-np.max(logw))
    result = prob@np.array(means)/prob.sum()
    np.testing.assert_allclose(np.r_[estimate.high.ravel(), estimate.c.ravel()], result, atol=2e-11, rtol=2e-11)


def audit():
    rng = np.random.default_rng(731)
    for hidden in (1/96, 1/3):
        ci.HIDDEN = hidden
        ci.VAR[1] = ci.LEFT+ci.SENSOR/2+hidden
        for broken in (True, False):
            posterior_check(broken)
        world = ci.target_law(rng, 1, False)
        other = ci.start(rng, 1, 0).w
        visible, root = 0., 0.
        for m, pm in ((0, 1-ci.DEEP), (1, ci.DEEP)):
            # Absolute observations and the true root. Columns are independent standard innovations.
            mixing = np.array([[1, 0, 0, 0, 0, 0],
                               [1, 0, 1, 0, 0, 0],
                               [1, 0, 0, 1, 0, 0],
                               [1, m*np.sqrt(hidden), 0, 0, np.sqrt(ci.SENSOR), 0],
                               [1, m*np.sqrt(hidden), 0, 0, 0, np.sqrt(ci.SENSOR)]])
            cov = np.kron(mixing@mixing.T, np.eye(2))
            cross = cov[np.ix_([2, 3, 6, 7], [4, 5, 8, 9])]
            assert np.linalg.matrix_rank(cross) == (4 if m else 2)
            for j, s in itertools.product((0, 1), (-1, 1)):
                delta = m*(world.high-other.high)[0]
                mean = np.r_[np.zeros(6), delta, delta+s*(world.c-other.c)[0, j]]
                joint = mean@np.linalg.solve(cov, mean)/2
                marginal = mean[2:]@np.linalg.solve(cov[2:, 2:], mean[2:])/2
                visible += pm*marginal/4
                root += pm*(joint-marginal)/4
        np.testing.assert_allclose(visible, ci.risks(other, world, ci.DEEP), rtol=1e-12)
        np.testing.assert_allclose(root, ci.risks(other, world, ci.DEEP, True), rtol=1e-12)
    raw = rng.normal(size=(128, 8))
    np.testing.assert_allclose(ci.decode(ci.encode(raw, rng.random((2, *raw.shape)))), raw, atol=1e-13)
    print('Full-observation and joint-root KL, short/long covariance ranks, both posterior calculations, and the sensory-code round trip passed.')


def load_run(source, name):
    if source.is_dir():
        with np.load(source/(name+'.npz')) as f:
            return dict(f)
    with zipfile.ZipFile(source) as archive, np.load(io.BytesIO(archive.read('runs/'+name+'.npz'))) as f:
        return dict(f)


def interval(samples, seed=190, multiplicity=1, resamples=16000):
    # A row is a world, a column is a contrast. Both private starts are already averaged.
    n = len(samples)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(resamples//100):
        idx = rng.integers(n, size=(100, n))
        boot.append(samples[idx].mean(axis=1))
    tail = .025/multiplicity
    return np.quantile(np.concatenate(boot), [tail, 1-tail], axis=0)


def summarize(data, horizon, contrasts):
    idx = list(data['marks']).index(horizon)
    o = data['own'][idx]
    for key in ('own', *(k for k, _ in contrasts)):
        v = data[key][idx]
        print(key, 'writer, root, Bayes writer excess, Bayes root excess, TV, median writer',
              np.r_[v.mean(axis=(0, 1))[[0, 1, 2, 3, 10]], np.median(v[..., 0])].round(5))
    values = np.stack([data[key][idx, ..., metric]-o[..., metric] for key, metric in contrasts], -1)
    paired = values.mean(axis=0)
    low, high = interval(paired, multiplicity=len(contrasts))
    for k, v, lo, hi, win in zip(contrasts, paired.mean(axis=0), low, high, (values>0).mean(axis=(0, 1))):
        print(k, 'gap CI win fraction', np.round((v, lo, hi, win), 5))
    fork = data['own'][0]
    print('own visible and root improvement fractions', (o[..., :2]<fork[..., :2]).mean((0, 1)).round(5))
    print('Watching initial and final, all metrics:', data['watch'].mean((1, 2))[[0, -1]].round(5))
    print('Bayesian point writer/root and locally estimated line intersection',
          [round(float(data[k].mean()), 5) for k in ('oracle_point', 'oracle_root', 'direct')])


def shade(ax, x, data, label, color, style='-'):
    v = data.mean(axis=1)
    mean = v.mean(axis=1)
    err = 1.96*v.std(axis=1, ddof=1)/np.sqrt(v.shape[1])
    ax.plot(x, mean, color=color, linestyle=style, label=label)
    ax.fill_between(x, mean-err, mean+err, color=color, alpha=.15)


def figure(source, study, budget, path):
    data = load_run(source, study)
    grid = load_run(source, budget)
    fig, axes = plt.subplots(2, 2, layout='constrained')
    upper, latent, frozen, allocation = axes.ravel()
    labels = (('own', 'Own', 'C0'), ('teacher', 'Teacher', 'C1'), ('twin', 'Twin', 'C2'),
              ('classic', 'Wake–sleep', 'C3'))
    p = data['marks']
    for key, label, color in labels:
        shade(upper, p, data[key][..., 0], label, color)
        shade(latent, p, data[key][..., 1], label, color)
    for key, metric, name, color, line in (('own', 2, 'Writer', 'C0', '-'), ('freeze_r', 2, 'Reader fixed', 'C0', '--'),
                                           ('own', 3, 'Reader', 'C4', '-'), ('freeze_w', 3, 'Writer fixed', 'C4', '--')):
        shade(frozen, p, data[key][..., metric], name, color, line)
    for ax, title in ((upper, 'Generation'), (latent, 'Hidden-root inference'), (frozen, 'Reciprocal freezes')):
        ax.set_title(title)
        ax.set_xscale('symlog', linthresh=32, base=2)
        ax.set_xticks([0, 32, 128, 512, 1024], ['0', '32', '128', '512', '1k'])
        ax.set_xlabel('Words after Watching')
        ax.set_ylim(bottom=0)
    upper.set_ylabel('Population KL')
    latent.set_ylabel('Conditional KL')
    frozen.set_ylabel('Excess Bayesian KL')
    upper.legend()
    frozen.legend()
    mean = grid['grid'][0].mean(axis=(2, 3))[..., 0]
    heat = allocation.imshow(mean, origin='lower', aspect='auto', norm=LogNorm(), cmap='viridis_r')
    allocation.set_xticks(np.arange(len(grid['totals'])), grid['totals'], rotation=35)
    allocation.set_yticks(np.arange(len(grid['fractions'])), [f'{f:g}' for f in grid['fractions']])
    allocation.set(xlabel='Total words', ylabel='Own fraction', title='Population KL by budget')
    fig.colorbar(heat, ax=allocation)
    svg = io.StringIO()
    with plt.rc_context({'svg.fonttype': 'none', 'svg.hashsalt': 'constraint-intersection'}):
        fig.savefig(svg, format='svg', transparent=True, metadata={'Date': None})
    path.with_suffix('.svg').write_text(''.join(line.rstrip()+'\n' for line in svg.getvalue().splitlines()))
    fig.savefig(path.with_suffix('.png'), dpi=160, facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('audit', 'summary', 'figure'))
    parser.add_argument('--source', type=Path)
    parser.add_argument('--study', default='root_scale')
    parser.add_argument('--budget', default='root_allocation')
    parser.add_argument('--horizon', type=int, default=512)
    parser.add_argument('--figure', type=Path)
    args = parser.parse_args()
    if args.action=='audit':
        audit()
    elif args.action=='summary':
        data = load_run(args.source, args.study)
        contrasts = PRIMARY + ((('classic_fast', 0),) if 'classic_fast' in data else ())
        summarize(data, args.horizon, contrasts)
    else:
        figure(args.source, args.study, args.budget, args.figure)
