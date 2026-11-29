"""Offline practice with one shared plastic channel per depth. See DEPTH_CHANNELS_PROTOCOL.md."""
import argparse
from dataclasses import dataclass
from itertools import product
from math import factorial
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm


K = 4
A0, A1, LIMIT = .80, .78, .96
RATE, THRESHOLD, PRIOR_TIE = .20, 3., .90
MARKS = (0, 1, 2, 4, 8, 16, 32, 64, 96, 128, 192, 256)
ARMS = ("own", "teacher", "teacher_refresh", "twin", "better_twin", "top_swap", "bottom_swap",
        "frozen_reader", "frozen_writer", "classic", "classic_open", "sleep",
        "shifted", "unjudged", "open_teacher", "open_own", "cut_transfer")
METRICS = ("population_kl", "root_kl", "accuracy", "tv", "bayes_kl", "bayes_root_kl",
           "ungated_root_kl", "ungated_accuracy", "shallow_accuracy", "teacher_pass", "own_pass",
           "writer0", "writer1", "reader0", "reader1")
SIGNS = np.array(list(product((-1., 1.), repeat=2)))
COUNTS = np.array([p for p in product(range(K+1), repeat=4) if sum(p) == K])
MULT = np.array([factorial(K) / np.prod([factorial(i) for i in c]) for c in COUNTS])
NC = len(COUNTS)
INDEX = np.full((K+1,)*3, -1)
INDEX[tuple(COUNTS[:, :3].T)] = np.arange(NC)


def spin(mean, uniform):
    return np.where(2*uniform-1 < mean, 1., -1.)


def randomness(rng, n):
    return rng.random((n, 2, K, 4))


def sample(weights, noise):
    """The independent fair share bit of each sensory parity cancels on rereading."""
    b, w = weights.T
    z = spin(0, noise[:, 0, 0, 0])
    upper = np.stack((np.full_like(w, A1), w), 1)
    h = z[:, None, None]*spin(upper[:, :, None], noise[..., 1])
    u = h*spin(A0, noise[..., 2])
    v = h*spin(b[:, None, None], noise[..., 3])
    return u, v, z, h


def class_index(u, v):
    symbol = 2*(u > 0) + (v > 0)
    index = INDEX[tuple((symbol == i).sum(-1) for i in range(3))]
    return index[:, 0]*NC + index[:, 1]


def joint(weights, shared_child=True):
    """p(z, two histograms); the class multiplicity cancels in all log ratios."""
    b, w = weights.T
    u, v = SIGNS.T
    base = 1 + (A0*b)[:, None]*u*v
    field = A0*u+b[:, None]*v
    both = []
    for z in (-1., 1.):
        def group(top):
            table = ((base+z*top*field)/4 if shared_child else
                     (1+z*top*A0*u)*(1+z*top*b[:,None]*v)/4)
            return np.exp(np.log(table) @ COUNTS.T)*MULT
        left, right = group(A1), group(w[:, None])
        both.append((left[:, :, None]*right[:, None, :]).reshape(len(b), -1)/2)
    return np.stack(both, 1)


def bayes(observed, watch, tie=PRIOR_TIE, extra_nodes=0):
    """Integrate each constant-density prior quadrant by polynomial-exact quadrature."""
    axes = [np.polynomial.legendre.leggauss(sites*(watch+1)//2+1+extra_nodes) for sites in (2*K, K)]
    # Splitting at zero also integrates posterior sign probabilities exactly.
    axes = [(np.r_[(x-1)/2, (x+1)/2], np.tile(w/2, 2)) for x, w in axes]
    points = LIMIT*np.stack(np.meshgrid(axes[0][0], axes[1][0], indexing="ij"), -1).reshape(-1, 2)
    same = points[:, 0]*points[:, 1] > 0
    prior = np.outer(axes[0][1], axes[1][1]).ravel()/4 * np.where(same, 2*tie, 2*(1-tie))
    law = joint(points)
    logpost = observed @ np.log(law.sum(1)).T + np.log(prior)
    post = np.exp(logpost-logpost.max(1, keepdims=True))
    post /= post.sum(1, keepdims=True)
    predictive = (post @ law.reshape(len(points), -1)).reshape(len(post), 2, -1)
    return predictive, post @ points, post @ (points > 0)


@dataclass
class Network:
    reader: np.ndarray
    writer: np.ndarray
    association: np.ndarray
    seen: int = 0

    def copy(self):
        return Network(self.reader.copy(), self.writer.copy(), self.association.copy(), self.seen)


def setup(seed, n, family, init_scale=1., coupled=True, prior_tie=PRIOR_TIE):
    rng = np.random.default_rng([seed, 0])
    magnitudes = rng.uniform(0, LIMIT, (n, 2)) if family == "prior" else rng.uniform(.76, .90, (n, 2))
    low_sign = spin(0, rng.random(n))
    p_tie = .5 if family == "independent" else prior_tie
    signs = np.stack((low_sign, low_sign*spin(2*p_tie-1, rng.random(n))), 1)
    nets = []
    for i in range(2):
        rng = np.random.default_rng([seed, i+1])
        top = init_scale*rng.uniform(-LIMIT, LIMIT, n)
        writer = np.column_stack((rng.normal(0, .03, n), top))
        private = top if coupled else init_scale*rng.uniform(-LIMIT, LIMIT, n)
        reader = np.column_stack((rng.normal(0, .03, n), private+rng.normal(0, .025, n)))
        nets.append(Network(reader.clip(-LIMIT, LIMIT), writer, np.zeros(n)))
    return magnitudes*signs, nets


def read(weights, u, v):
    b, r = weights.T
    lower = (A0*u+b[:, None, None]*v)/(1+(A0*b)[:, None, None]*u*v)
    field = np.arctanh(A1*lower[:, 0]).sum(1) + np.arctanh(r[:, None]*lower[:, 1]).sum(1)
    return lower, field


def update(net, u, v, *, mode="practice", threshold=THRESHOLD, rule="transfer", watching=False, previous=None):
    """A practice update sees only visible parities. Classic sleep has a separate entry point."""
    lower, field = read(net.reader, u, v)
    active = np.abs(field) >= threshold
    root = active*np.tanh(field)
    a, d = lower.mean(-1).T
    b, r = net.reader.T
    if rule == "association":
        if watching:
            net.association += a*d
        verdict = np.sign(net.association)*a*d
    else:
        verdict = b*a*d
    raw_verdict = verdict
    if mode == "shifted":
        verdict = previous
    elif mode == "unjudged":
        verdict = np.ones_like(r)
    elif mode == "cut_transfer":
        verdict = np.zeros_like(r)

    net.seen += 1
    eta0 = 1/(net.seen+2)
    if mode == "classic_wake":
        # Rao-Blackwellized wake using the reader's root and local conditional branch means.
        w_read = np.stack((np.full_like(r, A1), r), 1)[:, :, None]
        plus = (lower+w_read)/(1+w_read*lower)
        minus = (lower-w_read)/(1-w_read*lower)
        prob = (1+root[:, None, None])/2
        corr = (prob*plus-(1-prob)*minus)[:, 1].mean(1)
        low_corr = ((prob*plus+(1-prob)*minus)*v).mean((1, 2))
        net.writer[:, 0] += eta0*(low_corr-net.writer[:, 0])
        net.writer[:, 1] += RATE*active*(corr-net.writer[:, 1])
    else:
        # All equivalent synapses pool across their sites on this single incoming string.
        low_corr = (u*v).mean((1, 2))/A0
        deep_corr = root*d
        gain = RATE*active*verdict
        net.reader[:, 0] += eta0*(low_corr-b)
        net.writer[:, 0] += eta0*(low_corr-net.writer[:, 0])
        net.reader[:, 1] += np.maximum(gain, 0)*(deep_corr-r)
        net.writer[:, 1] += gain*deep_corr-np.abs(gain)*net.writer[:, 1]
    np.clip(net.reader, -LIMIT, LIMIT, out=net.reader)
    np.clip(net.writer, -LIMIT, LIMIT, out=net.writer)
    return raw_verdict


def sleep(net, word):
    """Supervised local delta rules on a classic sleep pass, using the states that wrote the word."""
    u, v, z, h = word
    b, r = net.reader.T
    lower, _ = read(net.reader, u, v)
    field = np.arctanh(A1)*h[:, 0].sum(1) + np.arctanh(r)*h[:, 1].sum(1)
    net.seen += 1
    net.reader[:, 0] = np.tanh(np.arctanh(b)+((h-lower)*v).mean((1, 2))/(net.seen+2))
    net.reader[:, 1] = np.tanh(np.arctanh(r)+RATE*(z-np.tanh(field))*h[:, 1].mean(1))
    np.clip(net.reader, -LIMIT, LIMIT, out=net.reader)


def divergence(p, q):
    return (p*np.log(p/q)).sum(-1)


def recognition(reference, posterior):
    px = reference.sum(1)
    loss = (reference*np.log((reference/px[:, None, :])/posterior)).sum((1, 2))
    accuracy = np.where(posterior[:, 1] > .5, reference[:, 1],
                        np.where(posterior[:, 1] < .5, reference[:, 0], px/2)).sum(1)
    return loss, accuracy


def metrics(net, target, truth, predictive):
    reader = joint(net.reader)
    raw = reader/reader.sum(1, keepdims=True)
    active = np.abs(np.log(reader[:, 1]/reader[:, 0])) >= 2*THRESHOLD
    posterior = np.where(active[:, None, :], raw, .5)
    px, gx, bx = truth.sum(1), joint(net.writer).sum(1), predictive.sum(1)
    root_kl, accuracy = recognition(truth, posterior)
    raw_kl, raw_accuracy = recognition(truth, raw)
    u, v = SIGNS.T
    lower_rate = A0*u+net.reader[:, :1]*v
    lower_joint_plus = (1+A0*u)*(1+target[:, :1]*v)/8
    lower_joint_minus = (1-A0*u)*(1-target[:, :1]*v)/8
    shallow_accuracy = np.where(lower_rate>0, lower_joint_plus,
                                np.where(lower_rate<0, lower_joint_minus, (lower_joint_plus+lower_joint_minus)/2)).sum(1)
    return np.stack((divergence(px,gx), root_kl, accuracy, np.abs(px-gx).sum(1)/2,
                     divergence(bx,gx), recognition(predictive,posterior)[0], raw_kl, raw_accuracy,
                     shallow_accuracy, (px*active).sum(1), (gx*active).sum(1), *net.writer.T, *net.reader.T), -1)


def study(seed, n, watch, family, arms, marks, rule="transfer", init_scale=1., coupled=True):
    tie = .5 if rule == "association" else PRIOR_TIE
    target, initials = setup(seed, n, family, init_scale, coupled, tie)
    truth = joint(target)
    nets = [net.copy() for net in initials]
    rng = np.random.default_rng([seed, 11])
    observed = np.zeros((n, NC**2), dtype=int)
    watch_times = sorted({0, watch} | {t for t in (1, 2, 4, 8, 16) if t <= watch})
    watched, watch_weights = [], []
    for t in range(watch+1):
        if t in watch_times:
            watched.append([metrics(net,target,truth,truth)[:, :4] for net in nets])
            watch_weights.append([np.column_stack((net.writer,net.reader)) for net in nets])
        if t < watch:
            u, v, _, _ = sample(target, randomness(rng,n))
            observed[np.arange(n), class_index(u,v)] += 1
            for net in nets:
                update(net,u,v,rule=rule,watching=True)
    predictive, mean, sign_prob = bayes(observed, watch, tie=tie)
    donors = [x.copy() for x in nets]
    writers, source_kl = [], []
    donor_rng = [np.random.default_rng([seed, 21+i]) for i in range(2)]
    for _ in range(max(marks)):
        writers.append([d.writer.copy() for d in donors])
        if "better_twin" in arms:
            source_kl.append([divergence(truth.sum(1),joint(d.writer).sum(1)) for d in donors])
        for d, g in zip(donors, donor_rng):
            u,v,_,_ = sample(d.writer, randomness(g,n))
            update(d,u,v,rule=rule)
    result = dict(target=target, marks=marks, watch=watch, watch_times=watch_times, watched=watched,
                  watch_weights=watch_weights, association=[net.association for net in nets], prior_tie=tie,
                  posterior_mean=mean, sign_probability=sign_prob, scores=METRICS, observed=observed,
                  bayes_population_kl=divergence(truth.sum(1),predictive.sum(1)),
                  bayes_population_root_kl=recognition(truth,predictive/predictive.sum(1,keepdims=True))[0],
                  family=family, seed=seed, rule=rule, init_scale=init_scale, coupled=coupled)
    signed_u = COUNTS @ SIGNS[:,0] / K
    within = COUNTS @ SIGNS.prod(1) / K
    moment0 = ((within[:,None]+within[None,:])/2).ravel()
    moment1 = np.outer(signed_u,signed_u).ravel()
    direct = (observed @ np.stack((moment0/A0,moment1/(A0**2*A1)),1)/(watch+2)).clip(-LIMIT,LIMIT)
    direct_joint = joint(direct)
    direct_post = direct_joint/direct_joint.sum(1,keepdims=True)
    result["moment_fit"] = np.stack((divergence(truth.sum(1),direct_joint.sum(1)),*recognition(truth,direct_post)),1)
    if source_kl:
        source_kl = np.array(source_kl)
        result["twin_mix"] = np.minimum(1., source_kl/source_kl[:, ::-1])
        result["donor_kl"] = source_kl
    for arm in tqdm(arms, desc="continuations"):
        pair = [x.copy() for x in nets]
        trial_rng = [np.random.default_rng([seed, 21+i]) for i in range(2)]
        mix_rng = [np.random.default_rng([seed, 31+i]) for i in range(2)]
        previous = np.zeros((2,n))
        curve = []
        for t in range(max(marks)+1):
            if t in marks:
                curve.append([metrics(x,target,truth,predictive) for x in pair])
            if t == max(marks):
                break
            noise = [randomness(g,n) for g in trial_rng]
            for i, learner in enumerate(pair):
                j = 1-i
                mode, threshold, watching = arm, THRESHOLD, False
                if (arm in ("classic","classic_open") and t%2) or arm == "sleep":
                    sleep(learner, sample(learner.writer,noise[i]))
                    continue
                if arm in ("teacher","teacher_refresh","open_teacher","classic","classic_open"):
                    u,v,_,_ = sample(target,noise[i])
                    watching = arm == "teacher_refresh"
                    if arm in ("classic","classic_open"):
                        mode = "classic_wake"
                elif arm in ("twin","better_twin"):
                    w = writers[t][j]
                    if arm == "better_twin":
                        keep = mix_rng[i].random(n) < result["twin_mix"][t,i]
                        w = np.where(keep[:, None],w,target)
                    u,v,_,_ = sample(w,noise[j])
                elif arm in ("top_swap","bottom_swap"):
                    top, bottom = (j,i) if arm == "top_swap" else (i,j)
                    w = np.column_stack((writers[t][bottom][:,0],writers[t][top][:,1]))
                    u,v,_,_ = sample(w,noise[i])
                else:
                    if arm == "own":
                        np.testing.assert_array_equal(learner.writer,writers[t][i])
                    u,v,_,_ = sample(learner.writer,noise[i])
                if arm in ("open_teacher","open_own","classic_open"):
                    threshold = 0.
                previous[i] = update(learner,u,v,mode=mode,threshold=threshold,rule=rule,
                                     watching=watching,previous=previous[i])
                # Identical forward passes and update calculations in both freeze controls.
                if arm == "frozen_writer":
                    learner.writer[:] = nets[i].writer
                if arm == "frozen_reader":
                    learner.reader[:] = nets[i].reader
        result[arm] = np.array(curve)
    return result


def budgets(seed, n, rule):
    totals = np.array([8,16,32,48,64,96,100,128,192])
    fractions = np.linspace(0,1,5)
    target, nets = setup(seed,n,"independent" if rule == "association" else "structured")
    initial = nets[0]
    px = joint(target).sum(1)
    prefixes = {int(round(p*(1-f))) for p in totals for f in fractions}
    checkpoints = {}
    rng = np.random.default_rng([seed,11])
    for t in range(max(prefixes)+1):
        if t in prefixes:
            checkpoints[t] = initial.copy()
        if t < max(prefixes):
            u,v,_,_ = sample(target, randomness(rng,n))
            update(initial,u,v,rule=rule,watching=True)
    curves = np.empty((len(fractions), len(totals), n))
    for fi, frac in enumerate(tqdm(fractions,desc="terminal own fraction")):
        for pi, total in enumerate(totals):
            watch = int(round(total*(1-frac)))
            net = checkpoints[watch].copy()
            rng = np.random.default_rng([seed,21])
            for _ in range(total-watch):
                u,v,_,_ = sample(net.writer,randomness(rng,n))
                update(net,u,v,rule=rule)
            curves[fi,pi] = divergence(px,joint(net.writer).sum(1))
    return dict(totals=totals,fractions=fractions,kl=curves,seed=seed,rule=rule)


def flat(seed, n, watch, marks):
    """Expose h and give a flat learner a separate Hebbian memory of cross-branch agreement."""
    target, pair = setup(seed,n,"structured")
    sign_counts = np.arange(K+1)
    mult = np.array([factorial(K)/(factorial(c)*factorial(K-c)) for c in sign_counts])
    def law(w):
        def group(x):
            p = (1+x[:,None])/2
            return mult*p**sign_counts*(1-p)**(K-sign_counts)
        conditional = group(np.full_like(w,A1))[:,:,None]*group(w)[:,None,:]
        return ((conditional+conditional[:,::-1,::-1])/2).reshape(n,-1)
    def step(net,h,learn):
        a,d = h.mean(-1).T
        if learn:
            net.association += a*d
        field = K*(np.arctanh(A1)*a+np.arctanh(net.reader[:,1])*d)
        active = np.abs(field)>=THRESHOLD
        gain = RATE*active*np.sign(net.association)*a*d
        corr = np.tanh(field)*d
        net.reader[:,1] += np.maximum(gain,0)*(corr-net.reader[:,1])
        net.writer[:,1] += gain*corr-np.abs(gain)*net.writer[:,1]
        np.clip(net.reader,-LIMIT,LIMIT,out=net.reader)
        np.clip(net.writer,-LIMIT,LIMIT,out=net.writer)
    px = law(target[:,1])
    net = pair[0]
    rng = np.random.default_rng([seed,11])
    for _ in range(watch):
        step(net,sample(target,randomness(rng,n))[3],True)
    result = dict(seed=seed, marks=marks, watch=watch)
    for arm in ("own","teacher"):
        learner, curve = net.copy(), []
        rng = np.random.default_rng([seed,21])
        for t in range(max(marks)+1):
            if t in marks:
                curve.append(divergence(px,law(learner.writer[:,1])))
            if t < max(marks):
                source = learner.writer if arm == "own" else target
                step(learner,sample(source,randomness(rng,n))[3],arm=="teacher")
        result[arm] = curve
    return result


def depth_comparison(seed, n, watch, marks):
    target, nets = setup(seed,n,"independent")
    truth = joint(target)
    px = truth.sum(1)
    rng = np.random.default_rng([seed,11])
    for _ in range(watch):
        u,v,_,_ = sample(target,randomness(rng,n))
        for net in nets:
            update(net,u,v,rule="association",watching=True)
    result = dict(seed=seed, marks=marks, watch=watch, target=target)
    for shared, frozen, source in tqdm(list(product((True,False),(False,True),("own","teacher"))),desc="matched depth controls"):
        readers = [x.copy() for x in nets]
        streams = [np.random.default_rng([seed,21+i]) for i in range(2)]
        curve = []
        for t in range(max(marks)+1):
            if t in marks:
                scores=[]
                for net in readers:
                    g=joint(net.writer,shared_child=shared).sum(1)
                    scores.append(np.stack((divergence(px,g),*net.writer.T),1))
                curve.append(scores)
            if t == max(marks):
                break
            for i,net in enumerate(readers):
                noise=randomness(streams[i],n)
                if source=="own" and not shared:
                    b,w=net.writer.T
                    z=spin(0,noise[:,0,0,0])[:,None,None]
                    top=np.stack((np.full_like(w,A1),w),1)[:,:,None]
                    u=z*spin(A0*top,noise[...,2])
                    v=z*spin(b[:,None,None]*top,noise[...,3])
                else:
                    u,v,_,_=sample(net.writer if source=="own" else target,noise)
                update(net,u,v,rule="association")
                if frozen:
                    net.writer[:,0]=nets[i].writer[:,0]
                    net.reader[:,0]=nets[i].reader[:,0]
        key="/".join(("shared" if shared else "independent","fixed" if frozen else "plastic",source))
        result[key]=np.array(curve)
    return result


def audit():
    rng = np.random.default_rng(964)
    weights = np.array([[.73,-.61],[-.42,.81],[.17,.35]])
    prob = joint(weights)
    np.testing.assert_allclose(prob.sum((1,2)),1,atol=1e-13)
    observed = np.zeros((len(weights),NC**2))
    for _ in range(4):
        u,v,_,_ = sample(weights,randomness(rng,len(weights)))
        idx = class_index(u,v)
        observed[np.arange(len(weights)),idx] += 1
        lower, f = read(weights,u,v)
        ref = prob[np.arange(len(weights)),:,idx]
        np.testing.assert_allclose(np.tanh(f),(ref[:,1]-ref[:,0])/ref.sum(1),atol=1e-13)
        # Enumerate all hidden-branch assignments for this *ordered* visible word.
        h = 2*((np.arange(2**(2*K))[:,None] >> np.arange(2*K))%2)-1
        for i,(b,w) in enumerate(weights):
            site = (1+A0*u[i].ravel()*h)*(1+b*v[i].ravel()*h)/4
            channels = np.repeat((A1,w),K)
            by_root = [(.5*np.prod(site*(1+z*channels*h)/2,axis=1)).sum() for z in (-1,1)]
            k,l = divmod(idx[i],NC)
            np.testing.assert_allclose(by_root,ref[i]/(MULT[k]*MULT[l]),rtol=1e-12)
    p,m,s = bayes(observed,4)
    more = bayes(observed,4,extra_nodes=5)
    for a,b in zip((p,m,s),more):
        np.testing.assert_allclose(a,b,atol=2e-13)
    independent = bayes(observed,4,tie=.5)
    for a,b in zip(independent,bayes(observed,4,tie=.5,extra_nodes=5)):
        np.testing.assert_allclose(a,b,atol=2e-13)
    _, pair = setup(30,3,"independent")
    original, permuted = pair[0], pair[0].copy()
    update(original,u,v,rule="association",watching=True)
    update(permuted,u[:,:,::-1],v[:,:,::-1],rule="association",watching=True)
    for a,b in zip((original.reader,original.writer,original.association),
                   (permuted.reader,permuted.writer,permuted.association)):
        np.testing.assert_allclose(a,b,atol=1e-14)
    latent = 2*((np.arange(2**(2*K))[:,None] >> np.arange(2*K))%2)-1
    channels = np.repeat((A1,weights[0,1]),K)
    ph = sum(np.prod((1+z*latent*channels)/2,axis=1)/2 for z in (-1,1))
    def view(channel):
        return np.prod((1+channel*latent[:,None]*latent[None,:])/2,axis=-1)
    cross = (view(A0)*ph) @ view(weights[0,0]).T
    assert np.linalg.matrix_rank(cross)==2**(2*K)
    np.testing.assert_allclose(cross.sum(),1)
    flat_law=joint(weights,shared_child=False)
    np.testing.assert_allclose(flat_law.sum((1,2)),1.,atol=1e-13)
    for col in range(2):
        single=(COUNTS @ SIGNS[:,col])/K
        for statistic in (np.broadcast_to(single[:,None],(NC,NC)),np.broadcast_to(single[None,:],(NC,NC))):
            np.testing.assert_allclose(flat_law @ statistic.ravel(),prob @ statistic.ravel(),atol=1e-13)
    print("Hidden-state enumeration, visible normalization, root posterior, polynomial quadrature, and view rank passed.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("suite",choices=("study","budget","flat","depth","audit"))
    ap.add_argument("--seed",type=int,default=291721)
    ap.add_argument("--worlds",type=int,default=768)
    ap.add_argument("--watch",type=int,default=16)
    ap.add_argument("--family",choices=("structured","prior","independent"),default="independent")
    ap.add_argument("--rule",choices=("transfer","association"),default="association")
    ap.add_argument("--arms",choices=ARMS,nargs="+",default=ARMS)
    ap.add_argument("--marks",type=int,nargs="+",default=MARKS)
    ap.add_argument("--init-scale",type=float,default=1.)
    ap.add_argument("--uncoupled",action="store_true")
    ap.add_argument("--out",type=Path)
    args = ap.parse_args()
    if args.suite == "audit":
        audit()
        return
    if args.out is None:
        ap.error("supply --out with the destination .npz file")
    if args.suite == "study":
        result = study(args.seed,args.worlds,args.watch,args.family,args.arms,args.marks,args.rule,args.init_scale,not args.uncoupled)
    elif args.suite == "budget":
        result = budgets(args.seed,args.worlds,args.rule)
    elif args.suite == "depth":
        result = depth_comparison(args.seed,args.worlds,args.watch,args.marks)
    else:
        result = flat(args.seed,args.worlds,args.watch,args.marks)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.out,**result)


if __name__ == "__main__":
    main()
