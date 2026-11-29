"""Summarize the paired study and plot its curves from the saved archive or staging directory."""
import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from depth_channels import divergence, joint


def read_study(source, stem):
    if source.is_dir():
        return np.load(source / (stem+".npz"))
    with ZipFile(source) as archive:
        return np.load(BytesIO(archive.read("confirmed/"+stem+".npz")))


def pack(source, destination):
    studies=("main","prior","independent","upper_memory","budget","flat","diffuse","uncoupled",
             "association","association_prior","association_budget","association_flat",
             "association_diffuse","association_uncoupled","depth")
    experiments=Path(__file__).resolve().parent
    with ZipFile(destination,"w",compression=ZIP_DEFLATED,compresslevel=2) as archive:
        for stem in studies:
            archive.write(source/(stem+".npz"),"confirmed/"+stem+".npz")
        for prefix in ("pilot_","extended_","window_","rtest_","xtest_","ntest_","ttest_"):
            for path in sorted(source.glob(prefix+"*")):
                archive.write(path,"exploratory/"+path.name)
        for name in ("depth_channels.py","depth_channels_review.py","DEPTH_CHANNELS_PROTOCOL.md"):
            archive.write(experiments/name,"reproduce/"+name)
        archive.write(source/"summary.txt","summary.txt")


def at(data, arm, t, name):
    tick = list(data["marks"]).index(t)
    column = list(data["scores"]).index(name)
    return data[arm][tick,:,:,column].mean(0)


def intervals(values, level=.95):
    """Resample teacher worlds, retaining both starts and all arms in a world."""
    n = len(values)
    rng = np.random.default_rng(74118)
    samples = np.concatenate([values[rng.integers(n,size=(250,n))].mean(1) for _ in range(24)])
    return np.quantile(samples,[(1-level)/2,1-(1-level)/2],axis=0)


def summarize(source):
    for stem in ("association","association_prior","main","independent","association_diffuse","association_uncoupled"):
        d = read_study(source,stem)
        print(stem, "worlds",len(d["target"]), "signs agree",np.mean(d["target"].prod(1)>0))
        names = ["population_kl","accuracy","tv","bayes_kl","bayes_root_kl","teacher_pass","own_pass"]
        print("arm", *names)
        print("fork",*[f"{at(d,'own',0,m).mean():.4f}" for m in names])
        for arm in ("own","teacher","teacher_refresh","twin","better_twin","top_swap","bottom_swap","frozen_reader","frozen_writer",
                    "classic","classic_open","sleep","shifted","unjudged","open_teacher","open_own","cut_transfer"):
            if arm in d:
                print(arm,*[f"{at(d,arm,128,m).mean():.4f}" for m in names])
        comparisons = (("teacher","population_kl"),("twin","population_kl"),("frozen_reader","bayes_kl"),("frozen_writer","bayes_root_kl"))
        gaps = np.stack([at(d,a,128,m)-at(d,"own",128,m) for a,m in comparisons],1)
        ci = intervals(gaps,1-.05/len(comparisons))
        for (arm,metric),mean,lo,hi in zip(comparisons,gaps.mean(0),*ci):
            print("primary",arm,metric,f"{mean:.5f} [{lo:.5f}, {hi:.5f}]")
        if stem != "association":
            continue
        for t in (4,16,32,64,96,128,192,256):
            print("at",t,*(f"{at(d,a,t,'population_kl').mean():.4f}" for a in ("own","teacher","twin","classic","classic_open")))
        col=list(d["scores"]).index("population_kl")
        k=list(d["marks"]).index(128)
        own, start, teacher = d["own"][k,:,:,col],d["own"][0,:,:,col],d["teacher"][k,:,:,col]
        print("start counts",own.size,"gain vs fork",np.sum(own < start),"vs teacher",np.sum(own < teacher),
              "within .1 of fork",np.sum(np.abs(own-start)<.1),"median KL own/teacher",np.median(own),np.median(teacher))
        weights=d["watch_weights"]
        print("Watching MAE by depth, columns W0 W1 R0 R1",np.abs(weights-d["target"][:,[0,1,0,1]]).mean((1,2))[[0,-1]])
        print("watch curves KL / root acc",d["watched"].mean((1,2))[:,:3])
        print("correct association",np.mean(np.sign(d["association"])==np.sign(d["target"][:,1])))
        print("Bayes population KL/root KL",np.mean(d["bayes_population_kl"]),np.mean(d["bayes_population_root_kl"]))
        print("posterior mass of the true polarity",np.where(d["target"]>0,d["sign_probability"],1-d["sign_probability"]).mean(0))
        print("direct two moments KL/root KL/accuracy",d["moment_fit"].mean(0))
        print("mean twin fraction",d["twin_mix"][:128].mean(), "strict improvement in source bound",
              np.mean(d["twin_mix"][:128]*d["donor_kl"][:128,::-1]<d["donor_kl"][:128]-1e-12))
        px=joint(d["target"]).sum(1)
        for tick,t in enumerate(d["marks"][:-1]):
            writers=d["own"][tick,:,:,11:13]
            laws=np.stack([joint(w).sum(1) for w in writers])
            reference=divergence(px,laws)
            np.testing.assert_allclose(reference,d["donor_kl"][t],atol=1e-12)
            mix=d["twin_mix"][t,:,:,None]
            better=divergence(px,mix*laws[::-1]+(1-mix)*px)
            assert np.all(better <= reference+1e-12)
            if t in (0,128):
                print("proposal KL at",t,"Own / better foreign",reference.mean(),better.mean())
        for arm in ("better_twin","top_swap","bottom_swap","classic","classic_open","shifted","unjudged"):
            vals=at(d,arm,128,"population_kl")-at(d,"own",128,"population_kl")
            print("secondary",arm,vals.mean(),intervals(vals))
        print("early classic gap and CI")
        early=at(d,"classic",4,"population_kl")-at(d,"own",4,"population_kl")
        print(early.mean(),intervals(early))
        wrong = np.sign(weights[-1,:,:,3])!=np.sign(d["target"][:,1])
        for name,mask in (("wrong top sign",wrong),("right top sign",~wrong)):
            print(name,"share",mask.mean(),"fork pass on teacher/own", d["own"][0,:,:,9][mask].mean(),d["own"][0,:,:,10][mask].mean(),
                  "own vs teacher gain", (teacher-own)[mask].mean())
        flag = np.sign(d["association"])*weights[-1,:,:,3] < 0
        print("fork-sign allocation, post hoc",np.where(flag,own,teacher).mean())
    grid=read_study(source,"association_budget")
    print("budget",grid["totals"],grid["fractions"],grid["kl"].mean(2))
    half, all_teacher = grid["kl"][[2,0],list(grid["totals"]).index(100)]
    print("50+50 vs 100",half.mean(),all_teacher.mean(),intervals(all_teacher-half))
    d=read_study(source,"association_flat")
    k=list(d["marks"]).index(128)
    print("flat own/teacher",d["own"][k].mean(),d["teacher"][k].mean())
    depth = read_study(source,"depth")
    k=list(depth["marks"]).index(128)
    gaps={}
    for kind in ("shared","independent"):
        for low in ("plastic","fixed"):
            prefix=f"{kind}/{low}/"
            own=depth[prefix+"own"][k,:,:,0].mean(0)
            teacher=depth[prefix+"teacher"][k,:,:,0].mean(0)
            gaps[kind,low]=teacher-own
            print("matched depth",kind,low,own.mean(),teacher.mean(),intervals(teacher-own))
    effect=gaps["shared","plastic"]-gaps["independent","plastic"]
    print("paired source-by-depth interaction",effect.mean(),intervals(effect))


def plot(source, out):
    d = read_study(source,"association")
    budget = read_study(source,"association_budget")
    plt.rcParams.update({"svg.hashsalt":"depth-channels","svg.fonttype":"none"})
    fig,axes = plt.subplots(2,2,figsize=2*np.array(plt.rcParams["figure.figsize"]),layout="constrained")
    gen,writer,reader,grid=axes.ravel()
    watch=int(d["watch"])
    forks=d["marks"]
    def curve(ax, x, worlds, label, color, style="-"):
        mean=worlds.mean(-1)
        err=1.96*worlds.std(-1,ddof=1)/np.sqrt(worlds.shape[-1])
        line,=ax.plot(x,mean,style,label=label,color=color)
        ax.fill_between(x,mean-err,mean+err,color=line.get_color(),alpha=.14)
    def score(arm,metric):
        return d[arm][:,:,:,list(d["scores"]).index(metric)].mean(1)
    curve(gen,d["watch_times"],d["watched"][:,:,:,0].mean(1),"Watching","0.25")
    for key,label,color,style in (("own","Own","C0","-"),("teacher","Fresh teacher","C1","-"),("twin","Twin","C2","--"),
              ("classic","Classic wake–sleep","C3","-."),("classic_open","Unrestricted wake–sleep","0.4",":")):
        curve(gen,watch+forks,score(key,"population_kl"),label,color,style)
    gen.axvline(watch,color="0.6",linestyle=":")
    gen.set(xlabel="Total strings",ylabel="Population KL (nats / string)",title="Generation on the teacher population")
    gen.set_xscale("symlog",linthresh=8,base=2)
    gen.set_xlim(0,watch+forks[-1])
    gen.set_xticks([0,8,16,32,64,144,272],labels=["0","8","16","32","64","144","272"])
    gen.legend()
    for ax,control,metric,title,ylab,label in (
            (writer,"frozen_reader","bayes_kl","What does a learning reader give the writer?","Writer KL to Bayesian prediction (nats)","Reader frozen"),
            (reader,"frozen_writer","bayes_root_kl","What does a learning writer give the reader?","Root KL to Bayesian prediction (nats)","Writer frozen")):
        curve(ax,forks,score(control,metric),label,"C4","--")
        curve(ax,forks,score("own",metric),"Both learn","C0")
        ax.axvline(128,color="0.6",linestyle=":")
        ax.set(xlabel="Own strings after Watching",ylabel=ylab,title=title)
        ax.set_xscale("symlog",linthresh=8,base=2)
        ax.set_xlim(0,forks[-1])
        ax.set_xticks([0,8,16,32,64,128,256],labels=["0","8","16","32","64","128","256"])
        ax.legend()
    im=grid.imshow(budget["kl"].mean(2),origin="lower",aspect="auto",cmap="viridis_r")
    grid.set_xticks(np.arange(len(budget["totals"])),labels=budget["totals"])
    grid.set_yticks(np.arange(len(budget["fractions"])),labels=[f"{f:g}" for f in budget["fractions"]])
    grid.set(xlabel="Total strings",ylabel="Fraction used for terminal Own Practice",title="How to spend a fixed sample budget")
    fig.colorbar(im,ax=grid,label="Population KL (nats / string)")
    fig.savefig(out.with_suffix(".png"),dpi=plt.rcParams["figure.dpi"]*1.5,facecolor="white")
    svg=out.with_suffix(".svg")
    fig.savefig(svg,transparent=True,metadata={"Date":None})
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines())+"\n")


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source",type=Path)
    ap.add_argument("--figure",type=Path)
    ap.add_argument("--pack",type=Path,help="Package per-world results and reproduction code from the staging directory")
    args=ap.parse_args()
    summarize(args.source)
    if args.figure:
        plot(args.source,args.figure)
    if args.pack:
        pack(args.source,args.pack)
