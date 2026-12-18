"""Reproduce the report figures from the processed data with Matplotlib."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from Bio.PDB import PDBParser

HERE = Path(__file__).resolve().parent
COLORS = ["#2474B5", "#D97706", "#008C70", "#8952B5", "#D04463"]
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "legend.fontsize": 8, "legend.frameon": False, "pdf.fonttype": 42,
                     "axes.spines.right": False, "axes.spines.top": False})


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def save(fig, output, name):
    for extension in ("pdf", "png"):
        fig.savefig(output / (name + "." + extension), dpi=300, bbox_inches="tight", pad_inches=.04)
    plt.close(fig)


def template_map(pdb, output):
    """Show actual template distances in case 49. The two off-diagonal blocks are omitted."""
    model = PDBParser(QUIET=True).get_structure("9GNQ", pdb)[0]
    chains = [np.array([r["CA"].coord for r in model[k] if r.id[0] == " " and "CA" in r])
              for k in ("B", "A")]
    xyz = np.vstack(chains)
    distances = np.linalg.norm(xyz[:, None] - xyz[None, :], axis=-1)
    split = len(chains[0])
    groups = np.arange(len(xyz)) >= split
    hidden = np.ma.masked_where(groups[:, None] != groups[None, :], distances)
    labels = ["β-tubulin", "α-tubulin"]
    centers = [(split-1)/2, (split+len(xyz)-1)/2]
    fig, axes = plt.subplots(1, 2, figsize=(5.85, 2.3), layout="constrained")
    for ax, matrix, title in zip(axes, (distances, hidden), ("A. Shared group", "B. Separate groups")):
        im = ax.imshow(matrix, cmap="viridis_r", interpolation="nearest", vmin=0, vmax=distances.max())
        ax.set_xticks(centers, labels)
        ax.set_yticks(centers, labels, rotation=90, va="center")
        ax.set_title(title)
        ax.axhline(split-.5, color="black", lw=.5)
        ax.axvline(split-.5, color="black", lw=.5)
        ax.spines[["top","right"]].set_visible(True)
        ax.tick_params(length=0)
    fig.colorbar(im, ax=axes, label="Cα distance (Å)", shrink=.93)
    save(fig, output, "overview")


def geometry(results, output):
    baseline = [r for r in read(results/"baseline.csv") if r["case"] == "All"]
    pairs = [r for r in read(results/"paired.csv")
             if r["subset"] == "all" and r["cutoff_A"] == "8" and r["case"] != "All"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.4, 2.43), layout="constrained", sharey=True)
    cuts = ("6", "8", "10")
    for offset, method in zip((-.19, .19), ("Genie 3", "Proteina-Complexa")):
        rates = {r["cutoff_A"]:float(r["both_pct"]) for r in baseline if r["method"] == method}
        left.bar(np.arange(3)+offset, [rates[c] for c in cuts], .38, label=method)
    left.set_xticks(range(3), cuts)
    left.set(title="A. Generated complexes", xlabel="Cα cutoff (Å)", ylabel="Dual contact (%)")
    for offset, field, name in [(-.19,"before_both","Generated"), (.19,"after_both","Refolded")]:
        rates = [100*int(r[field])/int(r["n"]) for r in pairs]
        right.bar(np.arange(len(pairs))+offset, rates, .38, label=name, color="C0" if offset<0 else "C2")
    right.set_xticks(range(len(pairs)), [r["case"][:2] for r in pairs])
    right.set(title="B. Paired Genie 3 designs at 8 Å", xlabel="Benchmark case")
    for ax in (left,right):
        ax.set(ylim=(0,105), yticks=np.arange(0,101,20))
        ax.legend(loc="upper center", bbox_to_anchor=(.5,-.29), ncol=2, handlelength=1.15,
                  columnspacing=1.0, handletextpad=.5, borderaxespad=0)
    save(fig, output, "geometry")


def case_boxes(ax, rows, key, full_names=False):
    """Horizontal boxplots and the individual observations, as in the original meeting plots."""
    rng = np.random.default_rng(42)
    labels = []
    for i, case in enumerate(sorted({r["case"] for r in rows})):
        values = [float(r[key]) for r in rows if r["case"] == case]
        color = COLORS[i]
        labels.append(case if full_names else case[:2])
        ax.boxplot(values, positions=[i], orientation="horizontal", widths=.56,
                   manage_ticks=False, patch_artist=True, showfliers=False,
                   boxprops=dict(facecolor=color+"20", edgecolor=color),
                   medianprops=dict(color="black", lw=1.35), whiskerprops=dict(color=color),
                   capprops=dict(color=color))
        ax.scatter(values, i+rng.uniform(-.21,.21,len(values)), s=6, color=color, alpha=.52, linewidths=0)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels)-.5,-.5)


def confidence(data, output):
    rows = read(data/"confidence.csv")
    fig, axes = plt.subplots(1, 3, figsize=(6.45, 2.28), layout="constrained", sharey=True)
    panels = [("binder_ptm","A. Binder confidence","pTM",.8,1,[0,.5,1]),
              ("complex_scrmsd","B. Complex fit","scRMSD (Å)",2.5,45,[0,15,30,45]),
              ("worst_pae","C. Interface PAE","Larger minimum (Å)",1.5,32,[0,10,20,30])]
    for ax, (field,title,label,threshold,upper,ticks) in zip(axes,panels):
        case_boxes(ax, rows, field)
        ax.axvline(threshold, ls="--", color="black", lw=1)
        ax.set(title=title, xlabel=label, xlim=(0,upper), xticks=ticks)
    axes[0].set_ylabel("Case")
    save(fig, output, "confidence")


def coverage(results, output):
    data = [r for r in read(results/"auc.csv") if r["cutoff_A"]=="8" and r["subset"]=="all"]
    intervals = read(results/"bootstrap.csv")
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.45, 2.36), layout="constrained")
    for i,row in enumerate(intervals[:3]):
        x,lo,hi = [float(row[k]) for k in ("estimate","lower","upper")]
        left.errorbar(x, 2-i, xerr=[[x-lo],[hi-x]], fmt="o", color="C0", capsize=3, ms=5)
    left.set_yticks([2,1,0], ["Pooled", "Mean", "Minimum"])
    left.axvline(.5, color="black", ls="--", lw=1)
    left.set(title="A. Coverage measures", xlabel="Mean AUROC", ylim=(-.55,2.55),
             xlim=(.46,.77), xticks=[.5,.6,.7])
    right.barh(range(5), [float(r["difference"]) for r in data[:-1]], color="C0", height=.65)
    right.axvline(0,color="black",lw=.8)
    right.set_yticks(range(5), [r["case"][:2] for r in data[:-1]])
    right.invert_yaxis()
    right.set(title="B. Minimum minus pooled", xlabel="AUROC difference", ylabel="Case",
              xlim=(-.2,.10), xticks=[-.2,-.1,0,.1])
    save(fig,output,"coverage")


def pose(observations, output):
    rows = read(observations/"target_pose.csv")
    fig, ax = plt.subplots(figsize=(6.1,2.63),layout="constrained")
    case_boxes(ax,rows,"target2_rmsd_A",full_names=True)
    ax.set(title="Relative target pose in generated Genie 3 structures",
           xlabel="Target 2 Cα RMSD after fitting target 1 (Å)", ylabel="Case", xlim=(0,None))
    save(fig, output, "target_pose")


def interface_pae(observations, output):
    rows = read(observations/"confidence.csv")
    cases = sorted({r["case"] for r in rows})
    fig, axes = plt.subplots(2,3,figsize=(6.25,4.57), sharex=True,sharey=True,layout="constrained")
    for ax, case, color in zip(axes.flat, cases+["All"], COLORS+["0.3"]):
        sample = [r for r in rows if case == "All" or r["case"]==case]
        x = [float(r["minimum_B"]) for r in sample]
        y = [float(r["minimum_C"]) for r in sample]
        ax.scatter(x,y,s=10,color=color,alpha=.65,lw=0)
        ax.plot([0,31],[0,31],color="0.55",lw=.75,ls="--",zorder=0)
        ax.axvline(1.5,color="black",ls=":",lw=1)
        ax.axhline(1.5,color="black",ls=":",lw=1)
        name = "All cases" if case=="All" else "Case "+case[:2]
        ax.set(title=f"{name} (n = {len(sample)})", xlim=(0,31),ylim=(0,31),
               xticks=[0,10,20,30],yticks=[0,10,20,30],aspect="equal")
    fig.supxlabel("Target 1 minimum interface PAE (Å)", fontsize=10)
    fig.supylabel("Target 2 minimum interface PAE (Å)", fontsize=10)
    save(fig,output,"interface_pae")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=HERE/"data")
    parser.add_argument("--results",type=Path,default=HERE/"results")
    parser.add_argument("--out",type=Path,default=HERE/"figures")
    parser.add_argument("--archive",type=Path,help="Extracted ML4FG_processed_data folder (defaults to two levels above data/)")
    args = parser.parse_args()
    archive = args.archive or args.data.resolve().parents[1]
    obs = archive/"analysis/observations"
    args.out.mkdir(parents=True,exist_ok=True)
    template_map(archive/"fnpbinderbench/fnpbench/targets/49_9gnq-b3.pdb",args.out)
    geometry(args.results,args.out)
    confidence(args.data,args.out)
    coverage(args.results,args.out)
    pose(obs,args.out)
    interface_pae(obs,args.out)
