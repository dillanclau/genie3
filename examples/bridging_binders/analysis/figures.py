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
    fig = plt.figure(figsize=(6.55, 2.36))
    axes = [fig.add_axes([x, .34, .226, .63]) for x in (.065, .33)]
    for ax, matrix, title in zip(axes, (distances, hidden), ("Shared group", "Separate groups")):
        im = ax.imshow(matrix, cmap="viridis_r", interpolation="nearest", vmin=0, vmax=distances.max())
        ax.set_xticks(centers, labels)
        ax.set_yticks(centers, labels if ax is axes[0] else ["", ""], rotation=90, va="center")
        ax.set_title(title)
        ax.axhline(split-.5, color="black", lw=.5)
        ax.axvline(split-.5, color="black", lw=.5)
        ax.spines[["top","right"]].set_visible(True)
        ax.tick_params(length=0, labelsize=8.3)
    bar = fig.colorbar(im, cax=fig.add_axes([.08, .166, .46, .046]),
                       orientation="horizontal", ticks=[0, 20, 40, 60, 80])
    bar.ax.tick_params(labelsize=8, length=2, pad=1)
    bar.set_label("Template Cα distance (Å)", labelpad=1)
    # Only the separate-group condition was run. The shared map is a reference.
    flow = fig.add_axes([.585, .02, .415, .99])
    flow.set_axis_off()
    for y, title, subtitle in [
            (.91, "Genie 3 with separate groups", "500 binders and target poses"),
            (.54, "ProteinMPNN and ColabFold", "303 three-chain refolds"),
            (.17, "Assess both interfaces", "Contact, fit and confidence")]:
        flow.text(.5, y, title, ha="center", va="center", fontsize=9.5, weight="medium")
        flow.text(.5, y-.111, subtitle, ha="center", va="center", fontsize=9)
        if y > .2:
            flow.annotate("", xy=(.5, y-.31), xytext=(.5, y-.17),
                          arrowprops=dict(arrowstyle="->", lw=1, color="0.25", shrinkA=0, shrinkB=0))
    save(fig, output, "overview")


def geometry(results, output):
    baseline = [r for r in read(results/"baseline.csv") if r["case"] == "All"]
    pairs = [r for r in read(results/"paired.csv")
             if r["subset"] == "all" and r["cutoff_A"] == "8" and r["case"] != "All"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.4, 2.23), layout="constrained", sharey=True)
    cuts = ("6", "8", "10")
    for offset, method in zip((-.19, .19), ("Genie 3", "Proteina-Complexa")):
        rates = {r["cutoff_A"]:float(r["both_pct"]) for r in baseline if r["method"] == method}
        left.bar(np.arange(3)+offset, [rates[c] for c in cuts], .38, label=method)
    left.set_xticks(range(3), cuts)
    left.set(title="A. Generated complexes", xlabel="Cα cutoff (Å)", ylabel="Dual contact (%)")
    for offset, field, name in [(-.19,"before_both","Generated"), (.19,"after_both","Refolded")]:
        rates = [100*int(r[field])/int(r["n"]) for r in pairs]
        right.bar(np.arange(len(pairs))+offset, rates, .38, label=name, color="C0" if offset<0 else "C2")
    right.set_xticks(range(len(pairs)), [f"{r['case'][:2]}\n(n={r['n']})" for r in pairs], fontsize=8)
    right.set(title="B. Matched Genie 3 designs by case (8 Å)")
    for ax in (left,right):
        ax.set(ylim=(0,105), yticks=np.arange(0,101,20))
        ax.legend(loc="upper center", bbox_to_anchor=(.5,-.35), ncol=2, handlelength=1.15,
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
    fig, axes = plt.subplots(1, 3, figsize=(6.45, 2.01), layout="constrained", sharey=True)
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
    data = read(results/"bootstrap_by_case.csv")
    intervals = read(results/"bootstrap.csv")
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.45, 2.18), layout="constrained")
    for i,row in enumerate(intervals[:3]):
        x,lo,hi = [float(row[k]) for k in ("estimate","lower","upper")]
        left.errorbar(x, 2-i, xerr=[[x-lo],[hi-x]], fmt="o", color="C0", capsize=3, ms=5)
    left.set_yticks([2,1,0], ["Pooled", "Mean", "Minimum"])
    left.axvline(.5, color="black", ls="--", lw=1)
    left.set(title="A. Coverage measures", xlabel="Mean AUROC", ylim=(-.55,2.55),
             xlim=(.46,.77), xticks=[.5,.6,.7])
    for i, row in enumerate(data):
        x, lo, hi = [float(row[k]) for k in ("difference", "lower", "upper")]
        right.errorbar(x, i, xerr=[[x-lo], [hi-x]], fmt="o", color="C0", capsize=3, ms=4)
    right.axvline(0, color="black", lw=.9, ls="--")
    right.set_yticks(range(len(data)), [r["case"][:2] for r in data])
    right.set_ylim(-.55, len(data)-.45)
    right.invert_yaxis()
    right.set(title="B. Minimum minus pooled", xlabel="AUROC difference", ylabel="Case",
              xlim=(-.35,.2), xticks=[-.3,-.2,-.1,0,.1,.2])
    save(fig,output,"coverage")


def pose(observations, output):
    rows = read(observations/"target_pose.csv")
    fig, ax = plt.subplots(figsize=(6.1, 2.76), layout="constrained")
    rng = np.random.default_rng(42)
    cases = sorted({r["case"] for r in rows})
    for i, case in enumerate(cases):
        subset = [r for r in rows if r["case"] == case]
        x = np.array([float(r["target2_rmsd_A"]) for r in subset])
        y = i + rng.uniform(-.23, .23, len(x))
        flag = np.array([int(r["near"]) or int(r["mirror"]) for r in subset], dtype=bool)
        for mask, color, marker, label in [(flag, "C1", "x", "One or both warnings"),
                                            (~flag, "C0", "o", "Neither warning")]:
            ax.scatter(x[mask], y[mask], s=12, marker=marker, color=color, alpha=.68,
                       linewidths=.8, label=label if i==0 else None)
        ax.vlines(np.median(x), i-.32, i+.32, color="black", lw=1.5,
                  label="Case median" if i==0 else None)
    ax.set_yticks(range(len(cases)), [s[:2] for s in cases])
    ax.set(title="Target displacement and geometry warnings",
           xlabel="Target 2 Cα RMSD after fitting target 1 (Å)", ylabel="Case",
           xlim=(0, None), ylim=(len(cases)-.5, -.5))
    ax.legend(loc="upper center", bbox_to_anchor=(.5,-.23), ncol=3)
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
