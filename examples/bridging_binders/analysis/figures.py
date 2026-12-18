"""Regenerate the vector figures and PNG previews from the analysis CSVs."""
import argparse
import csv
from math import sin, cos, pi
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Polygon

HERE = Path(__file__).resolve().parent
OUT = HERE/"figures"
RESULTS = HERE/"results"
INK, GRAY, GRID = "#142D41", "#4E6675", "#D5E0E6"
BLUE, ORANGE, TEAL, LIGHT = "#2F60A5", "#C56526", "#087B71", "#EAF1F5"
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": GRAY, "ytick.color": INK,
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.left": False,
                     "axes.spines.right": False, "axes.spines.bottom": False,
                     "xtick.major.size": 0, "ytick.major.size": 0})


def rows(stem):
    with (RESULTS/(stem+".csv")).open() as f:
        return list(csv.DictReader(f))


def save(fig, name):
    for fmt in ("pdf", "png"):
        fig.savefig(OUT/(name+"."+fmt), dpi=230, bbox_inches="tight", pad_inches=.04, facecolor="white")
    plt.close(fig)


def title(fig, x, y, letter, label):
    fig.text(x, y, letter, weight="bold", size=11, color=TEAL, va="center")
    fig.text(x+.035, y, label, weight="bold", size=10.2, va="center")


def concept():
    fig = plt.figure(figsize=(7.35, 2.14))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 735), ylim=(0, 214))
    ax.axis("off")
    title(fig, .008, .93, "A", "Target template geometry")
    title(fig, .49, .93, "B", "Does contact survive refolding?")
    ax.plot([343, 343], [8, 208], color=GRID, lw=.9)
    for mid, split in ((83, False), (247, True)):
        ax.text(mid, 167, "Split groups" if split else "Shared group", ha="center", size=9.2, weight="bold")
        for i in (0, 1):
            for j in (0, 1):
                x, y = mid + 42*j-35, 92-42*i
                show = i == j or not split
                ax.add_patch(Rectangle((x, y), 39, 39, color=BLUE if show else LIGHT, lw=0))
                if not show:
                    ax.plot([x+11, x+28], [y+11, y+28], color="#99AEBB", lw=1.25)
            ax.text(mid+42*i-15.5, 143, "T"+str(i+1), ha="center", va="center")
            ax.text(mid-43, 111.5-42*i, "T"+str(i+1), ha="right", va="center")
    for x, label, color in [(39, "Provided", BLUE), (185, "Hidden", LIGHT)]:
        ax.add_patch(Rectangle((x, 10), 14, 14, facecolor=color, edgecolor=GRID, lw=.5))
        ax.text(x+21, 17, label, va="center", size=9)

    def blob(x, y, rx, ry, phase, color, label):
        pts = []
        for i in range(181):
            t = i*pi/90
            r = 1 + .084*cos(3*t+phase) + .056*sin(5*t-phase) + .025*cos(7*t)
            pts.append((x+rx*r*cos(t), y+ry*r*sin(t)))
        ax.add_patch(Polygon(pts, facecolor=color, edgecolor="white", lw=.7))
        ax.text(x, y, label, ha="center", va="center", size=8.3, color="white", weight="bold")

    for center, moved in [(433, False), (638, True)]:
        ax.text(center, 167, "Refolded" if moved else "Generated", ha="center", size=9.2, weight="bold")
        blob(center-43, 82, 35, 35, .3, BLUE, "T1")
        blob(center+(61 if moved else 42), 79 if moved else 83, 31, 34, 2.2, ORANGE, "T2")
        blob(center-(19 if moved else 0), 116, 42, 22, 1.8, TEAL, "Binder")
        ax.text(center, 17, "One target" if moved else "Both targets", ha="center", va="center")
    ax.annotate("", xy=(553, 93), xytext=(516, 93), arrowprops=dict(arrowstyle="-|>", lw=1.4, color=GRAY))
    save(fig, "overview")


def grid(ax, ticks, lim):
    ax.set_xlim(*lim)
    ax.set_xticks(ticks)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, lw=.65)
    ax.tick_params(labelsize=8.5, pad=4)


def geometry():
    fig = plt.figure(figsize=(7.4, 2.86))
    title(fig, .005, .95, "A", "Generated structures")
    title(fig, .491, .95, "B", "Matched Genie 3 designs at 8 Å")
    a = fig.add_axes([.072, .19, .343, .60])
    b = fig.add_axes([.621, .19, .36, .60])
    grid(a, [0, 25, 50, 75, 100], (0, 104))
    grid(b, [0, 25, 50, 75, 100], (-2, 103))
    total = [r for r in rows("baseline") if r["case"] == "All"]
    for m, color, y in [("Genie 3", BLUE, .171), ("Proteina-Complexa", ORANGE, -.171)]:
        vals = [float(next(r["both_pct"] for r in total if r["method"] == m and int(r["cutoff_A"]) == cut))
                for cut in (10, 8, 6)]
        for i, val in enumerate(vals):
            a.barh(i+y, val, height=.293, color=color)
            a.text(val-2, i+y, f"{val:g}%", ha="right", va="center", weight="bold", size=8.1, color="white")
    a.set_yticks([0, 1, 2], ["10 Å", "8 Å", "6 Å"])
    a.set_ylim(-.52, 2.52)
    a.set_xlabel("Both targets supported (%)", labelpad=6)
    a.legend(handles=[Rectangle((0,0),1,1,color=c, label=s) for c,s in [(BLUE,"Genie 3"),(ORANGE,"Proteina-Complexa")]],
             ncol=2, frameon=False, handlelength=1, handletextpad=.45, columnspacing=1.3,
             bbox_to_anchor=(-.21,1.18), loc="upper left", borderaxespad=0, fontsize=8.4)
    paired = [r for r in rows("paired") if r["subset"]=="all" and r["cutoff_A"]=="8"]
    b.set_ylim(-.55, 5.55)
    for i, r in enumerate(paired):
        y = 5-i
        n = int(r["n"])
        x1, x2 = (100*int(r[k])/n for k in ["before_both", "after_both"])
        b.plot([x1,x2], [y,y], color="#A7BCC6", lw=2.2, zorder=2)
        b.scatter(x1,y,c=BLUE,s=39,marker="o",zorder=3)
        b.scatter(x2,y,c=TEAL,s=39,marker="D",zorder=3)
    b.axhline(.53, color=GRID, lw=.75)
    b.set_yticks(range(5,-1,-1), [r["case"].split("_")[0]+"  ("+r["n"]+")" for r in paired])
    b.get_yticklabels()[-1].set_weight("bold")
    b.set_xlabel("Both targets supported (%)", labelpad=6)
    b.legend(handles=[Line2D([],[],color=c,marker=m,linestyle="none",label=s,markersize=6)
                      for c,m,s in [(BLUE,"o","Generated"),(TEAL,"D","Refolded")]],
             ncol=2,frameon=False,handlelength=1,handletextpad=.4,columnspacing=1.6,
             bbox_to_anchor=(-.01,1.18),loc="upper left",borderaxespad=0,fontsize=8.4)
    fig.text(.49,.856,"Case (n)",color=GRAY,size=8.3,va="center")
    save(fig, "geometry")


def coverage_figure():
    fig = plt.figure(figsize=(7.4, 2.44))
    title(fig, .005, .93, "A", "Mean within-case AUROC")
    title(fig, .49, .93, "B", "Weakest minus pooled AUROC")
    a = fig.add_axes([.14, .22, .298, .57])
    b = fig.add_axes([.591, .22, .389, .57])
    stats = rows("bootstrap")
    grid(a, [.50,.60,.70,.80], (.48,.82))
    a.axvline(.5,color=GRAY,ls="--",lw=.9)
    for y, r, color in zip((2,1,0), stats[:3], (BLUE, GRAY, TEAL)):
        x,lo,hi = [float(r[k]) for k in ("estimate","lower","upper")]
        a.errorbar(x, y, xerr=[[x-lo],[hi-x]], color=color, fmt="o", lw=1.7, capsize=3, ms=5.5)
        a.text(.816, y, f"{x:.3f}", va="center", ha="right", color=color, size=8.4)
    a.set_ylim(-.55,2.55)
    a.set_yticks([2,1,0],["Pooled","Equal mean","Weakest"])
    a.set_xlabel("AUROC with 95% intervals",labelpad=6)
    grid(b, [-.20,-.10,0,.10], (-.21,.12))
    b.axvline(0, color=GRAY, lw=1)
    vals = [r for r in rows("auc") if r["subset"]=="all" and r["cutoff_A"]=="8"]
    for i,r in enumerate(vals[:-1]):
        x = float(r["difference"])
        color = TEAL if x>=0 else BLUE
        b.barh(5-i,x,.52,color=color)
    b.axhline(.52,color=GRID,lw=.75)
    delta = stats[-1]
    x,lo,hi = [float(delta[k]) for k in ("estimate","lower","upper")]
    b.errorbar(x,0,xerr=[[x-lo],[hi-x]],color=INK,fmt="D",lw=1.6,capsize=3,ms=5)
    b.set_ylim(-.6,5.6)
    b.set_yticks(range(5,-1,-1), [r["case"].split("_")[0] for r in vals])
    b.get_yticklabels()[-1].set_weight("bold")
    b.set_xlabel("Change in AUROC", labelpad=6)
    save(fig, "coverage")


def confidence_figure(data):
    """Use one observation per rank-1 prediction, including all failures."""
    with (data/"confidence.csv").open() as f:
        obs = list(csv.DictReader(f))
    specs = [("binder_ptm","Binder pTM",.8,(0,1),[0,.5,1],True),
             ("complex_scrmsd","Complex scRMSD (Å)",2.5,(0,45),[0,15,30,45],False),
             ("worst_pae","Worse minimum PAE (Å)",1.5,(0,32),[0,10,20,30],False)]
    fig, axes = plt.subplots(1,3,figsize=(7.4,2.27),sharey=True)
    fig.subplots_adjust(wspace=.21,top=.79,bottom=.21,left=.08,right=.99)
    for idx,(ax,(key,label,cut,limits,ticks,higher)) in enumerate(zip(axes,specs)):
        values = [float(r[key]) for r in obs]
        passed = sum(v >= cut if higher else v <= cut for v in values)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, lw=.6)
        ax.axvspan(cut if higher else limits[0], limits[1] if higher else cut, color="#D8EDE6")
        ax.hist(values,bins=20,range=limits,color=BLUE,edgecolor="white",linewidth=.5)
        ax.axvline(cut,color=TEAL,lw=1.6,ls="--")
        ax.set(xlim=limits,xticks=ticks,xlabel=label)
        ax.set_title(f"{passed}/{len(obs)} pass",size=10.3,weight="bold",pad=7)
        ax.tick_params(labelsize=8.7,pad=3.5)
        if idx == 0:
            ax.set_ylabel("Designs")
    save(fig,"confidence")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE/"data")
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    RESULTS, OUT = args.results, args.out
    OUT.mkdir(exist_ok=True, parents=True)
    concept()
    geometry()
    coverage_figure()
    confidence_figure(args.data)
