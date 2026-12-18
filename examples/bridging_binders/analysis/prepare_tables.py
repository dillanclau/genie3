"""Rebuild the analysis inputs from the two processed observation tables."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from analyze import CUTS, METHODS, save, validate

HERE = Path(__file__).resolve().parent


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def prepare(source, out):
    counts = defaultdict(Counter)
    metrics = defaultdict(Counter)
    paired, confidence, native = [], [], {}
    seen, completed, scored = set(), set(), set()
    for r in rows(source/"interfaces.csv"):
        case, method, sid, cut = r["case"], r["method"], r["sample_id"], int(r["cutoff_A"])
        key = case, method, sid, cut
        require(key not in seen and cut in CUTS, "Duplicate or unknown observation")
        seen.add(key)
        hits = sum(min(int(r[t+"binder_residues"]), int(r[t+"target_residues"])) >= 3
                   for t in ("t1_", "t2_"))
        if method == "Original":
            require(not sid and (case,cut) not in native, "Invalid native control")
            native[case,cut] = int(hits == 2)
            continue
        require(method in METHODS and 0 <= int(sid) < 100, "Invalid cohort")
        clean = not (int(r["mirror"]) or int(r["near"]))
        ct = counts[case, method, cut]
        ct["n"] += 1
        ct["any"] += int(hits > 0)
        ct["both"] += int(hits == 2)
        ct["unflagged"] += int(clean)
        ct["both_unflagged"] += int(clean and hits == 2)
        ct["mirror"] += int(r["mirror"])
        ct["near"] += int(r["near"])
        if r["after"] == "":
            require(not r["shard"], "Missing refold measurement")
            continue
        require(method == "Genie 3", "Unexpected refold provider")
        completed.add((case,sid,cut))
        paired.append(dict(case=case, cutoff_A=cut, first50=int(int(r["shard"]) < 50),
                           unflagged=int(clean), before=hits, after=int(r["after"]),
                           k1=int(r["t1_annotated_covered"]), n1=int(r["t1_annotated_total"]),
                           k2=int(r["t2_annotated_covered"]), n2=int(r["t2_annotated_total"])))
    require(len(seen)==3015 and len(native)==15, "Incomplete generated data")
    for r in rows(source/"confidence.csv"):
        case, sid = r["case"], r["sample_id"]
        require((case,sid) not in scored, "Duplicate prediction")
        scored.add((case,sid))
        p, rms, b, c = (float(r[key]) for key in ("binder_ptm","complex_scrmsd","minimum_B","minimum_C"))
        require(0 <= p <= 1 and min(rms,b,c) >= 0, "Invalid confidence measurements")
        pair = sum(float(r["pair_scrmsd_"+t]) <= 2.5 for t in "BC")
        ct = metrics[case]
        ct["n"] += 1
        ct["pass_ptm"] += int(p >= .8)
        ct["pass_global"] += int(rms <= 2.5)
        ct["pass_both"] += int(max(b,c) <= 1.5)
        ct["success"] += int(p >= .8 and rms <= 2.5 and max(b,c) <= 1.5)
        ct["both_heavy_5A"] += int(r["both_heavy_5A"])
        confidence.append(dict(case=case, binder_ptm=p, complex_scrmsd=rms,
                               worst_pae=max(b,c), pairs_within_2_5=pair))
    require(completed == {(case,sid,cut) for case,sid in scored for cut in CUTS}, "Unmatched refolds")
    generated = [dict(case=c,method=m,cutoff_A=t,**counts[c,m,t],native_both=native[c,t])
                 for c,m,t in sorted(counts)]
    evaluation = [dict(case=c, **metrics[c]) for c in sorted(metrics)]
    validate(generated, paired, evaluation)
    # Match the original portable table's ordering of the string-valued counts.
    paired.sort(key=lambda r: (r["case"], r["cutoff_A"], r["first50"], r["unflagged"],
                               r["before"], r["after"], *(str(r[k]) for k in ("k1","n1","k2","n2"))))
    out.mkdir(parents=True,exist_ok=True)
    for name, table in [("generated",generated), ("paired",paired), ("evaluation",evaluation),
                        ("confidence",confidence)]:
        save(out,name,table)
    print("Checked 1,000 designs, five native controls and 303 matched refolds.")
    print("Median scRMSD and worse minimum PAE in angstroms:",
          *(round(median(r[k] for r in confidence),2) for k in ("complex_scrmsd","worst_pae")))
    print("One pair / two pairs within 2.5 angstroms:",
          *(sum(r["pairs_within_2_5"] == i for r in confidence) for i in (1,2)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE/"observations")
    parser.add_argument("--out", type=Path, default=HERE/"data")
    args = parser.parse_args()
    prepare(args.source, args.out)
