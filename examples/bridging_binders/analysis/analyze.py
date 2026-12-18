"""CPU-only analyses of the supplied frozen tables. Python 3.6+, no dependencies."""
import argparse
import csv
import random
from fractions import Fraction
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
CUTS = (8, 6, 10)  # existing primary definition, then the two sensitivity analyses
METRICS = ("pooled", "equal_mean", "weakest")
METHODS = ("Genie 3", "Proteina-Complexa")


def read(path):
    with path.open(newline="") as f:
        return [{k: v if k in ("case", "method") else int(v) for k, v in row.items()}
                for row in csv.DictReader(f)]


def save(folder, name, rows):
    with (folder / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow({k: round(x, 7) if isinstance(x, float) else x for k, x in row.items()})


def validate(g, p, e):
    sizes = {r["case"]: r["n"] for r in e}
    if len(e) != 5 or len(sizes) != 5 or sum(sizes.values()) != 303:
        raise ValueError("Expected the five-case, 303-refold snapshot")
    expected = {(case, m, c) for case in sizes for m in METHODS for c in CUTS}
    if len(g) != len(expected) or {(r["case"], r["method"], r["cutoff_A"]) for r in g} != expected:
        raise ValueError("Missing or duplicated model/case/cutoff")
    for r in g:
        if not (0 <= r["both"] <= r["any"] <= r["n"] == 100):
            raise ValueError("Invalid generated counts")
    if len(p) != 3*sum(sizes.values()):
        raise ValueError("Wrong number of paired measurements")
    for r in p:
        if not (0 <= r["before"] <= 2 and 0 <= r["after"] <= 2 and
                all(0 <= r["k"+j] <= r["n"+j] and r["n"+j] > 0 for j in "12")):
            raise ValueError("Invalid footprint or annotation count")
    for case, n in sizes.items():
        for c in CUTS:
            subset = [r for r in p if r["case"] == case and r["cutoff_A"] == c]
            if len(subset) != n or sum(r["first50"] for r in subset) != 50:
                raise ValueError("Incorrect pairing by case/cutoff")
    return sorted(sizes)


def coverage(row):
    """Three fixed summaries of the same two generated annotation fractions."""
    a, b, c, d = (row[k] for k in ("k1", "n1", "k2", "n2"))
    x, y = Fraction(a, b), Fraction(c, d)
    return Fraction(a+c, b+d), (x+y)/2, min(x, y)


def auc_sets(rows):
    """Compress exact rational scores to tied ranks within a case, for fast resampling."""
    raw = [coverage(r) for r in rows]
    ranks = [{x: i for i, x in enumerate(sorted(set(col)))} for col in zip(*raw)]
    pos, neg = [], []
    for r, vals in zip(rows, raw):
        dest = pos if r["after"] == 2 else neg
        dest.append(tuple(rank[x] for rank, x in zip(ranks, vals)))
    return pos, neg


def aucs(pos, neg):
    """P(score+ > score-) + half the tie probability. Single-class AUC is undefined."""
    if not pos or not neg:
        return (None,)*len(METRICS)
    result = []
    for i in range(len(METRICS)):
        hist = [0]*(1 + max(max(r[i] for r in pos), max(r[i] for r in neg)))
        for r in neg:
            hist[r[i]] += 1
        below = 0
        for j, count in enumerate(hist):
            hist[j] = 2*below + count
            below += count
        result.append(sum(hist[r[i]] for r in pos)/(2*len(pos)*len(neg)))
    return tuple(result)


def percentile(values, q):
    ordered = sorted(values)
    x = (len(ordered)-1)*q
    a = int(x)
    return ordered[a]+(x-a)*(ordered[min(a+1, len(ordered)-1)]-ordered[a])


def macro(vectors):
    good = [v for v in vectors if v[0] is not None]
    return tuple(mean(col) for col in zip(*good)) if good else (None,)*len(METRICS)


def paired_bootstrap(groups, repeats, seed, case_draws=None):
    """Hold cases and class sizes fixed. Reuse each draw across all three summaries."""
    rng = random.Random(seed)
    draws = []
    for _ in range(repeats):
        case_scores = [aucs(rng.choices(pos, k=len(pos)), rng.choices(neg, k=len(neg)))
                       for pos, neg in groups if pos and neg]
        if case_draws is not None:
            # Use the very same draws for the case contrasts and the macro mean.
            for saved, score in zip(case_draws, case_scores):
                saved.append(score[2] - score[0])
        vals = macro(case_scores)
        draws.append(vals + (vals[2]-vals[0],))
    return [(percentile(x, .025), percentile(x, .975)) for x in zip(*draws)]


def transitions(rows):
    before = sum(r["before"] == 2 for r in rows)
    after = sum(r["after"] == 2 for r in rows)
    kept = sum(r["before"] == r["after"] == 2 for r in rows)
    n = len(rows)
    return dict(n=n, before_both=before, after_both=after, kept=kept, lost=before-kept,
                gained=after-kept, neither_stage=n-before-after+kept,
                fraction_kept=kept/before if before else None,
                change_pp=100*(after-before)/n if n else None,
                after_one=sum(r["after"] == 1 for r in rows),
                after_none=sum(r["after"] == 0 for r in rows))


def compare(g, cases):
    out = []
    for cut in CUTS:
        for case in cases + ["All"]:
            rs = [r for r in g if r["cutoff_A"] == cut and case in ("All", r["case"])]
            for method in METHODS:
                selected = [r for r in rs if r["method"] == method]
                totals = {k: sum(r[k] for r in selected)
                          for k in ("n", "any", "both", "unflagged", "both_unflagged", "native_both")}
                out.append(dict(cutoff_A=cut, case=case, method=method, **totals,
                                both_pct=100*totals["both"]/totals["n"], native_n=len(selected)))
    return out


def baseline_influence(g, cases):
    """Remove a whole source assembly at once, including both 9GNQ cases."""
    out = []
    for cut in CUTS:
        for pdb in sorted({c.split("_")[1][:4] for c in cases}):
            keep = [r for r in g if r["cutoff_A"] == cut and r["case"].split("_")[1][:4] != pdb]
            n = sum(r["n"] for r in keep if r["method"] == METHODS[0])
            a, b = (sum(r["both"] for r in keep if r["method"] == method) for method in METHODS)
            out.append(dict(cutoff_A=cut, excluded_pdb=pdb, n_each=n, genie_both=a, complexa_both=b,
                            genie_minus_complexa_pp=100*(a-b)/n))
    return out


def run(data, out, repeats=5000, seed=1729):
    generated, pairs, evaluation = [read(data/(x+".csv")) for x in ("generated", "paired", "evaluation")]
    cases = validate(generated, pairs, evaluation)
    out.mkdir(exist_ok=True, parents=True)
    base = compare(generated, cases)
    save(out, "baseline", base)
    save(out, "baseline_leave_one_pdb_out", baseline_influence(generated, cases))
    ev = {k: sum(r[k] for r in evaluation) for k in evaluation[0] if k != "case"}
    save(out, "evaluation", evaluation + [dict(case="All", **ev)])
    retention, association, influence, intervals, case_intervals = [], [], [], [], []
    for cut in CUTS:
        for subset in ("all", "first50", "unflagged"):
            rows = [r for r in pairs if r["cutoff_A"] == cut and (subset == "all" or r[subset])]
            by_case = {c: [r for r in rows if r["case"] == c] for c in cases}
            for c, sample in list(by_case.items()) + [("All", rows)]:
                retention.append(dict(cutoff_A=cut, subset=subset, case=c, **transitions(sample)))
            if subset == "unflagged":
                continue  # some cases have only 1-3 unflagged observations
            groups = {c: auc_sets(rs) for c, rs in by_case.items()}
            vals = {c: aucs(*v) for c, v in groups.items()}
            avg = macro(vals.values())
            eligible = sum(v[0] is not None for v in vals.values())
            for c, v in list(vals.items()) + [("Mean", avg)]:
                sample = rows if c == "Mean" else by_case[c]
                association.append(dict(cutoff_A=cut, subset=subset, case=c, n=len(sample),
                    positives=sum(r["after"] == 2 for r in sample),
                    cases_in_mean=eligible if c == "Mean" else None,
                    **dict(zip(METRICS, v)), difference=v[2]-v[0] if v[0] is not None else None))
            if cut == 8 and subset == "all":
                eligible_cases = [c for c in cases if all(groups[c])]
                case_draws = [[] for c in eligible_cases]
                ci = paired_bootstrap(list(groups.values()), repeats, seed, case_draws)
                for c, draws in zip(eligible_cases, case_draws):
                    case_intervals.append(dict(case=c, n=len(by_case[c]), positives=len(groups[c][0]),
                        difference=vals[c][2] - vals[c][0], lower=percentile(draws, .025),
                        upper=percentile(draws, .975), draws=repeats, seed=seed))
                for m, x, (lo, hi) in zip(METRICS+("weakest_minus_pooled",), avg+(avg[2]-avg[0],), ci):
                    intervals.append(dict(metric=m, estimate=x, lower=lo, upper=hi, draws=repeats, seed=seed))
                # Both 9GNQ tasks come from one assembly. Remove these together.
                for pdb in sorted({c.split("_")[1][:4] for c in cases}):
                    kept = [v for c, v in vals.items() if c.split("_")[1][:4] != pdb]
                    v = macro(kept)
                    influence.append(dict(excluded_pdb=pdb, n_cases=len(kept), **dict(zip(METRICS, v)),
                                          difference=v[2]-v[0]))
    for name, records in (("paired", retention), ("auc", association),
                          ("bootstrap", intervals), ("bootstrap_by_case", case_intervals),
                          ("leave_one_pdb_out", influence)):
        save(out, name, records)
    for r in base:
        if r["case"] == "All":
            print("{cutoff_A:2} A | {method:18} {both}/{n} ({both_pct:.1f}%)".format(**r))
    for r in retention:
        if r["case"] == "All" and r["cutoff_A"] == 8:
            print("{subset:10} | {before_both}/{n} before, {after_both}/{n} after, {kept} kept, {lost} lost, {gained} gained".format(**r))
    for r in intervals:
        print("{metric:20} {estimate:.3f}  95% bootstrap interval [{lower:.3f}, {upper:.3f}]".format(**r))
    print("Full Genie 3 success rule: {success}/{n}".format(**ev))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE/"data")
    parser.add_argument("--out", type=Path, default=HERE/"results")
    parser.add_argument("--draws", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("Choose at least one bootstrap draw")
    run(args.data, args.out, args.draws, args.seed)
