"""Small regression tests and an independent pairwise check of the AUROCs."""
import csv
import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from statistics import mean, median

import analyze as a
from prepare_tables import prepare

DATA = Path(os.environ.get("ML4FG_DATA", a.HERE/"data"))


class AnalysisTest(unittest.TestCase):
    @unittest.skipUnless((DATA.parent/"observations"/"target_pose.csv").is_file(), "Requires appendix data")
    def test_appendix_sources(self):
        def archive(name):
            with (DATA.parent/"observations"/(name+".csv")).open() as f:
                return list(csv.DictReader(f))
        poses = archive("target_pose")
        self.assertEqual(len({(r["case"], r["sample_id"]) for r in poses}), 500)
        self.assertEqual(sum(int(r["mirror"]) for r in poses), 74)
        self.assertEqual(sum(int(r["near"]) for r in poses), 354)
        self.assertEqual(sum(r["near"] == r["mirror"] == "0" for r in poses), 130)
        clusters = archive("foldseek")
        self.assertEqual([sum(int(r["clusters"]) for r in clusters if r["threshold"] == t)
                          for t in ("0.5", "0.6", "0.8")], [275, 298, 303])
        total = next(r for r in archive("completion") if r["case"] == "All")
        self.assertEqual([int(total["completed_"+part]) for part in ("0_24","25_49","50_74","75_99")],
                         [125, 125, 53, 0])
        scores = archive("confidence")
        self.assertEqual(sum(float(r["minimum_C"]) > float(r["minimum_B"]) for r in scores), 215)
        self.assertEqual(min(float(r[k]) for r in scores for k in ("minimum_B","minimum_C")), 1.82)

    @unittest.skipUnless((DATA.parent/"observations"/"case70_audit.csv").is_file(), "Requires case 70 data")
    def test_case70_provenance(self):
        with (DATA.parent/"observations"/"case70_audit.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(sorted(int(r["sample_id"]) for r in rows), list(range(100)))
        self.assertTrue(all(r["matching_labels"] == r["resolved"] == "99" for r in rows))
        self.assertTrue(all(r["new_coordinate_array"] == "1" for r in rows))
        rmsd = [float(r["binder_only_rmsd_A"]) for r in rows]
        self.assertEqual([round(f(rmsd), 3) for f in (min, median, max)], [.274, .304, .339])

    def test_ties_orientation_and_missing_class(self):
        self.assertEqual(a.aucs([(2, 1, 0)], [(1, 1, 1)]), (1, .5, 0))
        self.assertEqual(a.aucs([], [(1, 2, 0)]), (None, None, None))

    def test_unequal_coverage(self):
        row = dict(k1=1, n1=1, k2=1, n2=9)
        p, m, w = a.coverage(row)
        self.assertAlmostEqual(float(p), .2)
        self.assertAlmostEqual(float(m), 5/9)
        self.assertAlmostEqual(float(w), 1/9)

    @unittest.skipUnless(DATA.is_dir(), "Set ML4FG_DATA to the extracted data directory")
    def test_duplicate_baseline_rejected(self):
        g, p, e = [a.read(DATA/(x+".csv")) for x in ("generated","paired","evaluation")]
        with self.assertRaises(ValueError):
            a.validate(g+[g[0]], p, e)

    def test_retention_denominator(self):
        rows = [dict(before=x, after=y) for x,y in [(2,2),(2,1),(0,2),(1,1),(0,2)]]
        counts = a.transitions(rows)
        self.assertEqual((counts["kept"], counts["lost"], counts["gained"], counts["neither_stage"]), (1,1,2,1))
        self.assertEqual(counts["fraction_kept"], .5)
        self.assertEqual(counts["change_pp"], 20)

    @unittest.skipUnless((DATA.parent/"observations").is_dir(), "Requires processed observations")
    def test_preparation(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            prepare(DATA.parent/"observations", Path(tmp))
            for name in ("confidence","paired","evaluation","generated"):
                self.assertEqual((DATA/(name+".csv")).read_text(), (Path(tmp)/(name+".csv")).read_text())

    @unittest.skipUnless(DATA.is_dir(), "Set ML4FG_DATA to the extracted data directory")
    def test_snapshot_and_direct_auroc(self):
        with tempfile.TemporaryDirectory() as tmp:
            with redirect_stdout(io.StringIO()):
                a.run(DATA, Path(tmp), repeats=20)
            def results(name):
                with (Path(tmp)/(name+".csv")).open() as f:
                    return list(csv.DictReader(f))
            base = {r["method"]:int(r["both"]) for r in results("baseline")
                    if r["cutoff_A"] == "8" and r["case"] == "All"}
            self.assertEqual(base, {"Genie 3":449, "Proteina-Complexa":500})
            matched = [r for r in results("paired") if r["subset"]=="all" and r["case"]=="All"]
            pairs = a.read(DATA/"paired.csv")
            for r in matched:
                self.assertEqual(sum(int(r[k]) for k in ("kept","lost","gained","neither_stage")), 303)
            primary = next(r for r in matched if r["cutoff_A"]=="8")
            self.assertEqual([int(primary[k]) for k in ("before_both","after_both","kept","gained")], [267,69,68,1])
            # Compute all positive-negative comparisons explicitly without using the rank histograms.
            for r in results("auc"):
                if r["case"]=="Mean":
                    continue
                part = [x for x in pairs if x["case"]==r["case"] and x["cutoff_A"]==int(r["cutoff_A"])
                        and (r["subset"]=="all" or x["first50"])]
                yes = [a.coverage(x) for x in part if x["after"]==2]
                no = [a.coverage(x) for x in part if x["after"]!=2]
                for i, m in enumerate(a.METRICS):
                    if not yes or not no:
                        self.assertEqual(r[m], "")
                    else:
                        expected = mean((p[i]>q[i])+.5*(p[i]==q[i]) for p in yes for q in no)
                        self.assertAlmostEqual(float(r[m]), expected, places=6)

    def test_bootstrap_is_paired(self):
        # The same two columns with the same resampling indices must have zero contrast.
        groups = [([(0,1,0),(2,0,2)], [(1,2,1),(3,1,3)])]
        per_case = [[]]
        self.assertEqual(a.paired_bootstrap(groups, 50, 101, per_case)[3], (0,0))
        self.assertEqual(per_case, [[0.0] * 50])

    def test_case_contrasts_share_resamples(self):
        groups = [([(2,1,0)], [(0,2,2)]), ([(1,2,3),(2,1,0)], [(1,0,1),(1,2,2)])]
        sampled = [[], []]
        pooled = a.paired_bootstrap(groups, 50, 101, sampled)
        self.assertEqual(sampled[0], [-1.0] * 50)
        averages = [mean(pair) for pair in zip(*sampled)]
        for x, q in zip(pooled[3], (.025, .975)):
            self.assertAlmostEqual(x, a.percentile(averages, q))


if __name__ == "__main__":
    unittest.main()
