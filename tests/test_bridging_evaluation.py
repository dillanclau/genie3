"""Small CPU fixtures for the ColabFold subprocess boundary and binder reducer."""
import importlib.util
import json
import os
import shlex
import shutil
import sys
import subprocess
from types import SimpleNamespace
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import yaml

from genie3.evaluation.model.fold import bridge_batch
from genie3.evaluation.np.residue import RESTYPE_1_TO_3
from genie3.evaluation.pipeline import Runner
from genie3.evaluation.reducer import binder, bridging
from genie3.evaluation.reducer.base import Reducer
from genie3.evaluation.utils.parse import generation_name, parse_problem_name_from_fasta
from genie3.evaluation.workflow import run_evaluation
from genie3.runtime.shards import create_eval_shard_dir, merge_eval_shard_outputs, write_eval_shard_marker


def write_pdb(path, chains, *, ids=None, shifts=None, transform=False, numbers=None):
    """Atom positions depend on the canonical chain and ordinal, independent of PDB labels."""
    lines = []
    for chain, seq in chains.items():
        canonical = (ids or {}).get(chain, chain)
        for index, aa in enumerate(seq):
            xyz = np.array([2.8 * index, index % 3, 8.0 * (ord(canonical) - 65) + index % 2])
            xyz += (shifts or {}).get(canonical, 0)
            for atom, offset in (("CA", [0, 0, 0]), ("N", [0.5, 0, 0])):
                coord = xyz + offset
                if transform:
                    coord = np.array([-coord[1], coord[0], coord[2]]) + [4, 6, 2]
                pos = numbers[chain][index] if numbers else index + 1
                lines.append(f"ATOM  {len(lines)+1:5d} {atom:^4s} {RESTYPE_1_TO_3[aa]} "
                             f"{chain}{pos:4d}    " + "".join(f"{v:8.3f}" for v in coord)
                             + f"  1.00 20.00           {atom[0]}")
    path.write_text("\n".join(lines + ["END"]) + "\n")


class Fixture(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name)
        self.key = "case-with-hyphens"
        self.domain = self.key + "_19"
        self.root = self.tmp / "run" / self.key
        self.pdbs = self.root / "pdbs"
        self.structures = self.root / "structures"
        self.data = self.tmp / "dataset"
        for directory in (self.pdbs, self.structures, self.data / "problems"):
            directory.mkdir(parents=True)
        self.config = self.tmp / "config.yaml"
        config = yaml.safe_load((Path(__file__).resolve().parents[1] /
                                "examples/bridging_binders/evaluate.yaml").read_text())
        config["paths"] = dict(rootdir=str(self.root.parent), dataset=str(self.data))
        self.config.write_text(yaml.safe_dump(config))
        self.problem = dict(key=self.key, target_fasta_filepath=str(self.data / "target.fa"),
                            target_pdb_filepath=str(self.data / "target.pdb"),
                            target_interface_residues={"hotspot": []})
        self.set_chains({"A": "ACD", "B": "FGHY", "C": "KLMNP"})
        self.results = self.root / "results"
        self.out = self.results / "bridging_success"
        self.names = {}
        self.cluster_calls = []

    def set_chains(self, chains):
        self.chains = chains
        targets = {c: s for c, s in chains.items() if c != "A"}
        self.query = ":".join(chains.values())
        Path(self.problem["target_fasta_filepath"]).write_text(f">{self.key}\n" + ":".join(targets.values()) + "\n")
        write_pdb(Path(self.problem["target_pdb_filepath"]), targets)
        self.problem["source_chain_by_target"] = {c: c.lower() for c in targets}
        (self.data / "problems" / (self.key + ".json")).write_text(json.dumps(self.problem))
        self.gen = self.pdbs / (self.domain + ".pdb")
        write_pdb(self.gen, chains)

    def register(self, index=0):
        name = f"{self.domain}-resample_{index}"
        self.names[name] = self.query
        (self.structures / "input.fasta").write_text("".join(f">{n}\n{s}\n" for n, s in self.names.items()))
        return name

    def prediction(self, *, index=0, rank=1, model=1, minima=None, ptm=0.9,
                   order=None, shifts=None, transform=False, numbers=None):
        name = self.register(index)
        directory = self.structures / name
        directory.mkdir(exist_ok=True)
        tag = f"rank_{rank:03d}_alphafold2_multimer_v3_model_{model}_seed_000"
        pdb = directory / f"unrelaxed_{tag}.pdb"
        scores = directory / f"scores_{tag}.json"
        order = order or list(self.chains)
        ids = {chr(65+i): canonical for i, canonical in enumerate(order)}
        sequences = {pid: self.chains[cid] for pid, cid in ids.items()}
        write_pdb(pdb, sequences, ids=ids, shifts=shifts, transform=transform, numbers=numbers)
        total = sum(map(len, sequences.values()))
        pae = np.full((total, total), 15.)
        start = 0
        records = []
        for pid, canonical in ids.items():
            seq = sequences[pid]
            records.append(dict(id=pid, sequence=seq, start=start, stop=start+len(seq),
                                template_hits=[] if canonical == "A" else ["temp_" + canonical],
                                templated_residues=0 if canonical == "A" else len(seq),
                                templated_atoms=0 if canonical == "A" else len(seq)*4))
            if canonical != "A":
                forward, reverse = (minima or {}).get(canonical, (1., 4.))
                pae[0, start], pae[start, 1] = forward, reverse
            start += len(seq)
        scores.write_text(json.dumps(dict(pae=pae.tolist(), plddt=[91]*total, ptm=.99, iptm=.9,
                                          per_chain_ptm={c: ptm for c in sequences})))
        manifest = directory / "bridging_provenance.json"
        artifacts = json.loads(manifest.read_text())["artifacts"] if manifest.exists() else {}
        artifacts.update({p.name: bridge_batch.digest(p) for p in (pdb, scores)})
        manifest.write_text(json.dumps(dict(
            schema=1, sample=name, versions=bridge_batch.AUDITED_VERSIONS, backend="subprocess",
            ptm_source="colabfold_extra_ptm", query_only=True, zero_initial_positions=True,
            settings=dict(model_type="alphafold2_multimer_v3", rank_by="multimer", msa_mode="single_sequence",
                          use_templates=True, initial_guess=None, calc_extra_ptm=True),
            template_sha256=bridge_batch.digest(self.problem["target_pdb_filepath"]),
            template_mask_module_sha256=bridge_batch.MASK_MODULE_SHA256, artifacts=artifacts, chains=records)))
        return pdb, scores, manifest

    def compile(self, pdb):
        binder._init_binder_worker("binder", str(self.data), "colabfold", "template", self.names,
                                   self.problem, self.pdbs, bridging=True, bridge_only=True)
        return binder._compile_binder_design(str(pdb))[0]

    def mock_foldseek(self, cmd):
        args = shlex.split(cmd)
        self.assertEqual(args[:2], ["foldseek", "easy-cluster"])
        directory, prefix = Path(args[2]), args[3]
        names = []
        for pdb in sorted(directory.glob("*.pdb")):
            self.assertEqual(list(bridging.residues_by_chain(pdb)), ["A"])
            names.append(pdb.stem)
        self.cluster_calls.append((directory.parent.name, float(args[-1]), names))
        Path(prefix + "_cluster.tsv").write_text("".join(f"{n}\t{n}\n" for n in names))

    def reduce(self):
        with patch.dict(os.environ, GENIE3_BINDER_REDUCER_NPROC="1"), \
             patch.object(Reducer, "_run_command", side_effect=self.mock_foldseek), \
             patch.object(binder, "assign_secondary_structure", return_value={}):
            return run_evaluation(config_path=str(self.config), reduce=True)

    @staticmethod
    def update(path, **changes):
        obj = json.loads(path.read_text())
        obj.update(changes)
        path.write_text(json.dumps(obj))


class CoreTests(Fixture):
    def test_directional_blocks_and_failed_second_target(self):
        pdb, scores, manifest = self.prediction(minima={"B": (7, .4), "C": (2, 4)})
        obj = json.loads(scores.read_text())
        obj["pae"][4][8] = .01  # target B to C
        scores.write_text(json.dumps(obj))
        receipt = json.loads(manifest.read_text())
        receipt["artifacts"][scores.name] = bridge_batch.digest(scores)
        manifest.write_text(json.dumps(receipt))
        row = self.compile(pdb)
        self.assertTrue(row["bridging_valid"], row)
        pairs = json.loads(row["per_target"])
        self.assertEqual((pairs["B"]["forward"], pairs["B"]["reverse"], pairs["B"]["minimum"]), (7, .4, .4))
        self.assertFalse(pairs["C"]["passes"])
        self.assertEqual(row["max_target_min_interface_pae"], 2)
        self.assertFalse(row["all_target_interfaces_pass"])

    def test_three_unequal_targets_reordered_and_numbered(self):
        self.set_chains({**self.chains, "D": "ST"})
        order = ["A", "C", "D", "B"]
        numbers = {chr(65+i): [100 + 2*j for j in range(len(self.chains[c]))] for i, c in enumerate(order)}
        pdb, _, _ = self.prediction(order=order, numbers=numbers, minima={"B": (3, .5), "C": (1.2, 5)})
        row = self.compile(pdb)
        self.assertTrue(row["bridging_criteria_pass"], row)
        pair = json.loads(row["per_target"])
        self.assertEqual((pair["B"]["predicted_chain"], pair["B"]["pae_start"], pair["B"]["pae_stop"]), ("D", 10, 14))
        self.assertEqual(pair["B"]["source_chain"], "b")
        self.assertAlmostEqual(row["bridging_complex_scrmsd"], 0)
        self.assertEqual(len(json.loads(row["predicted_contacts"])), 6)

    def test_missing_generated_or_predicted_target(self):
        pdb, _, _ = self.prediction()
        write_pdb(self.gen, {"A": "ACD", "B": "FGHY"})
        self.assertIn("generated chain", self.compile(pdb)["bridging_reason"])
        write_pdb(self.gen, self.chains)
        write_pdb(pdb, {"A": "ACD", "B": "FGHY"})
        self.assertIn("predicted chain", self.compile(pdb)["bridging_reason"])

    def test_binder_identity_for_ptm_axes_and_export(self):
        pdb, scores, manifest = self.prediction(order=["C", "A", "B"])
        data = json.loads(scores.read_text())
        data["per_chain_ptm"] = {"A": .2, "B": .9, "C": .3}
        pae = np.full((12, 12), 16.)
        pae[5, 0] = 1.2
        pae[8, 6] = .9
        data["pae"] = pae.tolist()
        scores.write_text(json.dumps(data))
        receipt = json.loads(manifest.read_text())
        receipt["artifacts"][scores.name] = bridge_batch.digest(scores)
        manifest.write_text(json.dumps(receipt))
        row = self.compile(pdb)
        self.assertTrue(row["bridging_criteria_pass"], row)
        self.assertEqual(row["predicted_binder_chain"], "B")
        self.assertEqual(row["bridging_binder_ptm"], .9)
        self.assertEqual(row["max_target_min_interface_pae"], 1.2)
        for sub in ["successful_complexes", "successful_incomplex_binders"]:
            (self.out / sub).mkdir(parents=True)
        binder.BinderReducer._export_structures(pd.DataFrame([row]), self.out, mapped_binder=True)
        exported = next((self.out / "successful_incomplex_binders").glob("*.pdb"))
        self.assertEqual(list(bridging.residues_by_chain(exported)), ["B"])

    def test_unresolved_template_gaps(self):
        self.set_chains({"A": "ACD", "B": "SFGHY", "C": "KLMNP"})
        pdb, _, _ = self.prediction()
        for path in (Path(self.problem["target_pdb_filepath"]), self.gen):
            lines = path.read_text().splitlines()
            path.write_text("\n".join(l for l in lines if not (
                l.startswith("ATOM") and l[21] == "B" and int(l[22:26]) in (1, 4))) + "\n")
        manifest = pdb.with_name("bridging_provenance.json")
        self.update(manifest, template_sha256=bridge_batch.digest(self.problem["target_pdb_filepath"]))
        row = self.compile(pdb)
        self.assertTrue(row["bridging_valid"], row)
        self.assertAlmostEqual(row["bridging_complex_scrmsd"], 0)
        self.assertEqual(json.loads(row["per_target"])["B"]["matched_target_ca"], 3)

    def test_repeated_sequence_without_copy_evidence(self):
        self.set_chains({**self.chains, "C": self.chains["B"]})
        pdb, _, manifest = self.prediction()
        records = json.loads(manifest.read_text())["chains"]
        for record in records:
            record["template_hits"] = []
        self.update(manifest, chains=records)
        self.assertIn("ambiguous", self.compile(pdb)["bridging_reason"])

    def test_ambiguous_binder(self):
        self.set_chains({**self.chains, "B": self.chains["A"]})
        pdb, _, _ = self.prediction()
        self.assertIn("ambiguous", self.compile(pdb)["bridging_reason"])

    def test_invalid_pae_or_missing_score(self):
        for value in (float("nan"), float("inf"), -1, "x"):
            with self.subTest(value=value):
                pdb, scores, _ = self.prediction()
                data = json.loads(scores.read_text())
                data["pae"][0][0] = value
                scores.write_text(json.dumps(data))
                self.assertFalse(self.compile(pdb)["bridging_valid"])
        self.update(scores, pae=[[1]])
        self.assertIn("dimensions", self.compile(pdb)["bridging_reason"])
        scores.unlink()
        self.assertIn("FileNotFound", self.compile(pdb)["bridging_reason"])

    def test_untrusted_ptm_and_changed_scores(self):
        pdb, scores, manifest = self.prediction()
        self.assertEqual(self.compile(pdb)["ptm_provenance"], "colabfold_extra_ptm")
        manifest.unlink()
        self.assertFalse(self.compile(pdb)["bridging_valid"])
        self.prediction()
        self.update(manifest, backend="streamlined")
        self.assertFalse(self.compile(pdb)["bridging_valid"])
        self.prediction()
        self.update(scores, ptm=.01)
        self.assertIn("digest", self.compile(pdb)["bridging_reason"])
        for val in (None, True, float("nan"), 1.2):
            pdb, _, _ = self.prediction(ptm=val)
            self.assertIn("invalid binder pTM", self.compile(pdb)["bridging_reason"])

    def test_missing_templating_or_different_axis(self):
        pdb, _, manifest = self.prediction()
        records = json.loads(manifest.read_text())["chains"]
        records[1]["template_hits"] = ["temp_C"]
        self.update(manifest, chains=records)
        self.assertIn("incorrect template", self.compile(pdb)["bridging_reason"])
        records[1]["stop"] += 1
        self.update(manifest, chains=records)
        self.assertIn("axis mismatch", self.compile(pdb)["bridging_reason"])

    def test_inclusive_boundaries_and_immediate_neighbors(self):
        cases = [(2.5, .8, 1.5, True), (np.nextafter(2.5, 3), .8, 1.5, False),
                 (2.5, np.nextafter(.8, 0), 1.5, False), (2.5, .8, np.nextafter(1.5, 2), False)]
        for rms, ptm, pae, passed in cases:
            with self.subTest(rms=rms, ptm=ptm, pae=pae):
                pdb, _, _ = self.prediction(ptm=ptm, minima={"C": (pae, 3)})
                with patch.object(bridging, "geometry", return_value=(rms, {"B": {}, "C": {}})):
                    self.assertEqual(self.compile(pdb)["bridging_criteria_pass"], passed)

    def test_protocol_flags(self):
        for changes in (dict(query_only=False), dict(zero_initial_positions=False), dict(ptm_source="global")):
            pdb, _, manifest = self.prediction()
            self.update(manifest, **changes)
            self.assertFalse(self.compile(pdb)["bridging_valid"])


class GeometryTests(Fixture):
    def test_rigid_transform(self):
        pdb, _, _ = self.prediction(transform=True)
        row = self.compile(pdb)
        self.assertAlmostEqual(row["bridging_complex_scrmsd"], 0, places=5)
        for pair in json.loads(row["per_target"]).values():
            self.assertAlmostEqual(pair["pair_scrmsd"], 0, places=5)
            self.assertAlmostEqual(pair["target_aligned_binder_rmsd"], 0, places=5)

    def test_move_one_target(self):
        pdb, _, _ = self.prediction(shifts={"C": [5, 0, 0]})
        pairs = json.loads(self.compile(pdb)["per_target"])
        self.assertAlmostEqual(pairs["C"]["target_aligned_binder_rmsd"], 5, places=5)
        self.assertGreater(pairs["C"]["pair_scrmsd"], 0)
        self.assertAlmostEqual(pairs["B"]["pair_scrmsd"], 0)
        self.assertAlmostEqual(pairs["B"]["target_aligned_binder_rmsd"], 0)

    def test_move_binder(self):
        pdb, _, _ = self.prediction(shifts={"A": [0, 3, 4]})
        for pair in json.loads(self.compile(pdb)["per_target"]).values():
            self.assertAlmostEqual(pair["target_aligned_binder_rmsd"], 5, places=5)
            self.assertGreater(pair["pair_scrmsd"], 0)

    def test_degenerate_target_fit_and_contacts(self):
        self.set_chains({"A": "ACD", "B": "F", "C": "K"})
        pdb, _, _ = self.prediction(shifts={"C": [0, 0, -3]})
        row = self.compile(pdb)
        c = json.loads(row["predicted_contacts"])["B-C"]
        self.assertEqual((c["residue_pairs"], c["residues_first"], c["residues_second"]), (1, 1, 1))
        self.assertAlmostEqual(c["min_distance"], 5)
        pair = json.loads(row["per_target"])["B"]
        self.assertIsNone(pair["target_aligned_binder_rmsd"])
        self.assertIn("noncollinear", pair["alignment_reason"])


class WorkflowTests(Fixture):
    def test_ranks_resamples_and_missing_top(self):
        self.prediction(minima={"C": (5, 9)})
        self.prediction(rank=2, model=2)
        self.prediction(index=1, minima={"B": (4, 8)})
        self.prediction(index=2, rank=2)
        self.prediction(index=3)
        self.prediction(index=4)[1].unlink()
        self.prediction(index=5)
        self.prediction(index=5, model=2)
        result = self.reduce()
        df = pd.read_csv(self.out / "evaluations.csv")
        self.assertEqual(df.status.tolist(), ["failed", "failed", "unevaluable", "success", "unevaluable", "unevaluable"])
        self.assertIn("missing rank 1", df.bridging_reason[2])
        self.assertIn("multiple rank 1", df.bridging_reason[5])
        name = self.domain + "-resample_3"
        self.assertEqual(list((self.out / "successful_complexes").glob("*.pdb")), [self.out / "successful_complexes" / (name + ".pdb")])
        self.assertEqual([t for label, t, names in self.cluster_calls if label == "bridging_success" and names == [name]], [.5, .6, .8])
        cluster = pd.read_csv(self.out / "successful_incomplex_binders_cluster.csv")
        self.assertEqual(cluster.domain.tolist(), [self.domain])
        self.assertEqual(pd.read_csv(self.out / "predictions.csv").shape[0], 8)
        summary = {s.label: s for s in result.summary.success_summaries}
        self.assertEqual(summary["bridging_successes"].unique_tm_0_6, 1)
        self.assertTrue((self.out / "v1.done").exists())

    def test_v0_and_empty_success(self):
        self.prediction(minima={"B": (1, 6), "C": (3, 7)})
        self.prediction(index=1, ptm=.8, minima={"C": (3, 4)})
        self.reduce()
        self.assertEqual(len(pd.read_csv(self.out / "success_info.csv")), 0)
        self.assertTrue(pd.read_csv(self.out / "successful_incomplex_binders_cluster.csv").empty)
        v0 = pd.read_csv(self.results / "v0_success" / "success_info.csv")
        self.assertEqual(v0.name.tolist(), [self.domain + "-resample_0"])
        self.assertEqual(v0.min_interface_pae.tolist(), [1.])

    def test_conventional_then_rescore(self):
        pdb, _, _ = self.prediction()
        cfg = yaml.safe_load(self.config.read_text())
        cfg["evaluation"]["reduction"]["bridging"] = False
        self.config.write_text(yaml.safe_dump(cfg))
        self.reduce()
        self.assertFalse(self.out.exists())
        old = {p: p.read_bytes() for p in self.results.rglob("*") if p.is_file()}
        cfg["evaluation"]["reduction"]["bridging"] = True
        self.config.write_text(yaml.safe_dump(cfg))
        with patch.object(Runner, "evaluate", side_effect=AssertionError("rescore ran inference")):
            self.reduce()
            self.reduce()
        self.assertEqual(old, {p: p.read_bytes() for p in old})
        self.assertTrue(pd.read_csv(self.out / "evaluations.csv").bridging_success[0])
        self.assertTrue(pdb.exists())

    def test_missing_all_ranked_files(self):
        self.register()
        self.reduce()
        self.assertEqual(pd.read_csv(self.out / "evaluations.csv").status.tolist(), ["unevaluable"])
        self.assertTrue(pd.read_csv(self.out / "predictions.csv").empty)

    def test_historical_ptm_never_published_as_verified(self):
        _, _, manifest = self.prediction()
        manifest.unlink()
        self.reduce()
        for table in ("predictions.csv", "evaluations.csv"):
            df = pd.read_csv(self.out / table)
            self.assertTrue(df.binder_ptm.isna().all())
            self.assertEqual(df.ptm_provenance.tolist(), ["unverified"])
        self.assertFalse(pd.read_csv(self.results / "v0_success/success_info.csv").empty)

    def test_hotspot_diagnostic(self):
        self.problem["target_interface_residues"] = {"hotspot": ["C2"]}
        self.set_chains(self.chains)
        self.prediction()
        self.reduce()
        self.assertEqual(pd.read_csv(self.out / "success_info.csv").bridging_hotspot_coverage.tolist(), [0.])
        self.assertTrue(pd.read_csv(self.results / "v0_success/success_info.csv").empty)

    def test_cli_reduce_summary_and_status(self):
        self.prediction(ptm=.5)
        cli = str(Path(sys.executable).with_name("genie3"))
        cli_env = {**os.environ, "GENIE3_BINDER_REDUCER_NPROC": "1"}
        proc = subprocess.run([cli, "evaluate", "-c", str(self.config), "--reduce", "--log-dir",
                               str(self.tmp / "logs")], capture_output=True, text=True, env=cli_env)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Bridging successes", proc.stdout + proc.stderr)
        proc = subprocess.run([cli, "status", "-c", str(self.config)], capture_output=True, text=True)
        self.assertIn("complete (reduce done)", proc.stdout)

    def test_shard_sanitization_and_retry(self):
        orig = self.gen.read_bytes()
        shard = create_eval_shard_dir(self.root, 0, 1)
        link = shard / "pdbs" / self.gen.name
        self.assertTrue(link.is_symlink())
        private = shard / "evaluation_pdbs" / self.gen.name
        Runner().sanitize(str(shard), False)
        self.assertTrue(link.is_symlink())
        self.assertFalse(private.is_symlink())
        Runner().split(str(shard), 1, False)
        self.assertEqual((shard / "devices/device_0/pdbs" / self.gen.name).read_bytes(), private.read_bytes())
        self.assertEqual(self.gen.read_bytes(), orig)
        self.assertNotEqual(private.read_bytes(), orig)
        (shard / "structures").mkdir()
        (shard / "structures/input.fasta").write_text(">sample\nAAA\n")
        write_eval_shard_marker(self.root, 0, 1)
        merge_eval_shard_outputs(self.root, 1)
        merge_eval_shard_outputs(self.root, 1)
        self.assertEqual((self.root / "evaluation_pdbs" / self.gen.name).read_bytes(), private.read_bytes())
        self.assertEqual((self.structures / "input.fasta").read_text(), ">sample\nAAA\n")

    def test_hyphenated_ids(self):
        self.register()
        self.assertEqual(parse_problem_name_from_fasta(self.structures / "input.fasta"), self.key)
        self.assertEqual(generation_name("long-resample_1-abc_0-resample_181"), "long-resample_1-abc_0")
        self.assertEqual(generation_name("simple_4-resample_0"), "simple_4")
        self.assertEqual(generation_name("a-b"), "a-b")


class PreparationTests(Fixture):
    def test_benchmark_adapter_maps_source_to_canonical_without_editing_inputs(self):
        path = Path(__file__).resolve().parents[1] / "examples/bridging_binders/prepare.py"
        spec = importlib.util.spec_from_file_location("prepare_benchmark", path)
        prepare = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(prepare)
        source = self.tmp / "source.pdb"
        write_pdb(source, {"K": "FGHY", "A": "KLMNP"})
        fastas = []
        for cid, seq in (("K", "FGHY"), ("A", "KLMNP")):
            fasta = self.tmp / (cid + ".fa")
            fasta.write_text(f">{cid}\n{seq}\n")
            fastas.append(str(fasta))
        problem = dict(key=self.key, target_pdb_filepath=str(source), target_fasta_filepath_by_chain=fastas,
                       target_chain_and_residues=["K1-4", "A1-5"],
                       target_interface_residues={"hotspot": ["K3", "A1"]})
        source_before, gen_before = source.read_bytes(), self.gen.read_bytes()
        dataset = self.tmp / "prepared"
        with patch.object(prepare, "BENCH", self.tmp):
            (self.tmp / "output").symlink_to(self.root.parent)
            report = prepare.prepare_problem(problem, dataset, self.tmp / "eval")
        self.assertEqual(report["hotspots"], ["B3", "C1"])
        self.assertEqual(report["hotspot_mapping"][0], {"canonical": "B3", "source": "K3", "aa": "H"})
        meta = json.loads((dataset / "problems" / (self.key + ".json")).read_text())
        targets, _, mapping, _, _ = bridging.target_context(meta)
        self.assertEqual(mapping, {"B": "K", "C": "A"})
        self.assertEqual(targets, {"B": "FGHY", "C": "KLMNP"})
        self.assertEqual((source.read_bytes(), self.gen.read_bytes()), (source_before, gen_before))


class ReceiptTests(Fixture):
    def test_subprocess_hooks_and_organization(self):
        # ColabFold owns the feature builders, ranking and raw files. Exercise both
        # hooks with its published signatures, through to the actual Genie3 compiler.
        pdb, scores, old_receipt = self.prediction()
        receipt = json.loads(old_receipt.read_text())
        name, raw = pdb.parent.name, self.structures
        files = []
        for path in (pdb, scores):
            dst = raw / (name + "_" + path.name)
            path.rename(dst)
            files.append(dst)
        old_receipt.unlink()
        pdb.parent.rmdir()
        (raw / "templates").mkdir()
        shutil.copyfile(self.problem["target_pdb_filepath"], raw / "templates/temp.pdb")
        (raw / "config.json").write_text(json.dumps(receipt["settings"]))
        seqs = list(self.chains.values())
        names = {"A": [], "B": ["temp_B"], "C": ["temp_C"]}
        hits = {"template_domain_names": [b"temp_C", b"temp_B"]}
        aa = np.array(["ARNDCQEGHILKMFPSTWYVX".index(x) for x in "".join(seqs)])
        mask = np.ones((1, len(aa), 37))
        mask[:, :len(seqs[0]), :] = 0
        features = dict(asym_id=np.repeat([1, 2, 3], list(map(len, seqs))),
                        aatype=aa, msa=aa[None], msa_mask=np.ones((1, len(aa))),
                        template_all_atom_mask=mask, all_atom_positions=np.zeros((len(aa), 37, 3)))

        def build(query_seqs_unique, unpaired_msa, paired_msa, template_features):
            self.assertEqual([list(x["template_domain_names"]) for x in template_features],
                             [[b"none"], [b"temp_B"], [b"temp_C"]])
            return features, names

        def predict(prefix, result_dir, feature_dict, calc_extra_ptm):
            return {"result_files": files}

        def main():
            built, ids = batch.generate_input_feature(seqs, [">query\n" + seq for seq in seqs],
                                                      None, [hits]*3)
            (raw / (name + "_template_domain_names.json")).write_text(json.dumps(ids))
            batch.predict_structure(name, raw, built, calc_extra_ptm=True)

        batch = SimpleNamespace(generate_input_feature=build, predict_structure=predict, main=main,
                                mk_mock_template=lambda seq: {"template_domain_names": [b"none"]})
        with patch.dict(sys.modules, colabfold=SimpleNamespace(batch=batch)), \
             patch.object(sys, "argv", ["bridge_batch", str(raw / "input.fasta"), str(raw)]), \
             patch.object(bridge_batch, "version", side_effect=bridge_batch.AUDITED_VERSIONS.get), \
             patch.object(bridge_batch, "find_spec", return_value=SimpleNamespace(origin=__file__)), \
             patch.object(bridge_batch, "MASK_MODULE_SHA256", bridge_batch.digest(__file__)), \
             patch.object(bridging, "MASK_MODULE_SHA256", bridge_batch.digest(__file__)):
            bridge_batch.main()
            from genie3.evaluation.model.fold.colabfold import ColabFoldHandler
            handler = ColabFoldHandler(version="binder", mode="template", datadir=self.data, preload=False)
            handler._organize_structure_output(str(raw))
            row = self.compile(pdb)
            self.assertTrue(row["bridging_criteria_pass"], row)
            self.assertEqual(json.loads(old_receipt.read_text())["artifacts"], receipt["artifacts"])


class FeatureTests(unittest.TestCase):
    def test_shared_db_hit_selection(self):
        features = {"template_domain_names": [b"temp_C", b"temp_B"], "mask": [3, 2]}
        mock = lambda seq: {"mask": [0]}
        selected = bridge_batch.select_templates(["GG", "AB", "AC"], [features]*3,
                                                 {"B": "AB", "C": "AC"}, mock)
        self.assertEqual([list(row["mask"]) for row in selected], [[0], [2], [3]])
        selected = bridge_batch.select_templates(["GG", "AB"], [features]*2, {"B": "AB", "C": "AB"}, mock)
        self.assertEqual(selected, [{"mask": [0]}, {"mask": [0]}])

    def test_feature_axes_query_and_initialization(self):
        aa = np.array([0, 1, 2, 3, 4])
        tpl = np.zeros((1, 5, 37))
        tpl[:, 2:, 1] = 1
        features = dict(asym_id=np.array([1, 1, 2, 2, 2]), aatype=aa,
                        msa=np.stack([aa, [21, 21, 2, 3, 4]]), msa_mask=np.ones((2, 5)),
                        template_all_atom_mask=tpl, all_atom_positions=np.zeros((5, 37, 3)))
        names = {"A": [], "B": ["temp_B"]}
        result = bridge_batch.inspect_features(features, names)
        self.assertEqual((result["chains"][1]["sequence"], result["chains"][1]["start"]), ("NDC", 2))
        self.assertTrue(result["query_only"])
        self.assertTrue(result["zero_initial_positions"])
        self.assertEqual([r["templated_residues"] for r in result["chains"]], [0, 3])
        features["msa"][0, 0] = 7
        features["all_atom_positions"][0, 0, 0] = 1
        result = bridge_batch.inspect_features(features, names)
        self.assertFalse(result["query_only"])
        self.assertFalse(result["zero_initial_positions"])


if __name__ == "__main__":
    unittest.main()
