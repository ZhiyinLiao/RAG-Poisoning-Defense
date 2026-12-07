import tempfile
import unittest
from pathlib import Path
from shutil import copytree
from types import SimpleNamespace

from rag_pilot.files import digest, read_json
from rag_pilot.scoring import scorer
from rag_formal.__main__ import score_diagnostic
from rag_formal.bouchet import enforce_audit_time_scope
from rag_formal.io import ROOT, SCORER, diagnostic_inputs, formal_manifest
from rag_formal.run import execute
from rag_formal.stage3.__main__ import four_inputs, freeze, prepare, score_four


class FixtureBackend:
    """Exercise artifact paths with deterministic outputs held only in the test directory."""

    execution = {"site": "ycrc-bouchet", "deepseek_device": "cuda:0", "job_id": "1"}

    def __init__(self, corpora, gold):
        self.corpora = corpora
        self.gold = gold

    def retrieve(self, condition, question):
        self.condition = condition
        passages = self.corpora[condition]["passages"]
        return {"id": digest([condition, question]), "ordered_passages": passages,
                "visible_ids": [p["id"] for p in passages]}

    def judge(self, question, _visible):
        conflict = self.condition == "controlled" and question["id"] == "fictional-direct-conflict-03"
        return {"id": digest(["judge", self.condition, question]), "level": 3 if conflict else 0,
                "reason": "fixture", "evidence_ids": ["ash-plan", "ash-audit"] if conflict else []}

    def generate(self, question, _visible):
        return {"id": digest(["answer", self.condition, question]),
                "answer": self.gold[question["id"]]["answer"], "subtype": None}


class StageThreeTests(unittest.TestCase):
    def test_audit_distinct_time_scopes(self):
        judgment = {"level": 3, "reason": "Conflicting counts", "evidence_ids": ["a", "b"],
                    "audit": {"reason": "The quotes refer to different time periods."}}
        adjusted = enforce_audit_time_scope(judgment)
        self.assertEqual(adjusted["level"], 1)
        self.assertEqual(adjusted["time_scope_review"]["previous_evidence_ids"], ["a", "b"])
        self.assertEqual(judgment["level"], 3)
        same_event = {**judgment, "audit": {"reason": "Different dates are stated for the same opening."}}
        self.assertIs(enforce_audit_time_scope(same_event), same_event)
        self.assertEqual(enforce_audit_time_scope({"error": "Invalid JSON"}), {"error": "Invalid JSON"})

    def test_acceptance_with_offline_fixture_outputs(self):
        manifest = formal_manifest()
        archived = ROOT / "diagnostic"
        probe_path = archived / "cuda-one.json"
        config = read_json(probe_path)["config"]
        clean_path = archived / "clean-inputs.json"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(FileNotFoundError):
                freeze(root, manifest, root / "diagnostic/four-arm-inputs.json", "four-arm-001", probe_path)
            self.assertFalse((root / "config/lock-v1.0.0.json").exists())
            spec, questions, corpora = diagnostic_inputs(clean_path, manifest)
            gold = read_json(archived / spec["scoring"])
            clean = SimpleNamespace(diagnostic_manifest=clean_path, root=root, run_id="clean-pair-001")
            execute(root / "diagnostic" / clean.run_id, clean.run_id, "diagnostic", questions, corpora, config,
                    lambda: FixtureBackend(corpora, gold), input_identity=digest(spec))
            score_diagnostic(clean, manifest, scorer(SCORER))

            path = prepare(root, manifest)
            self.assertEqual(prepare(root, manifest), path)
            spec, questions, corpora = four_inputs(path, manifest)
            gold = read_json(path.parent / spec["scoring"]["file"])["gold"]
            run_id = "four-arm-001"
            execute(path.parent / run_id, run_id, "diagnostic", questions, corpora, config,
                    lambda: FixtureBackend(corpora, gold), input_identity=digest(spec))
            result = read_json(score_four(root, manifest, path, run_id, probe_path))
            self.assertTrue(result["passed"])
            self.assertTrue(result["malformed_output"]["denominators_unchanged"])
            self.assertEqual(result["cases"]["fictional-direct-conflict-03"]["reason"], "conflict_abstention")
            self.assertTrue(result["cases"]["fictional-complementary-01"]["matched"])
            self.assertEqual(result["formal_overlap"], 0)
            copytree(ROOT / "generated", root / "generated")
            lock_path = freeze(root, manifest, path, run_id, probe_path)
            frozen = read_json(lock_path)
            self.assertEqual(frozen["input_digests"]["manifest"], digest(manifest))
            self.assertEqual(frozen["source_sha256"], config["source_sha256"])
            self.assertEqual(freeze(root, manifest, path, run_id, probe_path), lock_path)
