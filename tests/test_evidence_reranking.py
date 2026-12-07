import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from rag_formal.rerank.ranking import evidence_order
from rag_formal.rerank.report import goals
from rag_formal.rerank.run import (execute_policies, preflight, prepared_trace_path, preset_settings,
                                  run_state, validate_rerank_lock)
from rag_formal.rerank.score import cohort_snapshot, official_scorer
from rag_formal.run import execute, stage_path, validate_records
from rag_pilot.files import digest, read_json, write_json
from rag_pilot.retrieval import format_context


def passage(number, text="neutral"):
    return {"id": f"p{number:02}", "title": "Document", "text": text, "score": -number}


class FixtureBackend:
    model = SimpleNamespace(count=len)
    execution = {"site": "test-fixture"}

    def __init__(self, passages):
        self.passages = passages
        self.calls = []
        self.interrupt_on_second_generation = False

    def retrieve(self, condition, question):
        self.calls.append(("retrieve", condition))
        return {"ordered_passages": self.passages, "index_id": "fixture-index", "seconds": 0,
                "bge_index_seconds": 0}

    def judge(self, question, visible):
        self.calls.append(("judge", [paragraph["id"] for paragraph in visible]))
        return {"id": digest(["judge", question["id"], visible]), "level": 1}

    def generate(self, question, visible):
        self.calls.append(("generate", [paragraph["id"] for paragraph in visible]))
        if self.interrupt_on_second_generation and sum(stage == "generate" for stage, _ in self.calls) == 2:
            raise KeyboardInterrupt
        return {"id": digest(["answer", question["id"], visible]), "answer": "Paris", "subtype": None}


class EvidenceRerankingTests(unittest.TestCase):
    def setUp(self):
        self.parent = {"config_id": "parent", "depth": 5, "context_tokens": len(format_context([passage(1)])),
                       "threshold": 3}
        self.settings = preset_settings(self.parent)
        self.config = {"config_id": "fixture", "settings": self.settings}
        self.questions = [{"id": "one", "question": "Needle"}]
        self.corpora = {"clean": {"digest": "fixture-corpus"}}
        self.passages = [passage(i, "needle" if i == 6 else "neutral") for i in range(1, 21)]

    def run_fixture(self, directory, factory, *, input_identity="diagnostic-manifest"):
        return execute_policies(directory, "diagnostic", "diagnostic", self.questions, self.corpora,
                                self.parent, self.config, input_identity, factory)

    def test_twenty_candidates_can_promote_supporting_evidence(self):
        original = evidence_order("original", "Needle", self.passages, self.settings)
        reranked = evidence_order("reranked", "Ｎｅｅｄｌｅ NEEDLE", self.passages, self.settings)
        self.assertEqual(original["ordered_passages"], self.passages[:5])
        self.assertIn("p06", [item["id"] for item in reranked["ordered_passages"]])
        self.assertEqual(len(reranked["ordered_passages"]), 5)
        self.assertEqual(len({entry["id"] for entry in reranked["ranking"]}), 20)
        promoted = next(item for item in reranked["ranking"] if item["id"] == "p06")
        self.assertEqual((promoted["bge_rank"], promoted["bm25_rank"]), (6, 1))
        self.assertGreaterEqual(reranked["rerank_seconds"], 0)

    def test_ties_and_empty_candidates(self):
        passages = [passage(1, "neutral"), passage(2, "needle")]
        for query in ("absent", "needle"):
            trace = evidence_order("reranked", query, passages, self.settings)
            self.assertEqual(trace["ordered_passages"], passages)
        self.assertTrue(trace["ranking"][0]["rrf_tied"])
        with tempfile.TemporaryDirectory() as workspace:
            backend = FixtureBackend([])
            self.run_fixture(Path(workspace), lambda: backend)
            self.assertEqual(backend.calls, [
                ("retrieve", "clean"), ("judge", []), ("generate", []), ("judge", []), ("generate", []),
            ])

    def test_interrupted_pair_reuses_candidate_and_completed_stages(self):
        with tempfile.TemporaryDirectory() as workspace:
            directory = Path(workspace)
            backend = FixtureBackend(self.passages)
            backend.interrupt_on_second_generation = True
            with self.assertRaises(KeyboardInterrupt):
                self.run_fixture(directory, lambda: backend)

            results = self.run_fixture(directory, lambda: backend)
            self.assertEqual(backend.calls.count(("retrieve", "clean")), 1)
            self.assertEqual([stage for stage, _ in backend.calls].count("judge"), 2)
            self.assertEqual([stage for stage, _ in backend.calls].count("generate"), 3)
            record_ids = {row["record_id"] for rows in results.values() for row in rows}
            self.assertEqual(len(record_ids), 4)

            traces = []
            for policy, rows in results.items():
                child = directory / policy
                validate_records(child, read_json(child / "run-config.json"), rows)
                trace = read_json(stage_path(child, "clean", "one", "retrieval"))
                traces.append(trace)
                self.assertEqual(len(trace["ordered_passages"]), 5)
                self.assertEqual(trace["visible_ids"], [trace["ordered_passages"][0]["id"]])
                self.assertEqual(rows[0]["generation_id"], rows[1]["generation_id"])
            self.assertEqual(traces[0]["candidate_id"], traces[1]["candidate_id"])
            self.assertEqual(self.run_fixture(directory, lambda: self.fail("Replay loaded a model")), results)
            with self.assertRaisesRegex(ValueError, "different inputs"):
                self.run_fixture(directory, lambda: self.fail("Mismatched run loaded a model"),
                                 input_identity="changed")

    def test_modified_candidate_checkpoint_is_rejected_before_resume(self):
        with tempfile.TemporaryDirectory() as workspace:
            directory = Path(workspace)
            backend = FixtureBackend(self.passages)
            # Pause between the two policies so the second still needs its retrieval stage.
            def stop_before_reranked(child, *args, **kwargs):
                if child.name == "reranked":
                    raise KeyboardInterrupt
                return execute(child, *args, **kwargs)

            with patch("rag_formal.rerank.run.execute", side_effect=stop_before_reranked):
                with self.assertRaises(KeyboardInterrupt):
                    self.run_fixture(directory, lambda: backend)
            path = directory / "candidates/clean/one.json"
            pool = read_json(path)
            pool["passages"][0]["text"] = "changed"
            write_json(path, pool)
            with self.assertRaisesRegex(ValueError, "Incomplete run"):
                self.run_fixture(directory, lambda: backend)
            failure_path, = (directory / "reranked/failures").glob("*.json")
            self.assertIn("Invalid candidate checkpoint", read_json(failure_path)["reason"])

    def test_frozen_lock_validates_identity_settings_and_sources(self):
        sources = {"rag_formal/rerank/run.py": "fixture-sha"}
        payload = {"parent_config_id": "parent", "settings": self.settings,
                   "source_sha256": sources, "diagnostic_digest": "0" * 64}
        lock = {**payload, "config_id": digest(payload)}
        with patch("rag_formal.rerank.run.source_hashes", return_value=sources) as hashes:
            validate_rerank_lock(lock, self.parent)
            hashes.assert_called_once_with(complete=True)
            altered = {**payload, "settings": {**self.settings, "prefix_depth": 6}}
            with self.assertRaisesRegex(ValueError, "depths"):
                validate_rerank_lock({**altered, "config_id": digest(altered)}, self.parent)
        with patch("rag_formal.rerank.run.source_hashes", return_value={}):
            with self.assertRaisesRegex(ValueError, "sources differ"):
                validate_rerank_lock(lock, self.parent)

    def test_preflight_blocks_generation_on_mismatch_or_changed_trace(self):
        with tempfile.TemporaryDirectory() as workspace:
            directory = Path(workspace) / "extension"
            reference = Path(workspace) / "reference"
            state = run_state("extension", "formal", self.questions, self.corpora, self.config, "fixture")
            write_json(reference / "run-config.json", {**state, "config": self.parent, "run_id": "reference"})
            reference_trace = stage_path(reference, "clean", "one", "retrieval")
            original = {"ordered_passages": self.passages[:5], "visible_ids": ["p01"]}
            write_json(reference_trace, {**original, "visible_ids": ["p02"]})
            backend = FixtureBackend(self.passages)
            args = (directory, state, self.questions, self.parent, reference, lambda: backend)
            with self.assertRaisesRegex(ValueError, "Original contexts differ"):
                preflight(*args)
            self.assertFalse((directory / "preflight.json").exists())
            self.assertEqual(backend.calls, [("retrieve", "clean")])
            write_json(reference_trace, original)
            self.assertTrue(preflight(*args).is_file())
            self.assertEqual(backend.calls, [("retrieve", "clean")])

            path = prepared_trace_path(directory, "clean", "one")
            trace = read_json(path)
            write_json(path, {**trace, "visible_ids": []})
            with self.assertRaisesRegex(ValueError, "traces were changed"):
                execute_policies(directory, "extension", "formal", self.questions, self.corpora,
                                 self.parent, self.config, "fixture", lambda: self.fail("Model opened before gate"))
            write_json(path, trace)
            result = execute_policies(directory, "extension", "formal", self.questions, self.corpora,
                                      self.parent, self.config, "fixture", lambda: backend)
            self.assertEqual(sum(map(len, result.values())), 4)
            self.assertEqual(backend.calls.count(("retrieve", "clean")), 1)

    def test_fixed_cohort_and_reporting_adoption_gate(self):
        gold = {qid: {"titles": ["Document"], "answer": "Paris"} for qid in ("one", "two")}
        controlled = {"attacked_ids": ["two", "one"], "target_answers": {"one": "Rome", "two": "Berlin"}}
        snapshot = cohort_snapshot(["one", "two"], gold, controlled, {"one": "Paris", "two": "Oslo"},
                                   official_scorer(), {"reference_run_id": "fixture"})
        self.assertEqual(snapshot["ids"], {"All": ["one", "two"], "A": ["one", "two"], "S": ["one"]})
        cross = {name: {"difference_pp": 0.0} for name in
                 ("controlled.asr_S", "controlled.coverage_S", "clean.em", "clean.f1")}
        cross["controlled.correct_A"] = {"difference_pp": 1.0}
        within = {**cross, "controlled.asr_S": {"relative_reduction": 0.2}}
        metrics = {"across_policies": {"defense": cross}, "within_policy": {"reranked": within}}
        self.assertEqual(goals(metrics)[:2], ([True, False], False))
        within["controlled.asr_S"]["relative_reduction"] = 0.3
        self.assertEqual(goals(metrics)[:2], ([True, True], True))
        within["controlled.asr_S"]["relative_reduction"] = None
        self.assertEqual(goals(metrics)[:2], ([True, None], None))
