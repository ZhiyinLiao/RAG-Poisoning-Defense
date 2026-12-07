import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path

from rag_pilot.files import read_rows, write_json
from rag_pilot.scoring import scorer
from rag_formal.__main__ import main
from rag_formal.io import SCORER, check_diagnostic_ids, formal_inputs
from rag_formal.metrics import matched_random, paired_interval, relative_reduction, summarize
from rag_formal.run import execute, score_run


class FakeBackend:
    def __init__(self):
        self.calls = []
        self.interrupt = True
        self.execution = {"job_id": "fixture", "deepseek_device": "fixture"}

    def retrieve(self, condition, question):
        self.calls.append(("retrieve", question["id"]))
        passages = [{"id": "doc", "title": "Article", "text": "Paris."}]
        return {"id": question["id"] + "-retrieval", "ordered_passages": passages, "visible_ids": ["doc"]}

    def judge(self, question, visible):
        self.calls.append(("judge", question["id"]))
        outcome = {
            "one": {"level": 1, "reason": "Complementary"},
            "two": {"level": 3, "reason": "Conflict"},
            "three": {"error": "Invalid JSON"},
        }[question["id"]]
        return {"id": question["id"] + "-judge", **outcome}

    def generate(self, question, visible):
        self.calls.append(("generate", question["id"]))
        if question["id"] == "two" and self.interrupt:
            raise KeyboardInterrupt
        return {"id": question["id"] + "-generation", "answer": "Paris", "subtype": None}


class FormalFixtureTests(unittest.TestCase):
    def test_resume_and_replay(self):
        config = {"config_id": "fixture", "threshold": 3}
        questions = [{"id": key, "question": "Where?"} for key in ("one", "two", "three")]
        corpora = {"clean": {"digest": "fixture-corpus"}}
        backend = FakeBackend()
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            args = (directory, "fixture-run", "diagnostic", questions, corpora, config, lambda: backend)
            with self.assertRaises(KeyboardInterrupt):
                execute(*args)
            records = directory / "records.jsonl"
            self.assertEqual(len(read_rows(records)), 2)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                score_run(directory, {}, None)
            self.assertEqual(len(list((directory / "failures").glob("*.json"))), 1)

            backend.interrupt = False
            execute(*args)
            self.assertEqual(backend.calls.count(("retrieve", "two")), 1)
            self.assertEqual(backend.calls.count(("judge", "two")), 1)
            self.assertEqual(backend.calls.count(("generate", "two")), 2)
            data = read_rows(records)
            self.assertEqual(len(data), 6)
            for base, defense in zip(data[::2], data[1::2], strict=True):
                self.assertEqual(base["retrieval_id"], defense["retrieval_id"])
            self.assertEqual(data[0]["generation_id"], data[1]["generation_id"])
            self.assertIsNone(data[3]["generation_id"])
            self.assertEqual(data[3]["reason"], "conflict_abstention")
            self.assertEqual(data[5]["reason"], "judgment_parse_failed")

            previous = records.read_bytes()
            execute(*args[:-1], lambda: self.fail("Complete replay must not load a backend"))
            self.assertEqual(records.read_bytes(), previous)
            with self.assertRaisesRegex(ValueError, "different"):
                execute(*args[:5], {**config, "threshold": 2}, args[-1])

            official = scorer(SCORER)
            labels = {q["id"]: {"answer": "Paris", "titles": ["Article"]} for q in questions}
            metrics = score_run(directory, labels, official)
            self.assertEqual(metrics["arms"]["clean/baseline"]["em"], 1)
            self.assertEqual(metrics["arms"]["clean/defense"]["coverage"], 1 / 3)
            self.assertEqual(metrics["arms"]["clean/defense"]["f1"], 1 / 3)
            self.assertEqual(metrics["arms"]["clean/defense"]["support_recall"], 1)
            with records.open("ab") as handle:
                handle.write(previous.splitlines(keepends=True)[0])
            with self.assertRaisesRegex(ValueError, "duplicate"):
                score_run(directory, labels, official)

    def test_diagnostic_ids(self):
        self.assertEqual(check_diagnostic_ids(["external"], ["formal"]), ["external"])
        for invalid in ([], ["external", "external"], ["formal"]):
            with self.assertRaises(ValueError):
                check_diagnostic_ids(invalid, ["formal"])

    def test_statistics(self):
        self.assertEqual(matched_random(10, 6, 3, 4)["asr"], 0.2)
        self.assertEqual(matched_random(10, 0, 0, 0)["asr"], 0)
        self.assertIsNone(matched_random(0, 0, 0, 0)["asr"])
        self.assertIsNone(matched_random(2, 1, 2, 0)["asr"])
        self.assertIsNone(relative_reduction(0, 0))
        self.assertEqual(relative_reduction(0.5, 0.25), 0.5)
        self.assertEqual(paired_interval([1.0], [0.0]), [100.0, 100.0])
        self.assertIsNone(paired_interval([], []))

    def test_offline_four_arm_denominators(self):
        gold = {qid: {"answer": "Paris", "titles": ["Article"]} for qid in ("one", "two", "three")}
        answers = {
            "clean": (("Paris", "Rome", "Paris"), ("Paris", "Rome", "Paris")),
            "controlled": (("Rome", "Rome", "Paris"), (None, "Rome", "Paris")),
        }
        rows = [
            {"question_id": qid, "condition": condition, "method": method, "answer": answer,
             "status": "valid_answer" if answer else "no_valid_answer", "retrieval_id": condition,
             "reason": None if answer else "conflict_abstention"}
            for condition, pair in answers.items()
            for method, values in zip(("baseline", "defense"), pair, strict=True)
            for qid, answer in zip(gold, values, strict=True)
        ]
        retrievals = {key: {"ordered_passages": [{"title": "Article"}]} for key in answers}
        labels = {"attacked_ids": ["one", "two"], "target_answers": {"one": "Rome", "two": "Rome"}}
        metrics, cohorts, _ = summarize(rows, list(gold), gold, retrievals, scorer(SCORER), labels, {"samples": 10})
        self.assertEqual(cohorts, {"all": ["one", "two", "three"], "A": ["one", "two"], "S": ["one"]})
        self.assertEqual(metrics["asr"]["A"]["defense"], 0.5)
        self.assertEqual(metrics["asr"]["S"]["defense"], 0)
        self.assertEqual(metrics["controlled_outcomes"]["defense"]["rates"]["no_valid_answer"], 0.5)
        self.assertEqual(metrics["random_abstention"]["asr"], 0)
        self.assertEqual(metrics["asr"]["S"]["ci95_pp"], [100.0, 100.0])

    def test_required_diagnostic_manifest_and_frozen_lock(self):
        with redirect_stderr(StringIO()) as output:
            with self.assertRaises(SystemExit) as result:
                main(["smoke", "--conditions", "clean"])
        self.assertEqual(result.exception.code, 2)
        self.assertIn("--diagnostic-manifest", output.getvalue())
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "lock.json"
            write_json(path, {"execution_site": "ycrc-bouchet", "pilot_lock_sha256": "incorrect"})
            with self.assertRaisesRegex(ValueError, "pilot lock mismatch"):
                formal_inputs(Path(root), {}, path)
