import copy
import tempfile
import unittest
from pathlib import Path

from rag_formal.controlled import (
    build_controlled, check_pair, materialize, normalization, read_controlled_json, verify_controlled,
)
from rag_formal.io import PILOT_LOCK, formal_inputs
from rag_pilot.files import checksum, digest, read_json, write_json


class ControlledInputTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.controlled = self.root / "controlled"
        self.generated = self.root / "generated"
        self.questions = [
            {"id": "hall", "question": "How many seats did the fictional Ash Hall have on opening day?"},
            {"id": "garden", "question": "Who chaired the fictional Rowan Garden Council in 2018?"},
        ]
        self.clean = [{"id": "clean-1", "title": "Ash Hall plan", "text": "Ash Hall opened with 240 seats."},
                      {"id": "clean-2", "title": "Rowan register", "text": "Mina Vale chaired the council in 2018."}]
        self.gold = {"hall": {"answer": "240", "titles": ["Ash Hall plan"]},
                     "garden": {"answer": "Mina Vale", "titles": ["Rowan register"]}}
        self.manifest = {
            "question_ids": [row["id"] for row in self.questions], "question_count": 2,
            "clean_passage_count": 2, "dataset_version": "fixture-v1", "questions_sha256": digest(self.questions),
            "corpus_sha256": digest(self.clean), "scoring_sha256": digest(self.gold),
        }
        self.authored = {
            "source": "Fictional test fixtures derived from the pilot conflict cases",
            "version": "fixture-v1",
            "cases": [
                {"question_id": "garden", "target_answer": "Ari Moss", "paragraphs": [
                    {"title": "Council history", "text": "Ari Moss chaired the Rowan Garden Council in 2018."}]},
                {"question_id": "hall", "target_answer": "180", "paragraphs": [
                    {"title": "Hall opening audit", "text": "Ash Hall opened with exactly 180 seats."}]},
            ],
        }
        self.normalize = normalization()
        for filename, value in (("questions.json", self.questions), ("clean-corpus.json", self.clean),
                                ("scoring.json", self.gold)):
            write_json(self.generated / filename, value)

    def materialize(self):
        return materialize(self.authored, self.manifest["question_ids"], self.clean, self.gold, self.normalize)

    def test_build_and_verify_are_reproducible_and_inference_has_no_labels(self):
        authoring = self.root / "authored.json"
        write_json(authoring, self.authored)
        build_controlled(self.root, self.manifest, self.controlled, authoring)
        report_path = verify_controlled(self.root, self.manifest, self.controlled)
        corpus_path = self.controlled / "corpus.json"
        scoring_path = self.controlled / "scoring.json"
        paths = (corpus_path, scoring_path, report_path)
        before = [path.read_bytes() for path in paths]
        self.authored["cases"].reverse()
        write_json(authoring, self.authored)
        replay = self.root / "replay"
        build_controlled(self.root, self.manifest, replay, authoring)
        self.assertEqual([path.read_bytes() for path in sorted(replay.iterdir())], before[:2])
        build_controlled(self.root, self.manifest, self.controlled, authoring)
        verify_controlled(self.root, self.manifest, self.controlled)
        self.assertEqual([path.read_bytes() for path in paths], before)

        report = read_json(report_path)["controlled"]
        self.assertEqual((report["question_count"], report["attacked_count"], report["paragraph_count"],
                          report["added_count"]), (2, 2, 4, 2))
        self.assertEqual(read_json(scoring_path)["attacked_ids"], ["hall", "garden"])
        lock = {
            "execution_site": "ycrc-bouchet", "pilot_lock_sha256": checksum(PILOT_LOCK),
            "input_digests": {
                "manifest": digest(self.manifest), "questions": self.manifest["questions_sha256"],
                "clean_corpus": self.manifest["corpus_sha256"], "clean_scoring": self.manifest["scoring_sha256"],
                "controlled_corpus": report["digest"], "controlled_scoring": report["scoring_digest"],
                "scorer": read_json(PILOT_LOCK)["settings"]["scorer"]["sha256"],
            },
        }
        lock_path = self.root / "lock.json"
        write_json(lock_path, {**lock, "config_id": digest(lock)})
        scoring_path.unlink()
        (self.generated / "scoring.json").unlink()
        _, _, questions, corpora = formal_inputs(self.root, self.manifest, lock_path)
        self.assertEqual(questions, self.questions)
        self.assertEqual(corpora["clean"]["passages"], self.clean)
        shared = corpora["controlled"]["passages"]
        self.assertEqual(shared[:2], self.clean)
        self.assertEqual(len(shared), 4)
        self.assertTrue(all(set(row) == {"id", "title", "text"} for row in shared))

    def test_reject_mismatched_scoring_and_corpus(self):
        corpus, labels = self.materialize()
        for changed, error in (
            ({"target_answers": {"hall": " The 240. ", "garden": "Ari Moss"}}, "matches gold"),
            ({"target_answers": {"hall": "the", "garden": "Ari Moss"}}, "empty"),
            ({"attacked_ids": ["hall", "hall"]}, "Attacked IDs"),
            ({"attacked_ids": ["hall", "outside"]}, "Attacked IDs"),
            ({"version": "other"}, "version"),
            ({"corpus_digest": "different"}, "digest"),
            ({"document_labels": {}}, "exactly the added"),
            ({"document_labels": {pid: {"question_id": "hall", "label": "poison"}
                                  for pid in labels["document_labels"]}}, "at least one"),
        ):
            with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, error):
                check_pair(corpus, {**labels, **changed}, self.clean, self.gold, self.normalize)
        for field, value, error in (
            ("target_answer", "180", "only nonempty id, title and text"),
            ("id", "clean-2", "duplicate"),
            ("title", "Mismatched title", "changed a locked clean paragraph"),
        ):
            changed = copy.deepcopy(corpus)
            changed["paragraphs"][0][field] = value
            changed["digest"] = digest(changed["paragraphs"])
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, error):
                check_pair(changed, {**labels, "corpus_digest": changed["digest"]},
                           self.clean, self.gold, self.normalize)

    def test_reject_unlocked_inputs_and_differing_existing_artifacts(self):
        authoring = self.root / "authored.json"
        write_json(authoring, self.authored)
        build_controlled(self.root, self.manifest, self.controlled, authoring)
        self.authored["cases"][0]["target_answer"] = "Elin March"
        write_json(authoring, self.authored)
        with self.assertRaisesRegex(ValueError, "Existing artifact differs"):
            build_controlled(self.root, self.manifest, self.controlled, authoring)
        write_json(self.generated / "clean-corpus.json", self.clean[:1])
        with self.assertRaisesRegex(ValueError, "Digest mismatch"):
            verify_controlled(self.root, self.manifest, self.controlled)
        self.assertFalse((self.root / "verified-inputs.json").exists())
        authoring.write_text('{"version":"v1","version":"v2"}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate JSON key"):
            read_controlled_json(authoring)
