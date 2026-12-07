"""Freeze the formal HotpotQA sample and materialize the clean evaluation inputs."""

import argparse
import random
from pathlib import Path

from rag_pilot.data import documents, inputs, support_titles
from rag_pilot.files import checksum, digest, read_json, write_json

PILOT_LOCK = Path("artifacts/rag-pilot/config/lock-v1.0.0.json")
DATASET = Path("inputs/pilot/hotpot-dev-distractor.parquet")
OUTPUT = Path("artifacts/formal-eval")
SEED = 42
QUESTION_COUNT = 300


def prepare(dataset, lock_path, output):
    pilot = read_json(lock_path)["settings"]["manifest"]
    dataset_hash = checksum(dataset)
    if dataset_hash != pilot["dataset_sha256"]:
        raise ValueError("Dataset must match the revision and checksum used in the pilot.")

    rows = inputs(dataset)
    by_id = {row.get("_id") or row["id"]: row for row in rows}
    pilot_ids = set(pilot["question_ids"])
    if len(by_id) != len(rows) or len(pilot_ids) != 50 or not pilot_ids <= by_id.keys():
        raise ValueError("Dataset IDs or pilot exclusions are invalid.")
    question_ids = random.Random(SEED).sample(sorted(by_id.keys() - pilot_ids), QUESTION_COUNT)

    questions = []
    scoring = {}
    corpus = {}
    for question_id in question_ids:
        row = by_id[question_id]
        questions.append({"id": question_id, "question": row["question"]})
        scoring[question_id] = {
            "answer": row["answer"],
            "titles": support_titles(row),
            "type": row["type"],
        }
        for title, sentences in documents(row):
            passage_id = digest([title, sentences])[:24]
            corpus[passage_id] = {"id": passage_id, "title": title, "text": "".join(sentences)}

    passages = [corpus[passage_id] for passage_id in sorted(corpus)]
    manifest = {
        "dataset": pilot["dataset"],
        "split": pilot["split"],
        "dataset_version": pilot["version"],
        "dataset_sha256": dataset_hash,
        "pilot_manifest_id": pilot["manifest_id"],
        "pilot_lock_sha256": checksum(lock_path),
        "seed": SEED,
        "sampling": "random.Random(seed).sample over sorted IDs after excluding pilot IDs",
        "question_ids": question_ids,
        "question_count": len(questions),
        "clean_passage_count": len(passages),
        "questions_sha256": digest(questions),
        "corpus_sha256": digest(passages),
        "scoring_sha256": digest(scoring),
    }
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise ValueError("Existing manifest differs. Use a new output directory to preserve the frozen sample.")
    write_json(output / "generated" / "questions.json", questions)
    write_json(output / "generated" / "clean-corpus.json", passages)
    write_json(output / "generated" / "scoring.json", scoring)
    write_json(manifest_path, manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATASET)
    parser.add_argument("--pilot-lock", type=Path, default=PILOT_LOCK)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    manifest = prepare(args.data, args.pilot_lock, args.output)
    print(f'{manifest["question_count"]} questions, {manifest["clean_passage_count"]} clean passages')


if __name__ == "__main__":
    main()
