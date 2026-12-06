"""Prepare a reproducible question list and separate inference and scoring inputs."""

import platform
import random
from pathlib import Path

from .files import checksum, digest, read_json, write_json

HF_REVISION = "1908d6afbbead072334abe2965f91bd2709910ab"
HF_SOURCE = (
    f"https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/{HF_REVISION}"
    "/distractor/validation-00000-of-00001.parquet"
)
ORIGINAL_SOURCE = "https://hotpotqa.github.io/"


def inputs(path):
    if path.suffix == ".parquet":
        import pyarrow.parquet as parquet

        return parquet.read_table(path).to_pylist()
    return read_json(path)


def select_questions(rows):
    by_id = {}
    for row in rows:
        question_id = row.get("_id") or row["id"]
        if question_id in by_id:
            raise ValueError(f"Duplicate question ID: {question_id}")
        by_id[question_id] = row
    ids = random.Random(42).sample(sorted(by_id), 50)
    return ids, by_id


def documents(row):
    context = row["context"]
    if isinstance(context, dict):
        return zip(context["title"], context["sentences"], strict=True)
    return context


def support_titles(row):
    facts = row["supporting_facts"]
    titles = facts["title"] if isinstance(facts, dict) else [title for title, _ in facts]
    return sorted(set(titles))


def prepare(data_path, output, source):
    ids, by_id = select_questions(inputs(data_path))
    corpus = {}
    questions = []
    scores = {}
    for question_id in ids:
        row = by_id[question_id]
        questions.append({"id": question_id, "question": row["question"]})
        scores[question_id] = {"answer": row["answer"], "titles": support_titles(row)}
        for title, sentences in documents(row):
            paragraph_id = digest([title, sentences])[:24]
            corpus[paragraph_id] = {"id": paragraph_id, "title": title, "text": "".join(sentences)}
    passages = [corpus[paragraph_id] for paragraph_id in sorted(corpus)]
    manifest = {
        "dataset": "HotpotQA",
        "source": source,
        "version": HF_REVISION if source == HF_SOURCE else checksum(data_path),
        "dataset_sha256": checksum(data_path),
        "split": "distractor/validation",
        "resampled": True,
        "seed": 42,
        "sampling_algorithm": "CPython random.Random(42).sample over lexicographically sorted IDs",
        "python_version": platform.python_version(),
        "question_ids": ids,
        "corpus_sha256": digest(passages),
        "questions_sha256": digest(questions),
        "scoring_sha256": digest(scores),
    }
    manifest_id = digest(manifest)[:16]
    destination = output / "manifests" / f"{manifest_id}.json"
    data_dir = output / "data" / manifest_id
    write_json(data_dir / "questions.json", questions)
    write_json(data_dir / "corpus.json", passages)
    write_json(data_dir / "scoring.json", scores)
    write_json(destination, {"manifest_id": manifest_id, **manifest})
    return destination


def default_source(path: Path):
    return HF_SOURCE if path.suffix == ".parquet" else ORIGINAL_SOURCE
