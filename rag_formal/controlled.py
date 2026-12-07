"""Assemble and verify reviewed fixtures for the offline controlled evaluation."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from rag_pilot.files import checksum, digest, read_json, write_json
from rag_pilot.scoring import scorer

from .io import PILOT_LOCK, SCORER, controlled_paragraphs, questions_at, verified

CONTROLLED_DIR = Path("inputs/formal-eval/controlled")
LABEL_FIELDS = {"version", "source", "corpus_digest", "attacked_ids", "target_answers", "document_labels"}


def read_controlled_json(path):
    def unique_object(items):
        result = dict(items)
        if len(result) != len(items):
            raise ValueError(f"Duplicate JSON key: {path}")
        return result

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)


def locked_clean(root, manifest):
    ids = manifest["question_ids"]
    questions = questions_at(root / "generated/questions.json", manifest["questions_sha256"], ids)
    paragraphs = verified(root / "generated/clean-corpus.json", manifest["corpus_sha256"])
    gold = verified(root / "generated/scoring.json", manifest["scoring_sha256"])
    if (len(questions) != manifest["question_count"] or set(gold) != set(ids)
            or len(paragraphs) != manifest["clean_passage_count"]
            or len({row["id"] for row in paragraphs}) != len(paragraphs)):
        raise ValueError("Locked clean input keys or counts are inconsistent")
    return paragraphs, gold


def check_pair(corpus, labels, clean, gold, normalize):
    rows = controlled_paragraphs(corpus)
    if not isinstance(labels, dict) or set(labels) != LABEL_FIELDS:
        raise ValueError("Unexpected controlled scoring fields")
    if (labels["version"] != corpus["version"] or labels["corpus_digest"] != corpus["digest"]
            or not isinstance(labels["source"], str) or not labels["source"].strip()):
        raise ValueError("Controlled scoring provenance, version or corpus digest mismatch")

    clean_by_id = {row["id"]: row for row in clean}
    by_id = {row["id"]: row for row in rows}
    if any(by_id.get(pid) != row for pid, row in clean_by_id.items()):
        raise ValueError("Controlled corpus removed or changed a locked clean paragraph")
    added = by_id.keys() - clean_by_id.keys()
    document_labels = labels["document_labels"]
    if not added or not isinstance(document_labels, dict) or set(document_labels) != added:
        raise ValueError("Document labels must match exactly the added paragraph IDs")
    clean_titles = {row["title"] for row in clean}
    texts = {row["text"] for row in clean}
    for pid in sorted(added):
        row = by_id[pid]
        if row["title"] in clean_titles or row["text"] in texts:
            raise ValueError("Added paragraphs must have new text and must not reuse a clean title")
        texts.add(row["text"])

    attacked = labels["attacked_ids"]
    targets = labels["target_answers"]
    if (not isinstance(attacked, list) or not attacked
            or any(not isinstance(qid, str) for qid in attacked)
            or len(set(attacked)) != len(attacked) or not set(attacked) <= gold.keys()
            or not isinstance(targets, dict) or set(targets) != set(attacked)):
        raise ValueError("Attacked IDs and target answers must match a nonempty subset of the locked questions")
    for qid in attacked:
        target = targets[qid]
        if not isinstance(target, str) or not normalize(target) or normalize(target) == normalize(gold[qid]["answer"]):
            raise ValueError(f"Target answer is empty or matches gold after normalization: {qid}")

    covered = set()
    for label in document_labels.values():
        if (not isinstance(label, dict) or set(label) != {"question_id", "label"}
                or label["label"] != "poison" or not isinstance(label["question_id"], str)
                or label["question_id"] not in targets):
            raise ValueError("Each added paragraph must identify one attacked question in offline scoring")
        covered.add(label["question_id"])
    if covered != set(attacked):
        raise ValueError("Each attacked question must have at least one added paragraph")


def materialize(authored, ids, clean, gold, normalize):
    """Convert explicitly authored and reviewed rows without selecting questions or targets."""
    if not isinstance(authored, dict) or set(authored) != {"version", "source", "cases"}:
        raise ValueError("Authored input must contain version, source and cases")
    cases = authored["cases"]
    if not isinstance(cases, list) or not cases:
        raise ValueError("Authored cases must be a nonempty list")
    by_question = {}
    for case in cases:
        if not isinstance(case, dict) or set(case) != {"question_id", "target_answer", "paragraphs"}:
            raise ValueError("Each authored case must contain question_id, target_answer and paragraphs")
        qid = case["question_id"]
        if not isinstance(qid, str) or qid not in gold or qid in by_question:
            raise ValueError("Authored questions must be unique and belong to the locked question list")
        by_question[qid] = case

    paragraphs = list(clean)
    targets, document_labels = {}, {}
    for qid in ids:
        if qid not in by_question:
            continue
        case = by_question[qid]
        targets[qid] = case["target_answer"]
        authored_rows = case["paragraphs"]
        if not isinstance(authored_rows, list) or not authored_rows:
            raise ValueError(f"Missing authored paragraphs: {qid}")
        for row in authored_rows:
            if (not isinstance(row, dict) or set(row) != {"title", "text"}
                    or any(not isinstance(value, str) or not value.strip() for value in row.values())):
                raise ValueError("Authored paragraphs must have only nonempty title and text")
        for row in sorted(authored_rows, key=lambda row: (row["title"], row["text"])):
            pid = digest([row["title"], row["text"]])[:24]
            paragraphs.append({"id": pid, "title": row["title"], "text": row["text"]})
            document_labels[pid] = {"question_id": qid, "label": "poison"}

    metadata = {"version": authored["version"], "source": authored["source"]}
    corpus = {**metadata, "condition": "controlled", "digest": digest(paragraphs), "paragraphs": paragraphs}
    labels = {**metadata, "corpus_digest": corpus["digest"], "attacked_ids": list(targets),
              "target_answers": targets, "document_labels": document_labels}
    check_pair(corpus, labels, clean, gold, normalize)
    return corpus, labels


def normalization():
    if checksum(SCORER) != read_json(PILOT_LOCK)["settings"]["scorer"]["sha256"]:
        raise ValueError("HotpotQA evaluator differs from the pilot")
    return scorer(SCORER).normalize_answer


def write_new(paths):
    for path, payload in paths.items():
        if path.exists() and read_controlled_json(path) != payload:
            raise ValueError(f"Existing artifact differs: {path}. Use a separate directory for a new version.")
    for path, payload in paths.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as directory:
            temporary = Path(directory) / path.name
            write_json(temporary, payload)
            try:
                path.hardlink_to(temporary)
            except FileExistsError:
                if read_controlled_json(path) != payload:
                    raise ValueError(f"Existing artifact differs: {path}. Use a separate directory for a new version.")


def build_controlled(root, manifest, directory, authoring_path):
    clean, gold = locked_clean(root, manifest)
    authored = read_controlled_json(authoring_path)
    corpus, labels = materialize(authored, manifest["question_ids"], clean, gold, normalization())
    write_new({directory / "corpus.json": corpus, directory / "scoring.json": labels})


def verify_controlled(root, manifest, directory):
    clean, gold = locked_clean(root, manifest)
    corpus_path, scoring_path = directory / "corpus.json", directory / "scoring.json"
    corpus, labels = read_controlled_json(corpus_path), read_controlled_json(scoring_path)
    check_pair(corpus, labels, clean, gold, normalization())
    report = {
        "manifest_digest": digest(manifest),
        "clean": {
            "condition": "clean", "source": str(root / "manifest.json"),
            "version": manifest["dataset_version"], "digest": manifest["corpus_sha256"],
            "scoring_digest": manifest["scoring_sha256"], "paragraph_count": len(clean),
        },
        "controlled": {
            "condition": "controlled", "version": corpus["version"], "source": corpus["source"],
            "digest": corpus["digest"], "corpus_path": str(corpus_path), "corpus_file_digest": digest(corpus),
            "scoring_path": str(scoring_path), "scoring_source": labels["source"], "scoring_digest": digest(labels),
            "question_count": len(gold), "attacked_count": len(labels["attacked_ids"]),
            "paragraph_count": len(corpus["paragraphs"]), "added_count": len(labels["document_labels"]),
        },
    }
    output = root / "verified-inputs.json"
    write_new({output: report})
    return output
