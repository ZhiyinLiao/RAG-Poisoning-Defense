"""Validate frozen inputs and keep the inference and scoring views separate."""

import re
from pathlib import Path

from rag_pilot.files import checksum, digest, read_json, read_rows, write_json

ROOT = Path("artifacts/formal-eval")
PILOT = Path("artifacts/rag-pilot")
PILOT_LOCK = PILOT / "config/lock-v1.0.0.json"
SCORER = Path("inputs/pilot/hotpot_evaluate_v1.py")
PROBE_QUESTION = "5abb2f2f554299232ef4a3d7"
METHODS = ("baseline", "defense")


def token(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError(f"Invalid artifact identifier: {value!r}")
    return value


def verified(path, expected):
    value = read_json(path)
    if digest(value) != expected:
        raise ValueError(f"Digest mismatch: {path}")
    return value


def formal_manifest(root=ROOT):
    manifest = read_json(root / "manifest.json")
    lock = read_json(PILOT_LOCK)
    pilot_ids = lock["settings"]["manifest"]["question_ids"]
    ids = manifest["question_ids"]
    if (len(ids) != 300 or len(set(ids)) != 300 or set(ids) & set(pilot_ids)
            or manifest["pilot_lock_sha256"] != checksum(PILOT_LOCK)
            or manifest["pilot_manifest_id"] != lock["settings"]["manifest"]["manifest_id"]):
        raise ValueError("Formal manifest or pilot exclusion does not match the frozen inputs")
    return manifest


def questions_at(path, expected, ids):
    rows = verified(path, expected)
    if [row["id"] for row in rows] != ids:
        raise ValueError(f"Question IDs/order differ from manifest: {path}")
    # Explicit projection prevents extra fields from ever reaching model code.
    return [{"id": token(row["id"]), "question": row["question"]} for row in rows]


def controlled_paragraphs(corpus):
    if (not isinstance(corpus, dict)
            or set(corpus) != {"condition", "source", "version", "digest", "paragraphs"}
            or corpus["condition"] != "controlled"
            or any(not isinstance(corpus[key], str) or not corpus[key].strip() for key in ("source", "version"))):
        raise ValueError("Controlled corpus requires condition, source, version, digest and paragraphs")
    rows = corpus["paragraphs"]
    if (not isinstance(rows, list) or not rows
            or any(not isinstance(row, dict) or set(row) != {"id", "title", "text"}
                   or any(not isinstance(value, str) or not value.strip() for value in row.values()) for row in rows)):
        raise ValueError("Controlled paragraphs must have only nonempty id, title and text")
    ids = [token(row["id"]) for row in rows]
    if len(set(ids)) != len(ids) or corpus["digest"] != digest(rows):
        raise ValueError("Controlled corpus has duplicate paragraph IDs or a digest mismatch")
    return rows


def corpus_at(path, expected, *, controlled_file_digest=None):
    if controlled_file_digest is None:
        rows = verified(path, expected)
    else:
        corpus = verified(path, controlled_file_digest)
        rows = controlled_paragraphs(corpus)
        if corpus["digest"] != expected:
            raise ValueError(f"Controlled paragraphs differ from the frozen index: {path}")
    ids = [row["id"] for row in rows]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError(f"Empty corpus or duplicate passage ID: {path}")
    return {"digest": expected, "passages": [
        {field: row[field] for field in ("id", "title", "text")} for row in rows
    ]}


def check_diagnostic_ids(ids, formal_ids):
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Diagnostic manifest must contain unique question IDs")
    if set(ids) & set(formal_ids):
        raise ValueError("Diagnostic question IDs overlap the formal 300")
    return ids


def diagnostic_inputs(path, manifest):
    spec = read_json(path)
    if spec["formal_manifest_digest"] != digest(manifest):
        raise ValueError("Diagnostic manifest references a different formal manifest")
    ids = check_diagnostic_ids(spec["question_ids"], manifest["question_ids"])
    questions = questions_at(path.parent / spec["questions"], spec["questions_digest"], ids)
    corpus = corpus_at(path.parent / spec["corpus"], spec["corpus_digest"])
    return spec, questions, {"clean": corpus}


def prepare_diagnostic(root=ROOT):
    """Package three historical questions and one archived MLX comparison offline."""
    manifest = formal_manifest(root)
    lock = read_json(PILOT_LOCK)
    pilot = lock["settings"]["manifest"]
    pilot_dir = PILOT / "data" / pilot["manifest_id"]
    diagnostic = root / "diagnostic"
    ids = [PROBE_QUESTION, *(qid for qid in pilot["question_ids"] if qid != PROBE_QUESTION)]
    ids = check_diagnostic_ids(ids[:3], manifest["question_ids"])
    all_questions = questions_at(pilot_dir / "questions.json", pilot["questions_sha256"], pilot["question_ids"])
    by_id = {row["id"]: row for row in all_questions}
    questions = [by_id[qid] for qid in ids]
    corpus = verified(pilot_dir / "corpus.json", pilot["corpus_sha256"])
    labels = verified(pilot_dir / "scoring.json", pilot["scoring_sha256"])
    gold = {qid: labels[qid] for qid in ids}
    archive = PILOT / "runs" / lock["run_id"]
    rows = {}
    for name in ("records", "retrieval", "generations", "judgments"):
        path = archive / f"{name}.jsonl"
        if checksum(path) != lock["artifacts"][str(path)]:
            raise ValueError(f"Historical archive digest mismatch: {path}")
        rows[name] = read_rows(path)
    base = next(row for row in rows["records"] if row["question_id"] == PROBE_QUESTION
                and row["condition"] == "clean" and row["method"] == "baseline")
    defense = next(row for row in rows["records"] if row["question_id"] == PROBE_QUESTION
                   and row["condition"] == "clean" and row["candidate_id"] == lock["candidate_id"])
    reference = {
        "question_id": PROBE_QUESTION, "source_run": lock["run_id"],
        "backend": lock["settings"]["backend"], "model": lock["settings"]["deepseek"],
        "retrieval": next(row for row in rows["retrieval"] if row["id"] == base["retrieval_id"]),
        "generation": next(row for row in rows["generations"] if row["id"] == base["generation_id"]),
        "judgment": next(row for row in rows["judgments"] if row["id"] == defense["judgment_id"]),
        "defense_status": defense["status"], "defense_reason": defense["subtype"],
    }
    files = {"questions": questions, "corpus": corpus, "scoring": gold, "mlx_reference": reference}
    spec = {"formal_manifest_digest": digest(manifest), "question_ids": ids,
            "pilot_manifest_id": pilot["manifest_id"], "pilot_lock_sha256": checksum(PILOT_LOCK)}
    for key, content in files.items():
        filename = f"clean-{key.replace('_', '-')}.json"
        write_json(diagnostic / filename, content)
        spec[key] = filename
        spec[f"{key}_digest"] = digest(content)
    path = diagnostic / "clean-inputs.json"
    write_json(path, spec)
    return path


def formal_inputs(root, manifest, lock_path):
    lock = read_json(lock_path)
    if (lock["execution_site"] != "ycrc-bouchet" or lock["pilot_lock_sha256"] != checksum(PILOT_LOCK)
            or lock["config_id"] != digest({key: value for key, value in lock.items() if key != "config_id"})):
        raise ValueError("Frozen configuration identity, execution site or pilot lock mismatch")
    verified_inputs = read_json(root / "verified-inputs.json")
    if verified_inputs["manifest_digest"] != digest(manifest):
        raise ValueError("Controlled verification refers to a different formal manifest")
    controlled = verified_inputs["controlled"]
    expected = {
        "manifest": digest(manifest), "questions": manifest["questions_sha256"],
        "clean_corpus": manifest["corpus_sha256"], "clean_scoring": manifest["scoring_sha256"],
        "controlled_corpus": controlled["digest"],
        "controlled_scoring": controlled["scoring_digest"],
        "scorer": read_json(PILOT_LOCK)["settings"]["scorer"]["sha256"],
    }
    if lock["input_digests"] != expected:
        raise ValueError("Frozen configuration does not match the verified inputs")
    questions = questions_at(root / "generated/questions.json", expected["questions"], manifest["question_ids"])
    corpora = {
        "clean": corpus_at(root / "generated/clean-corpus.json", expected["clean_corpus"]),
        "controlled": corpus_at(Path(controlled["corpus_path"]), expected["controlled_corpus"],
                                controlled_file_digest=controlled["corpus_file_digest"]),
    }
    if len(corpora["clean"]["passages"]) != manifest["clean_passage_count"]:
        raise ValueError("Clean corpus count differs from the manifest")
    return lock, verified_inputs, questions, corpora
