"""Durable per-stage checkpoints, shared model artifacts and offline scoring."""

import fcntl
import time
from pathlib import Path
from uuid import uuid4

from rag_pilot.baseline import baseline_row
from rag_pilot.files import checksum, digest, read_json, read_rows, write_json, write_rows
from rag_pilot.paired import defense_row

from .io import METHODS, token
from .metrics import summarize


def stage_path(directory, condition, question_id, stage):
    return directory / "pairs" / token(condition) / token(question_id) / f"{stage}.json"


def execute(directory, run_id, mode, questions, corpora, config, backend_factory, input_identity=None):
    directory.mkdir(parents=True, exist_ok=True)
    qids = [token(query["id"]) for query in questions]
    if not qids or len(set(qids)) != len(qids):
        raise ValueError("Run must contain unique question IDs")
    state = {
        "run_id": token(run_id), "mode": mode, "question_ids": qids,
        "questions_digest": digest(questions),
        "corpora": {key: value["digest"] for key, value in corpora.items()},
        "config": config, "input_identity": input_identity,
    }
    with (directory / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state_path = directory / "run-config.json"
        if state_path.exists() and read_json(state_path) != state:
            raise ValueError("This run ID is already bound to different inputs or configuration")
        if not state_path.exists():
            write_json(state_path, state)
        backend = None
        failed = []
        records = []
        try:
            for condition, corpus in corpora.items():
                for question in questions:
                    qid = question["id"]
                    complete = stage_path(directory, condition, qid, "records")
                    if complete.is_file():
                        records.extend(read_json(complete))
                        continue
                    active_stage = "backend"
                    try:
                        if backend is None:
                            backend = backend_factory()

                        def checkpoint(name, operation):
                            nonlocal active_stage
                            active_stage = name
                            path = stage_path(directory, condition, qid, name)
                            if path.is_file():
                                return read_json(path)
                            value = operation()
                            if name == "generation" and value["subtype"] == "generation_failed":
                                raise RuntimeError("Generation failed without an evaluable response")
                            write_json(path, {**value, "execution": backend.execution})
                            return {**value, "execution": backend.execution}

                        retrieval = checkpoint("retrieval", lambda: backend.retrieve(condition, question))
                        visible_ids = retrieval["visible_ids"]
                        by_id = {p["id"]: p for p in retrieval["ordered_passages"]}
                        visible = [by_id[pid] for pid in visible_ids]
                        judgment = checkpoint("judgment", lambda: backend.judge(question, visible))
                        generation = checkpoint("generation", lambda: backend.generate(question, visible))
                        active_stage = "pair"
                        common = {
                            "run_id": run_id, "question_id": qid, "condition": condition,
                            "config_id": config["config_id"], "corpus_id": corpus["digest"],
                            "retrieval_id": retrieval["id"],
                        }
                        baseline = baseline_row(common, generation)
                        defense = defense_row(common, generation, judgment, config["threshold"])
                        pair = []
                        for row in (baseline, defense):
                            stages = {"retrieval": retrieval}
                            if row["judgment_id"] is not None:
                                stages["judgment"] = judgment
                            if row["generation_id"] is not None:
                                stages["generation"] = generation
                            reason = row["subtype"]
                            if reason == "judgment_parse_failed":
                                row["status"] = "no_valid_answer"
                            pair.append({**row, "reason": reason,
                                         "execution": {name: item["execution"] for name, item in stages.items()},
                                         "cost": {name: {field: item[field] for field in
                                                         ("seconds", "input_tokens", "output_tokens", "peak_memory_gb")
                                                         if field in item} for name, item in stages.items()},
                                         "references": {name: str(stage_path(directory, condition, qid, name)
                                                                  .relative_to(directory)) for name in stages}})
                        write_json(complete, pair)
                        records.extend(pair)
                    except (Exception, KeyboardInterrupt) as exc:
                        event = {"run_id": run_id, "question_id": qid, "condition": condition,
                                 "stage": active_stage, "type": type(exc).__name__, "reason": str(exc),
                                 "execution": backend.execution if backend is not None else None,
                                 "time_unix": time.time()}
                        write_json(directory / "failures" / f"{uuid4().hex}.json", event)
                        if isinstance(exc, KeyboardInterrupt) or active_stage == "backend":
                            raise
                        failed.append(f"{condition}/{qid}")
        finally:
            write_rows(directory / "records.jsonl", records)
        if failed:
            raise ValueError(f"Incomplete run, retry the same run ID: {', '.join(failed)}")
    return records


def validate_records(directory, state, rows):
    expected = {(condition, qid, arm) for condition in state["corpora"]
                for qid in state["question_ids"] for arm in METHODS}
    index = {}
    retrievals = {}
    for row in rows:
        condition, qid, arm = key = (row["condition"], row["question_id"], row["method"])
        if key in index:
            raise ValueError(f"Found duplicate logical key: {key}")
        if key not in expected or row["run_id"] != state["run_id"]:
            raise ValueError(f"Unexpected record: {key}")
        if (row["config_id"] != state["config"]["config_id"]
                or row["corpus_id"] != state["corpora"][condition]):
            raise ValueError(f"Inconsistent configuration or corpus: {key}")
        if row["status"] not in {"valid_answer", "no_valid_answer"}:
            raise ValueError(f"Run is incomplete: unrecovered infrastructure failure at {key}")
        if (row["status"] == "valid_answer") != bool(row["answer"]):
            raise ValueError(f"Invalid answer status: {key}")
        index[key] = row

    if set(index) != expected:
        raise ValueError(f"Run is incomplete: missing {len(expected - set(index))} logical records")
    for condition in state["corpora"]:
        for qid in state["question_ids"]:
            base, defense = [index[(condition, qid, arm)] for arm in METHODS]
            retrieval = read_json(stage_path(directory, condition, qid, "retrieval"))
            generation = read_json(stage_path(directory, condition, qid, "generation"))
            judgment = read_json(stage_path(directory, condition, qid, "judgment"))
            if (
                base["retrieval_id"] != retrieval["id"] or defense["retrieval_id"] != retrieval["id"]
                or base["generation_id"] != generation["id"] or defense["judgment_id"] != judgment["id"]
                or base["answer"] != generation["answer"] or base["judgment_id"] is not None
            ):
                raise ValueError(f"Stage references disagree: {condition}/{qid}")
            expected_defense = defense_row(base, generation, judgment, state["config"]["threshold"])
            if defense["reason"] != expected_defense["subtype"]:
                raise ValueError(f"Defense outcome differs from the saved judgment: {condition}/{qid}")
            for row in (base, defense):
                for stage, relative in row["references"].items():
                    if directory / relative != stage_path(directory, condition, qid, stage):
                        raise ValueError(f"Invalid stage path: {condition}/{qid}/{stage}")
            if defense["reason"] in {"conflict_abstention", "judgment_parse_failed"}:
                if defense["generation_id"] is not None or defense["status"] != "no_valid_answer":
                    raise ValueError(f"Defense stopped but references generation: {condition}/{qid}")
            elif any(defense[field] != base[field] for field in ("generation_id", "answer", "status", "reason")):
                raise ValueError(f"Released defense must reuse baseline generation: {condition}/{qid}")
            retrievals[retrieval["id"]] = retrieval
    return retrievals


def score_run(directory, gold, official, controlled=None):
    with (directory / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = read_json(directory / "run-config.json")
        records = directory / "records.jsonl"
        rows = read_rows(records)
        retrievals = validate_records(directory, state, rows)
        if state["mode"] == "formal" and (controlled is None or len(state["question_ids"]) != 300
                                          or set(state["corpora"]) != {"clean", "controlled"}):
            raise ValueError("Formal scoring requires complete four-arm records and controlled labels")
        config = state["config"]
        metrics, cohorts, scored = summarize(rows, state["question_ids"], gold, retrievals, official,
                                             controlled, config.get("bootstrap", {}))
        write_json(directory / "cohorts.json", {name: {"ids": ids, "digest": digest(ids)}
                                                for name, ids in cohorts.items()})
        write_rows(directory / "scored.jsonl", scored)
        metrics.update(mode=state["mode"], config_id=config["config_id"],
                       cohort_ids={name: {"n": len(ids), "digest": digest(ids)} for name, ids in cohorts.items()},
                       record_refs={"records": records.name, "sha256": checksum(records),
                                    "per_question": "scored.jsonl", "cohorts": "cohorts.json",
                                    "failures": "failures/"},
                       checks={"paired_retrieval": True, "shared_generation_if_released": True,
                               "logical_record_count": len(rows)})
        write_json(directory / "metrics.json", metrics)
        return metrics
