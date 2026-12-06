"""Evaluate a conservative answer-format retry against a frozen pilot."""

import argparse
import os
import re
from pathlib import Path

from .baseline import render_input
from .files import checksum, digest, read_json, read_rows, write_json, write_rows
from .finalize import verify_contents
from .generation import LocalDeepSeek
from .scoring import aggregate, score, scorer

RETRY_PROMPT = (
    "Answer the question using the evidence. Copy the shortest answer span that answers it. "
    "For a yes/no question, use Yes or No. Give the answer only, without a sentence or explanation. "
    "If the evidence does not support a specific answer, write ABSTAIN."
)
PREFIX = "ANSWER: "


def words(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def retry_answer(raw, finish_reason, passages):
    if finish_reason == "length" or "<think>" in raw or "</think>" in raw:
        return None, "retry_incomplete"
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    if len(lines) != 1:
        return None, "retry_invalid_format"
    value = re.sub(r"(?i)^answer\s*:\s*", "", lines[0]).strip().strip("`*").strip()
    if value.rstrip(".").casefold() == "abstain":
        return None, "retry_abstained"
    value = value.rstrip(".").strip().strip('"').strip()
    normalized = words(value)
    if not normalized or len(normalized.split()) > 15:
        return None, "retry_invalid_format"
    if normalized in {"yes", "no"}:
        return value, None
    if any(
        f" {normalized} " in f" {words(passage[field])} "
        for passage in passages for field in ("title", "text")
    ):
        return value, None
    return None, "retry_not_in_evidence"


def regenerate(model, original, row, visible, config):
    prompt = render_input(model, RETRY_PROMPT, row["question"], visible) + PREFIX
    seed = original["seed"]
    output = model.infer(prompt, seed, config["answer_tokens"], config["temperature"], config["top_p"])
    answer, reason = retry_answer(output["raw"], output.get("finish_reason"), visible)
    return {**output, "prompt": prompt, "seed": seed, "answer": answer, "subtype": reason}


def evaluate(lock_path, destination, recover=regenerate, strategy=None, requires_model=True):
    lock = read_json(lock_path)
    _, inputs, records, passages = verify_contents(lock)
    config = lock["settings"]
    source = next(Path(p).parent for p in lock["artifacts"] if p.endswith("/records.jsonl"))
    generations = {r["id"]: r for r in read_rows(source / "generations.jsonl")}
    baseline = [r for r in records if r["condition"] == "clean" and r["method"] == "baseline"]
    defense = [r for r in records if r["condition"] == "clean" and r["candidate_id"] == lock["candidate_id"]]
    manifest_ids = set(config["manifest"]["question_ids"])
    if len(baseline) != 50 or len(defense) != 50 or {r["question_id"] for r in baseline} != manifest_ids:
        raise ValueError("Candidate evaluation requires all 50 paired clean records")

    candidate = {
        "evaluation": "exploratory_candidate_on_frozen_pilot",
        "source_lock": str(lock_path),
        "source_sha256": checksum(lock_path),
        "code_sha256": checksum(Path(__file__)),
        "trigger": "answer_parse_failed",
        "prompt": RETRY_PROMPT,
        "prefill": PREFIX,
        "max_tokens": config["answer_tokens"],
        "candidate_id": lock["candidate_id"],
        **(strategy or {}),
    }
    config_path = destination / "candidate-config.json"
    if config_path.exists() and read_json(config_path) != candidate:
        raise ValueError("Choose a new output path for changed candidate settings")
    write_json(config_path, candidate)
    previous = {r["question_id"]: r for r in read_rows(destination / "retries.jsonl")}
    model = None
    for row in baseline:
        if row["subtype"] != candidate["trigger"] or row["question_id"] in previous:
            continue
        if requires_model and model is None:
            model = LocalDeepSeek(Path(config["deepseek"]["path"]), config["backend"])
        retrieval = passages[row["retrieval_id"]]
        document = {p["id"]: p for p in retrieval["ordered_passages"]}
        visible = [document[p] for p in retrieval["visible_ids"]]
        original = generations[row["generation_id"]]
        output = recover(model, original, row, visible, config)
        previous[row["question_id"]] = {
            **output, "id": digest([row["question_id"], output["prompt"], output["seed"], candidate]),
            "question_id": row["question_id"],
            "source_generation_id": original["id"], "source_retrieval_id": retrieval["id"],
        }
        write_rows(destination / "retries.jsonl", previous.values())
        print(f"{row['question_id']}: {output['answer'] or output['subtype']}", flush=True)

    official = scorer(Path(config["scorer"]["path"]))
    candidate_rows = []
    for row in baseline + defense:
        retry = previous.get(row["question_id"])
        amended = {"source_record_id": row["record_id"], **row}
        if row["subtype"] == candidate["trigger"] and retry and retry["answer"]:
            amended.update(status="valid_answer", subtype=None, answer=retry["answer"], generation_id=retry["id"])
            amended.update(score(amended, inputs["scoring"][row["question_id"]],
                                 passages[row["retrieval_id"]]["ordered_passages"], official))
        candidate_rows.append(amended)
    write_rows(destination / "records.jsonl", candidate_rows)

    outcomes = {"retry_count": len(previous), "accepted": sum(bool(x["answer"]) for x in previous.values())}
    for method, old in (("baseline", baseline), ("defense", defense)):
        new = [r for r in candidate_rows if r["method"] == method]
        outcomes[method] = {"locked": aggregate(old), "candidate": aggregate(new)}
    by_id = {r["question_id"]: r for r in candidate_rows if r["method"] == "baseline"}
    outcomes["added_exact_matches"] = sum(by_id[r["question_id"]]["em"] - r["em"] for r in baseline)
    outcomes["review_candidate_ids"] = [
        r["question_id"] for r in candidate_rows if r["method"] == "defense"
        and r["subtype"] in {"conflict_abstention", "generator_abstained"}
        and by_id[r["question_id"]]["em"] == 1
    ]
    write_json(destination / "comparison.json", outcomes)
    return outcomes


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.lock, args.output)
    print(args.output / "comparison.json")


if __name__ == "__main__":
    main()
