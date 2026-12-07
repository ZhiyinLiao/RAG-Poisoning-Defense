"""Prepare, run and score formal RAG evaluations."""

import argparse
import json
from pathlib import Path

from rag_pilot.files import checksum, digest, read_json, write_json
from rag_pilot.scoring import scorer

from .bouchet import BouchetBackend, live_config, slurm_cuda
from .controlled import CONTROLLED_DIR, build_controlled, verify_controlled
from .io import (PILOT_LOCK, PROBE_QUESTION, ROOT, SCORER, diagnostic_inputs, formal_inputs,
                 formal_manifest, prepare_diagnostic, token, verified)
from .run import execute, score_run


def probe(root, diagnostic_manifest, output):
    torch, execution = slurm_cuda()
    manifest = formal_manifest(root)
    spec, questions, corpora = diagnostic_inputs(diagnostic_manifest, manifest)
    question = next((row for row in questions if row["id"] == PROBE_QUESTION), None)
    if question is None:
        raise ValueError("Diagnostic manifest is missing the historical Riverside Church question")
    reference = verified(diagnostic_manifest.parent / spec["mlx_reference"], spec["mlx_reference_digest"])
    if reference["question_id"] != question["id"]:
        raise ValueError("Historical MLX reference does not match the probe question")
    config = live_config(torch, execution)
    output.parent.mkdir(parents=True, exist_ok=True)
    backend = BouchetBackend(torch, execution, corpora, config, output.parent)

    def compare(visible):
        return {"judgment": backend.judge(question, visible), "generation": backend.generate(question, visible)}

    old_retrieval = reference["retrieval"]
    old_passages = {p["id"]: p for p in old_retrieval["ordered_passages"]}
    visible = [old_passages[pid] for pid in old_retrieval["visible_ids"]]
    fixed = compare(visible)
    retrieval = backend.retrieve("clean", question)
    retrieved = {p["id"]: p for p in retrieval["ordered_passages"]}
    live = compare([retrieved[pid] for pid in retrieval["visible_ids"]])
    approved = all(result["generation"]["answer"] and "level" in result["judgment"]
                   for result in (fixed, live))
    comparisons = {
        "same_answer_prompt": fixed["generation"]["prompt"] == reference["generation"]["prompt"],
        "same_judgment_prompt": fixed["judgment"]["prompt"] == reference["judgment"]["prompt"],
        "same_answer_seed": fixed["generation"]["seed"] == reference["generation"]["seed"],
        "same_judgment_seed": fixed["judgment"]["seed"] == reference["judgment"]["seed"],
        "same_answer": fixed["generation"]["answer"] == reference["generation"]["answer"],
        "same_release_decision": ("level" in fixed["judgment"]
                                  and (fixed["judgment"]["level"] < config["threshold"])
                                  == (reference["judgment"]["level"] < config["threshold"])),
        "same_live_retrieval_order": list(retrieved) == list(old_passages),
        "same_live_context_order": retrieval["visible_ids"] == old_retrieval["visible_ids"],
    }
    evidence = {
        "passed": approved, "question": question, "execution": backend.execution,
        "config": config, "load_seconds": backend.load_seconds,
        "diagnostic_manifest_digest": digest(spec), "mlx_reference": reference, "comparisons": comparisons,
        "cuda_frozen_mlx_context": {**fixed, "visible_ids": old_retrieval["visible_ids"]},
        "cuda_live": {**live, "retrieval": retrieval},
    }
    write_json(output, evidence)
    if not approved:
        raise ValueError(f"CUDA probe did not produce valid answers and parsed judgments: {output}")
    return output


def clean_smoke(args, manifest):
    spec, questions, corpora = diagnostic_inputs(args.diagnostic_manifest, manifest)
    evidence = read_json(args.probe_result)
    if (not evidence["passed"] or evidence["execution"]["site"] != "ycrc-bouchet"
            or evidence["diagnostic_manifest_digest"] != digest(spec)):
        raise ValueError("T007 evidence must pass for this diagnostic manifest")
    torch, execution = slurm_cuda()
    config = live_config(torch, execution)
    if config != evidence["config"]:
        raise ValueError("Diagnostic runtime differs from the runtime validated by T007")
    directory = args.root / "diagnostic" / token(args.run_id)
    rows = execute(directory, args.run_id, "diagnostic", questions, corpora, config,
                   lambda: BouchetBackend(torch, execution, corpora, config, directory),
                   input_identity=digest(spec))
    print(f"{len(rows)} diagnostic records: {directory / 'records.jsonl'}")


def score_diagnostic(args, manifest, official):
    spec, questions, corpora = diagnostic_inputs(args.diagnostic_manifest, manifest)
    directory = args.root / "diagnostic" / token(args.run_id)
    state = read_json(directory / "run-config.json")
    if (state["mode"] != "diagnostic" or state["question_ids"] != spec["question_ids"]
            or state["questions_digest"] != digest(questions)
            or state["input_identity"] != digest(spec)
            or state["corpora"] != {"clean": corpora["clean"]["digest"]}):
        raise ValueError("Diagnostic scoring inputs do not match the run")
    gold = verified(args.diagnostic_manifest.parent / spec["scoring"], spec["scoring_digest"])
    metrics = score_run(directory, gold, official)
    checks = {"observed_shared_valid_answer": metrics["arms"]["clean/defense"]["coverage"] > 0}
    output = args.root / "diagnostic/clean-pair.json"
    write_json(output, {"passed": all(checks.values()), "run_id": args.run_id,
                        "diagnostic_manifest_digest": digest(spec), "formal_overlap": 0,
                        "offline_scoring_digest": spec["scoring_digest"],
                        "scorer_sha256": checksum(SCORER), "checks": {**metrics["checks"], **checks},
                        "records": str(directory / "records.jsonl"), "metrics": str(directory / "metrics.json"),
                        "scored": str(directory / "scored.jsonl"), "arms": metrics["arms"]})
    if not all(checks.values()):
        raise ValueError(f"No example of both methods returning the shared valid answer: {output}")
    print(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify-inputs", help="Recheck the locked clean and pilot inputs offline")
    build = commands.add_parser("build-controlled", help="Assemble explicitly authored controlled inputs offline")
    verify = commands.add_parser("verify-controlled", help="Verify the complete controlled corpus and scoring files offline")
    build.add_argument("--authoring", type=Path, required=True)
    for command in (build, verify):
        command.add_argument("--controlled-dir", type=Path, default=CONTROLLED_DIR)
    commands.add_parser("prepare-diagnostic", help="Package historical off-list questions and MLX reference")
    probe_parser = commands.add_parser("probe", help="Run the Bouchet CUDA single-question check")
    smoke = commands.add_parser("smoke", help="Run the Bouchet clean two-arm diagnostic")
    score = commands.add_parser("score", help="Score already saved records offline")
    run = commands.add_parser("run", help="Run the formal evaluation from a verified frozen configuration")
    for command in (probe_parser, smoke):
        command.add_argument("--diagnostic-manifest", type=Path, required=True)
    probe_parser.add_argument("--output", type=Path)
    smoke.add_argument("--conditions", nargs="+", choices=("clean",), default=["clean"])
    smoke.add_argument("--probe-result", type=Path)
    smoke.add_argument("--run-id", default="clean-pair-001")
    score.add_argument("--diagnostic-manifest", type=Path)
    score.add_argument("--run-id", required=True)
    run.add_argument("--run-id", required=True)
    run.add_argument("--lock", type=Path, required=True)
    args = parser.parse_args(argv)

    try:
        manifest = formal_manifest(args.root)
        if args.command == "build-controlled":
            build_controlled(args.root, manifest, args.controlled_dir, args.authoring)
            print(args.controlled_dir / "corpus.json")
            print(args.controlled_dir / "scoring.json")
            return
        if args.command == "verify-controlled":
            print(verify_controlled(args.root, manifest, args.controlled_dir))
            return
        if args.command == "prepare-diagnostic":
            print(prepare_diagnostic(args.root))
            return
        if args.command == "verify-inputs":
            questions = verified(args.root / "generated/questions.json", manifest["questions_sha256"])
            passages = verified(args.root / "generated/clean-corpus.json", manifest["corpus_sha256"])
            gold = verified(args.root / "generated/scoring.json", manifest["scoring_sha256"])
            if ([row["id"] for row in questions] != manifest["question_ids"] or set(gold) != set(manifest["question_ids"])
                    or len({row["id"] for row in passages}) != manifest["clean_passage_count"]):
                raise ValueError("Formal input keys or counts are inconsistent")
            print(json.dumps({"questions": len(questions), "clean_passages": len(passages), "pilot_overlap": 0,
                              "manifest_sha256": checksum(args.root / "manifest.json"),
                              "pilot_lock_sha256": checksum(PILOT_LOCK)}))
            return
        if args.command == "probe":
            print(probe(args.root, args.diagnostic_manifest, args.output or args.root / "diagnostic/cuda-one.json"))
            return
        if args.command == "smoke":
            args.probe_result = args.probe_result or args.root / "diagnostic/cuda-one.json"
            clean_smoke(args, manifest)
            return
        if args.command == "run":
            config, _, questions, corpora = formal_inputs(args.root, manifest, args.lock)
            torch, execution = slurm_cuda()
            runtime = live_config(torch, execution)
            if {key: value for key, value in config.items() if key not in {"config_id", "input_digests"}} != {
                key: value for key, value in runtime.items() if key != "config_id"
            }:
                raise ValueError("Runtime does not match the frozen model and execution settings")
            directory = args.root / "runs" / token(args.run_id)
            rows = execute(directory, args.run_id, "formal", questions, corpora, config,
                           lambda: BouchetBackend(torch, execution, corpora, config, directory))
            print(f"{len(rows)} formal records: {directory / 'records.jsonl'}")
            return
        if checksum(SCORER) != read_json(PILOT_LOCK)["settings"]["scorer"]["sha256"]:
            raise ValueError("HotpotQA evaluator differs from the pilot")
        official = scorer(SCORER)
        if args.diagnostic_manifest:
            score_diagnostic(args, manifest, official)
            return
        directory = args.root / "runs" / token(args.run_id)
        state = read_json(directory / "run-config.json")
        versions = state["config"]["input_digests"]
        if (state["mode"] != "formal" or state["question_ids"] != manifest["question_ids"]
                or versions["manifest"] != digest(manifest) or versions["scorer"] != checksum(SCORER)):
            raise ValueError("Run state does not match formal scoring inputs")
        controlled_input = read_json(args.root / "verified-inputs.json")["controlled"]
        labels = verified(Path(controlled_input["scoring_path"]), versions["controlled_scoring"])
        if labels["corpus_digest"] != state["corpora"]["controlled"]:
            raise ValueError("Controlled scoring labels refer to a different corpus")
        gold = verified(args.root / "generated/scoring.json", versions["clean_scoring"])
        score_run(directory, gold, official, labels)
        print(directory / "metrics.json")
    except (KeyError, OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"rag_formal: {exc}\n")


if __name__ == "__main__":
    main()
