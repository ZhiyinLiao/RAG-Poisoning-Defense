"""Run the evidence-reranking extension of the frozen RAG evaluation."""

import argparse
from pathlib import Path

from rag_formal.bouchet import BouchetBackend
from rag_formal.io import ROOT, formal_inputs, formal_manifest, token, verified
from rag_formal.stage3.__main__ import CASES, four_inputs
from rag_pilot.files import checksum, digest, read_json

from .report import render_report
from .run import (POLICIES, bound_run, check_runtime, execute_policies, freeze_lock, load_parent_lock,
                  preflight, preset_settings, run_diagnostic, run_state, validate_rerank_lock)
from .score import score_diagnostic, score_formal


def parser_for_commands():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Formal evaluation artifacts directory")
    subcommands = parser.add_subparsers(dest="command", required=True)
    for name in ("diagnose", "score-diagnostic", "freeze", "preflight", "run", "score", "report"):
        command = subcommands.add_parser(name)
        command.add_argument("--diagnostic-run-id" if name == "freeze" else "--run-id", required=True)
        if name in {"diagnose", "score-diagnostic"}:
            command.add_argument("--diagnostic-manifest", type=Path, required=True)
        if name in {"diagnose", "score-diagnostic", "freeze", "preflight", "run", "score"}:
            command.add_argument("--parent-lock", type=Path, required=name != "score-diagnostic")
        if name in {"preflight", "run", "score"}:
            command.add_argument("--lock", type=Path, required=True)
        if name in {"preflight", "score"}:
            command.add_argument("--reference-run-id", required=True)
        if name == "freeze":
            command.add_argument("--output", type=Path, required=True)
    return parser


def formal_command(args, run_id, directory, manifest, parent):
    _, inputs, questions, corpora = formal_inputs(args.root, manifest, args.parent_lock)
    if args.command == "score":
        runtime = None
    else:
        runtime = check_runtime(parent)
    lock = read_json(args.lock)
    validate_rerank_lock(lock, parent)
    state = run_state(run_id, "formal", questions, corpora, lock, parent["input_digests"])
    if runtime is not None:
        torch, execution = runtime
        config = {**parent, "depth": lock["settings"]["candidate_depth"]}

        def backend_factory():
            return BouchetBackend(torch, execution, corpora, config, directory)

    if args.command == "run":
        records = execute_policies(directory, run_id, "formal", questions, corpora, parent, lock,
                                   parent["input_digests"], backend_factory)
        count = sum(map(len, records.values()))
        if count != 2400:
            raise ValueError(f"Expected 2,400 formal records, found {count}")
        return f"{count} formal records: {directory}"
    reference = args.root / "runs" / token(args.reference_run_id)
    if args.command == "preflight":
        return preflight(directory, state, questions, parent, reference, backend_factory)

    controlled = verified(Path(inputs["controlled"]["scoring_path"]), parent["input_digests"]["controlled_scoring"])
    if controlled["corpus_digest"] != state["corpora"]["controlled"]:
        raise ValueError("Controlled scoring labels refer to a different corpus")
    gold = verified(args.root / "generated/scoring.json", parent["input_digests"]["clean_scoring"])
    with bound_run(directory, state):
        return score_formal(directory, state, questions, parent, reference, gold, controlled)


def run_command(args):
    run_id = token(args.diagnostic_run_id if args.command == "freeze" else args.run_id)
    directory = args.root / "rerank" / "runs" / run_id
    if args.command == "report":
        with bound_run(directory, read_json(directory / "run-config.json")):
            return render_report(directory)

    manifest = formal_manifest(args.root)
    args.parent_lock = args.parent_lock or args.root / "config/lock-v1.0.0.json"
    parent = load_parent_lock(args.parent_lock, manifest)
    if args.command in {"diagnose", "score-diagnostic"}:
        spec, questions, corpora = four_inputs(args.diagnostic_manifest, manifest)
        if args.command == "diagnose":
            results = run_diagnostic(directory, run_id, questions, corpora, parent, digest(spec))
            return f"{sum(map(len, results.values()))} diagnostic records: {directory}"
        labels = spec["scoring"]
        offline = verified(args.diagnostic_manifest.parent / labels["file"], labels["digest"])
        with bound_run(directory, read_json(directory / "run-config.json")):
            return score_diagnostic(directory, spec, questions, corpora, parent, offline, manifest["question_ids"])

    if args.command == "freeze":
        state = read_json(directory / "run-config.json")
        with bound_run(directory, state):
            diagnostic = read_json(directory / "diagnostic.json")
            if (state["mode"] != "diagnostic" or state["run_id"] != run_id
                    or diagnostic["run_id"] != run_id or diagnostic["input_identity"] != state["input_identity"]
                    or diagnostic["config"] != state["config"] or diagnostic["question_ids"] != list(CASES)
                    or diagnostic["question_ids"] != state["question_ids"]
                    or diagnostic["config"]["settings"] != preset_settings(parent)
                    or diagnostic["metrics_digest"] != digest(read_json(directory / "metrics.json"))
                    or any(diagnostic["record_sha256"][policy] != checksum(directory / policy / "records.jsonl")
                           for policy in POLICIES)):
                raise ValueError("Diagnostic report does not match the accepted run or preset parameters")
            return freeze_lock(args.output, diagnostic, parent, manifest["question_ids"])
    return formal_command(args, run_id, directory, manifest, parent)


def main(argv=None):
    parser = parser_for_commands()
    args = parser.parse_args(argv)
    try:
        print(run_command(args))
    except (KeyError, OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"rag_formal.rerank: {exc}\n")


if __name__ == "__main__":
    main()
