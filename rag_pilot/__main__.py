"""Command line entry for the offline pilot."""

import argparse
import os
import platform
import re
from pathlib import Path

from .data import default_source, prepare


def options(parser):
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--bge", type=Path, default=Path("inputs/pilot/models/bge"))
    default_backend = "mlx" if platform.system() == "Darwin" and platform.machine() == "arm64" else "torch"
    parser.add_argument("--backend", choices=("mlx", "torch"), default=default_backend)
    parser.add_argument("--deepseek", type=Path)
    parser.add_argument("--scorer", type=Path, default=Path("inputs/pilot/hotpot_evaluate_v1.py"))
    parser.add_argument("--controlled", type=Path)
    parser.add_argument("--reuse-baseline", help="Source run with a complete and identical clean baseline")
    parser.add_argument("--replay-judgments", help="Reparse cached model responses under identical inference settings")
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--context-tokens", type=int, default=3072)
    parser.add_argument("--answer-tokens", type=int, default=192)
    parser.add_argument("--judge-tokens", type=int, default=224)
    parser.add_argument("--thresholds", nargs="+", type=int, choices=(2, 3), default=[2, 3])


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    p = argparse.ArgumentParser(description="Offline HotpotQA pilot")
    p.add_argument("--output", type=Path, default=Path("artifacts/rag-pilot"))
    sub = p.add_subparsers(dest="command", required=True)
    sample = sub.add_parser("sample")
    sample.add_argument("--data", type=Path, default=Path("inputs/pilot/hotpot-dev-distractor.parquet"))
    sample.add_argument("--source")
    smoke = sub.add_parser("smoke")
    options(smoke)
    smoke.add_argument("--limit", type=int, choices=range(3, 6), default=3)
    smoke.add_argument("--baseline-only", action="store_true")
    smoke.add_argument("--controlled-only", action="store_true")
    run = sub.add_parser("run")
    options(run)
    export = sub.add_parser("review")
    export.add_argument("--run-id", required=True)
    finish = sub.add_parser("finalize")
    finish.add_argument("--run-id", required=True)
    finish.add_argument("--approved-candidate")
    finish.add_argument("--reviewer")
    finish.add_argument("--clean-complementary-id")
    finish.add_argument("--version", default="1.0.0")
    verify = sub.add_parser("verify-lock")
    verify.add_argument("lock", type=Path)
    verify.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    try:
        if args.command == "sample":
            print(prepare(args.data, args.output, args.source or default_source(args.data)))
            return
        if hasattr(args, "run_id") and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run_id):
            raise ValueError("Run ID must contain letters, digits, underscores, or hyphens")
        if args.command == "review":
            from .review import export_review

            print(export_review(args.output / "runs" / args.run_id))
            return
        if args.command in {"finalize", "verify-lock"}:
            from .finalize import finalize, verify_lock

            if args.command == "finalize":
                print(finalize(args))
            else:
                result = verify_lock(args.lock, smoke=args.smoke)
                print("Lock and referenced artifact digests verified.")
                if result:
                    import json

                    print(json.dumps(result, ensure_ascii=False))
            return
        from .paired import execute

        args.mode = "pilot"
        if args.command == "smoke":
            args.mode = "baseline-smoke" if args.baseline_only else "smoke"
            if args.controlled_only:
                if args.baseline_only or not args.controlled:
                    raise ValueError("Controlled smoke requires --controlled and no --baseline-only")
                args.mode = "controlled-smoke"
        if any(value <= 0 for value in (args.depth, args.context_tokens, args.answer_tokens, args.judge_tokens)):
            raise ValueError("Retrieval depth and token budgets must be positive")
        if len(set(args.thresholds)) != len(args.thresholds):
            raise ValueError("Thresholds must be distinct")
        if args.reuse_baseline and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.reuse_baseline):
            raise ValueError("Invalid baseline source run ID")
        if args.replay_judgments and (
            not args.reuse_baseline or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.replay_judgments)
        ):
            raise ValueError("Judgment replay requires a valid source run and --reuse-baseline")
        if args.deepseek is None:
            folder = "deepseek-mlx" if args.backend == "mlx" else "deepseek"
            args.deepseek = Path("inputs/pilot/models") / folder
        manifests = list((args.output / "manifests").glob("*.json"))
        manifest = args.manifest
        if manifest is None:
            if len(manifests) != 1:
                raise ValueError("Specify --manifest when the output does not contain exactly one manifest")
            manifest = manifests[0]
        directory, summary = execute(args, manifest)
        print(directory / "candidates.json")
        if args.mode in {"baseline-smoke", "smoke"} and not summary["baseline"].get("coverage"):
            raise ValueError("Smoke run did not produce a usable baseline answer")
    except (OSError, ValueError, KeyError, ImportError, RuntimeError) as exc:
        p.exit(1, f"rag-pilot: {exc}\n")


if __name__ == "__main__":
    main()
