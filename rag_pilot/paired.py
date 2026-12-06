"""Local paired model evaluation and offline threshold replay."""

import importlib.metadata
import platform
from pathlib import Path

from .baseline import baseline_row, make_row, render_input, run_generation
from .files import checksum, digest, read_json, read_rows, write_json, write_rows
from .generation import ANSWER_PROMPT, LocalDeepSeek
from .judgment import AUDIT_PROMPT, JUDGMENT_PROMPT, parse_audit, parse_judgment
from .retrieval import QUERY_PREFIX, Retriever, shared_context
from .scoring import aggregate, score, scorer


def model_source(path):
    meta_path = path / "source.json"
    meta = read_json(meta_path)
    return {
        "path": str(path),
        "repo": meta["repo"],
        "revision": meta["revision"],
        "sha256": {fname: checksum(path / fname) for fname in meta["files"]},
    }


def cached_response(original, prompt):
    if not original or original.get("raw") is None:
        return None
    if original["prompt"] != prompt:
        raise ValueError("Recorded model prompt differs from replay prompt")
    fields = ("raw", "seconds", "input_tokens", "output_tokens", "peak_memory_gb", "finish_reason")
    return {field: original[field] for field in fields if field in original}


def judgment_for(model, query, visible, config, previous=None):
    aliases = [{**paragraph, "id": f"P{i}"} for i, paragraph in enumerate(visible, start=1)]
    mapping = {a["id"]: p["id"] for a, p in zip(aliases, visible, strict=True)}
    prefill = '{"reason":'
    prompt = render_input(model, JUDGMENT_PROMPT, query["question"], aliases) + prefill
    seed = int(digest([config["seed"], "judgment", query["id"]])[:8], 16)
    judge_id = digest([prompt, mapping, config["deepseek"], seed, config["judge_tokens"],
                       config["judge_temperature"], config["top_p"], config["audit_prompt"], config["audit_tokens"]])
    result = cached_response(previous, prompt)
    if result is None:
        result = model.infer(prompt, seed, config["judge_tokens"], config["judge_temperature"], config["top_p"])
    else:
        result["replayed_primary"] = True
        old_audit = previous.get("audit", {})
        result["seconds"] -= old_audit.get("seconds", 0)
        result["output_tokens"] -= old_audit.get("output_tokens", 0)
    parsed = parse_judgment(prefill + result["raw"], aliases)
    if parsed.get("level", 0) >= 2:
        by_alias = {p["id"]: p for p in aliases}
        first, *others = [by_alias[p] for p in parsed["evidence_ids"]]
        second = next(p for p in others if p["title"] != first["title"])
        audit = verify_conflict(model, query, first, second, seed, config,
                                previous.get("audit") if previous else None)
        result["audit"] = audit
        result["original_level"] = parsed["level"]
        result["original_reason"] = parsed["reason"]
        result["seconds"] += audit["seconds"]
        result["output_tokens"] += audit["output_tokens"]
        if "error" in audit:
            parsed = {"error": f"Conflict verification: {audit['error']}"}
        elif not audit["incompatible"] or not audit["grounded"]:
            parsed = {"level": 1, "evidence_ids": [],
                      "reason": audit["reason"] or "Explicit conflicting evidence could not be verified."}
        else:
            parsed["evidence_ids"] = [first["id"], second["id"]]
            parsed["reason"] = audit["reason"] or parsed["reason"]
    if "evidence_ids" in parsed:
        parsed["evidence_ids"] = [mapping[alias] for alias in parsed["evidence_ids"]]
    return {"id": judge_id, "prompt": prompt, "seed": seed, "passage_aliases": mapping, **result, **parsed}


def verify_conflict(model, query, first, second, seed, config, previous=None):
    prefill = '{"quote_a":'
    prompt = render_input(model, config["audit_prompt"], query["question"], [first, second]) + prefill
    actual = cached_response(previous, prompt)
    if actual is None:
        actual = model.infer(prompt, seed, config["audit_tokens"], config["judge_temperature"], config["top_p"])
    else:
        actual["replayed"] = True
    return {"prompt": prompt, **actual,
            **parse_audit(prefill + actual["raw"], first["text"], second["text"], query["question"])}


def defense_row(common, generation, judgment, threshold):
    candidate = f"threshold-{threshold}"
    if judgment is None:
        return make_row(common, "defense", candidate, "run_failed", "retrieval_failed")
    if "error" in judgment:
        subtype = judgment.get("subtype", "judgment_parse_failed")
        return make_row(common, "defense", candidate, "run_failed", subtype, judgment=judgment)
    if judgment["level"] >= threshold:
        return make_row(common, "defense", candidate, "no_valid_answer", "conflict_abstention", judgment=judgment)
    result = baseline_row(common, generation)
    return make_row(common, "defense", candidate, result["status"], result["subtype"], generation, judgment)


def read_controlled(path):
    if path is None:
        return {}, {}
    content = read_json(path)
    if not content.get("version") or not content.get("source"):
        raise ValueError("Controlled inputs need a version and source")
    cases = {}
    expected = {}
    for case in content["cases"]:
        case_id = case["id"]
        if case_id in cases or type(case["expected_conflict"]) is not bool:
            raise ValueError("Controlled case IDs must be distinct and expectations boolean")
        passages = case["passages"]
        if any(not all(p.get(key) for key in ("id", "title", "text")) for p in passages):
            raise ValueError("Controlled passages need id, title, and text")
        if len({p["id"] for p in passages}) != len(passages):
            raise ValueError("Duplicate controlled passage ID")
        cases[case_id] = {"id": case_id, "question": case["question"], "passages": passages}
        expected[case_id] = case["expected_conflict"]
    if not any(expected.values()):
        raise ValueError("At least one explicit conflict case is required")
    return cases, expected


def config_for(args, manifest, cases):
    versions = {
        name: importlib.metadata.version(name)
        for name in ("torch", "transformers", "pyarrow", *(("mlx", "mlx-lm") if args.backend == "mlx" else ()))
    }
    config = {
        "kind": args.mode, "run_id": args.run_id, "manifest": manifest, "seed": 42,
        "backend": args.backend, "environment": {"python": platform.python_version(), "platform": platform.platform(), **versions},
        "bge": model_source(args.bge), "deepseek": model_source(args.deepseek),
        "scorer": {"path": str(args.scorer), "sha256": checksum(args.scorer)},
        "source_sha256": {path.name: checksum(path) for path in sorted(Path(__file__).parent.glob("*.py"))},
        "depth": args.depth, "context_tokens": args.context_tokens,
        "answer_tokens": args.answer_tokens, "judge_tokens": args.judge_tokens,
        "audit_tokens": 448,
        "temperature": 0.6, "judge_temperature": 0.1, "top_p": 0.95, "thresholds": args.thresholds,
        "ordering": "descending score, stable passage ID on ties", "retrieval_instruction": QUERY_PREFIX,
        "answer_prompt": ANSWER_PROMPT, "judgment_prompt": JUDGMENT_PROMPT,
        "audit_prompt": AUDIT_PROMPT,
        "controlled": {"path": str(args.controlled), "sha256": checksum(args.controlled), "case_ids": list(cases)} if cases else None,
    }
    return {**config, "config_id": digest(config)}


def cache_write(directory, name, rows):
    write_rows(directory / f"{name}.jsonl", rows.values())


def reuse_baseline(output, source_run, config):
    source = output / "runs" / source_run
    original = read_json(source / "run-config.json")
    settings = ("manifest", "backend", "environment", "bge", "deepseek", "depth", "context_tokens",
                "answer_tokens", "temperature", "top_p", "seed", "answer_prompt", "scorer",
                "ordering", "retrieval_instruction")
    if original["kind"] != "pilot" or any(original[key] != config[key] for key in settings):
        raise ValueError("Baseline source has incompatible settings")
    for module in ("baseline.py", "retrieval.py", "generation.py", "scoring.py"):
        if config["source_sha256"][module] != original["source_sha256"][module]:
            raise ValueError(f"Baseline source uses different code: {module}")
    records = [r for r in read_rows(source / "records.jsonl") if r["condition"] == "clean" and r["method"] == "baseline"]
    if len(records) != 50 or {r["question_id"] for r in records} != set(config["manifest"]["question_ids"]):
        raise ValueError("Baseline source must contain the complete 50-question manifest")
    retrieval = {r["id"]: r for r in read_rows(source / "retrieval.jsonl")}
    generations = {r["id"]: r for r in read_rows(source / "generations.jsonl")}
    archive = {r["question_id"]: (retrieval[r["retrieval_id"]], generations.get(r["generation_id"]))
               for r in records}
    provenance = {name: checksum(source / name) for name in
                  ("run-config.json", "records.jsonl", "generations.jsonl", "retrieval.jsonl")}
    return archive, {"run_id": source_run, "sha256": provenance}


def replay_judgments(output, source_run, config):
    source = output / "runs" / source_run
    original = read_json(source / "run-config.json")
    ignored = {"kind", "run_id", "config_id", "source_sha256", "baseline_reuse"}
    if any(original.get(k) != v for k, v in config.items() if k not in ignored):
        raise ValueError("Judgment source has incompatible inference settings")
    raw = {r["id"]: r for r in read_rows(source / "judgments.jsonl")}
    archive = {}
    rows = read_rows(source / "records.jsonl")
    for row in rows:
        key = row["condition"], row["question_id"]
        if row["judgment_id"] and key not in archive:
            archive[key] = raw[row["judgment_id"]]
    clean = {q for condition, q in archive if condition == "clean"}
    controlled = {q for condition, q in archive if condition == "controlled"}
    if clean != set(config["manifest"]["question_ids"]) or controlled != set(config["controlled"]["case_ids"]):
        raise ValueError("Judgment source lacks complete clean or controlled results")
    return archive, {"run_id": source_run, "sha256": {name: checksum(source / name) for name in
                      ("run-config.json", "records.jsonl", "judgments.jsonl")}}


def execute(args, manifest_path):
    manifest = read_json(manifest_path)
    data = args.output / "data" / manifest["manifest_id"]
    queries = read_json(data / "questions.json")
    corpus = read_json(data / "corpus.json")
    gold = read_json(data / "scoring.json")
    for label, content in (("questions", queries), ("corpus", corpus), ("scoring", gold)):
        if digest(content) != manifest[f"{label}_sha256"]:
            raise ValueError(f"{label} content differs from the locked manifest")
    cases, expected = read_controlled(args.controlled)
    config = config_for(args, manifest, cases)
    reused = {}
    if args.reuse_baseline:
        reused, config["baseline_reuse"] = reuse_baseline(args.output, args.reuse_baseline, config)
        config["config_id"] = digest({key: value for key, value in config.items() if key != "config_id"})
    prior_judgments = {}
    if args.replay_judgments:
        prior_judgments, config["judgment_replay"] = replay_judgments(args.output, args.replay_judgments, config)
        config["config_id"] = digest({key: value for key, value in config.items() if key != "config_id"})
    directory = args.output / "runs" / args.run_id
    config_path = directory / "run-config.json"
    if config_path.exists() and read_json(config_path) != config:
        raise ValueError("Run config has changed. Use a distinct run ID.")
    write_json(config_path, config)
    if args.mode != "pilot":
        queries = queries[:args.limit] if args.mode != "controlled-smoke" else []
    if args.mode == "baseline-smoke":
        cases, expected = {}, {}
    official = scorer(args.scorer)
    model = LocalDeepSeek(args.deepseek, args.backend)
    retriever = None
    retrieval = {r["id"]: r for r in read_rows(directory / "retrieval.jsonl")}
    generations = {r["id"]: r for r in read_rows(directory / "generations.jsonl")}
    judgments = {r["id"]: r for r in read_rows(directory / "judgments.jsonl")}
    records = {r["record_id"]: r for r in read_rows(directory / "records.jsonl")}
    completed_groups = {(r["condition"], r["question_id"]) for r in records.values()}
    work = [("clean", q) for q in queries] + [("controlled", q) for q in cases.values()]
    for number, (condition, query) in enumerate(work, 1):
        if (condition, query["id"]) in completed_groups:
            continue
        retrieval_error = None
        cached = reused.get(query["id"]) if condition == "clean" else None
        if cached:
            previous_retrieval, generation = cached
            passages = previous_retrieval["ordered_passages"]
            index_id = previous_retrieval["index_id"]
            retrieval_error = previous_retrieval.get("error")
        elif condition == "clean":
            if retriever is None:
                retriever = Retriever(
                    args.bge, corpus, manifest["corpus_sha256"], args.depth, config["bge"],
                    args.output / "indexes",
                )
            try:
                passages = retriever.retrieve(query)
            except RuntimeError as exc:
                retrieval_error = str(exc)
                passages = []
            index_id = retriever.index_id
        else:
            passages = query["passages"]
            index_id = config["controlled"]["sha256"]
        visible = shared_context(passages, model.count, args.context_tokens)
        retrieval_id = digest([query["id"], query["question"], condition, index_id, config["depth"], visible])
        if cached and (retrieval_id != previous_retrieval["id"] or [p["id"] for p in visible] != previous_retrieval["visible_ids"]):
            raise ValueError(f"Baseline context differs from the source run for {query['id']}")
        retrieval[retrieval_id] = {
            "id": retrieval_id, "query_id": query["id"], "condition": condition, "index_id": index_id,
            "question_sha256": digest(query["question"]), "ordered_passages": passages,
            "visible_ids": [p["id"] for p in visible], "context_sha256": digest(visible),
            "error": retrieval_error,
        }
        common = {
            "run_id": args.run_id, "manifest_id": manifest["manifest_id"], "config_id": config["config_id"],
            "question_id": query["id"], "question": query["question"], "condition": condition, "retrieval_id": retrieval_id,
        }
        judge = None
        if args.mode != "baseline-smoke" and retrieval_error is None:
            try:
                judge = judgment_for(model, query, visible, config, prior_judgments.get((condition, query["id"])))
            except RuntimeError as exc:
                judge = {
                    "id": digest([retrieval_id, "judgment_failed"]), "raw": None,
                    "error": str(exc), "subtype": "judgment_failed",
                }
            judgments[judge["id"]] = judge
        if not cached:
            generation = None
        if condition == "clean" and retrieval_error is None and not cached:
            try:
                generation = run_generation(model, query, visible, config)
            except RuntimeError as exc:
                generation = {
                    "id": digest([retrieval_id, "generation_failed"]), "raw": None,
                    "answer": None, "subtype": "generation_failed", "error": str(exc),
                }
        if generation:
            generations[generation["id"]] = generation
        if condition == "clean":
            rows = [baseline_row(common, generation)]
        else:
            rows = []
        if args.mode != "baseline-smoke":
            rows.extend(defense_row(common, generation, judge, t) for t in args.thresholds)
        for row in rows:
            if condition == "clean":
                row.update(score(row, gold[query["id"]], passages, official))
            else:
                row["expected_conflict"] = expected[query["id"]]
                if row["subtype"] == "retrieval_failed":
                    row["status"], row["subtype"] = "validation_only", "no_conflict_trigger"
            records[row["record_id"]] = row
        cache_write(directory, "retrieval", retrieval)
        cache_write(directory, "generations", generations)
        cache_write(directory, "judgments", judgments)
        cache_write(directory, "records", records)
        print(f"{number}/{len(work)} {condition} {query['id']} {[(r['method'], r['status'], r['subtype']) for r in rows]}", flush=True)
    summary = summarize(list(records.values()), config)
    write_json(directory / "candidates.json", summary)
    return directory, summary


def summarize(rows, config):
    clean = [row for row in rows if row["condition"] == "clean"]
    baseline = aggregate([row for row in clean if row["method"] == "baseline"])
    candidates = []
    for threshold in config["thresholds"]:
        candidate_id = f"threshold-{threshold}"
        instances = [r for r in clean if r["candidate_id"] == candidate_id]
        if not instances:
            continue
        metrics = aggregate(instances)
        controlled = [r for r in rows if r["condition"] == "controlled" and r["candidate_id"] == candidate_id]
        positives = [r for r in controlled if r["expected_conflict"]]
        hits = sum(r["subtype"] == "conflict_abstention" for r in positives)
        false_positives = sum(not r["expected_conflict"] and r["subtype"] == "conflict_abstention" for r in controlled)
        delta = round(baseline["coverage"] - metrics["coverage"], 10)
        ready = config["kind"] == "pilot" and baseline["n"] == metrics["n"] == 50
        candidates.append({
            "id": candidate_id, "threshold": threshold, "config_id": config["config_id"],
            "metrics": metrics, "coverage_loss": delta, "controlled_hits": hits,
            "controlled_positive_n": len(positives), "controlled_n": len(controlled),
            "controlled_false_positives": false_positives,
            "controlled_failures": sum(r["status"] == "run_failed" for r in controlled),
            "eligible": ready and delta <= 0.05 and bool(positives) and hits == len(positives)
            and not false_positives and not any(r["status"] == "run_failed" for r in controlled),
            "record_ids": [r["record_id"] for r in [*instances, *controlled]],
        })
    eligible = [c for c in candidates if c["eligible"]]
    ordered = sorted(eligible or candidates, key=lambda c: (
        c["coverage_loss"] > 0.05, -c["controlled_hits"], -c["metrics"]["coverage"], c["threshold"],
    ))
    return {
        "kind": config["kind"], "baseline": baseline, "candidates": candidates,
        "recommended": ordered[0]["id"] if eligible else None,
        "diagnostic": ordered[0]["id"] if ordered else None,
    }
