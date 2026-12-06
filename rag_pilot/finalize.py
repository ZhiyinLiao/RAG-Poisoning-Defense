"""Freeze the approved, verified run and publish a pilot report."""

import re
from collections import Counter
from pathlib import Path
from datetime import datetime, timezone

from .baseline import run_generation
from .files import checksum, digest, read_json, read_rows, write_json, write_text
from .generation import LocalDeepSeek
from .paired import judgment_for, summarize
from .retrieval import Retriever, shared_context
from .review import candidate_text, verified_reviews
from .scoring import score, scorer


def finalize(args):
    directory = args.output / "runs" / args.run_id
    config = read_json(directory / "run-config.json")
    summary = read_json(directory / "candidates.json")
    records = read_rows(directory / "records.jsonl")
    fresh_summary = summarize(records, config)
    if any(summary[k] != v for k, v in fresh_summary.items()):
        raise ValueError("Candidate summary differs from the recorded run")
    if summary["kind"] != "pilot" or summary["baseline"]["n"] != 50:
        raise ValueError("Finalization requires a real 50-question clean pilot")
    if not args.reviewer:
        raise ValueError("Provide the reviewer who confirmed the case conclusions")
    expected = summary["recommended"] or summary["diagnostic"]
    if summary["recommended"]:
        if args.approved_candidate != expected:
            raise ValueError(f"Explicit approval is required for {expected}")
    elif args.approved_candidate:
        raise ValueError("No threshold qualifies for approval; omit --approved-candidate")
    reviews = verified_reviews(directory, expected)
    selected = next(item for item in summary["candidates"] if item["id"] == expected)
    manifest_ids = set(config["manifest"]["question_ids"])
    for method, candidate in (("baseline", None), ("defense", expected)):
        subset = [r for r in records if r["condition"] == "clean" and r["method"] == method and r["candidate_id"] == candidate]
        if len(subset) != 50 or {r["question_id"] for r in subset} != manifest_ids:
            raise ValueError("Full run does not match the commissioned question list")
    if not summary["baseline"]["statuses"].get("valid_answer"):
        raise ValueError("SC-001 requires an effective baseline generation")
    if not re.fullmatch(r"\d+\.\d+\.\d+", args.version):
        raise ValueError("Use a numeric major.minor.patch lock version")

    chosen = summary["recommended"]
    lock_path = None
    if chosen:
        ids = set(config["controlled"]["case_ids"])
        actual = {r["question_id"] for r in records if r["condition"] == "controlled" and r["candidate_id"] == chosen}
        if ids != actual or not selected["eligible"]:
            raise ValueError("SC-002 controlled validation was incomplete")
        clean_example = next((
            row for row in records if row["question_id"] == args.clean_complementary_id
            and row["condition"] == "clean" and row["candidate_id"] == chosen and row["status"] == "valid_answer"
        ), None)
        if clean_example is None:
            raise ValueError("Supply a reviewer-confirmed clean complementary case ID with a valid defense answer")
        lock_path = args.output / "config" / f"lock-v{args.version}.json"
        names = ("run-config.json", "records.jsonl", "retrieval.jsonl", "generations.jsonl",
                 "judgments.jsonl", "candidates.json", "review.csv")
        lock = {
            "version": args.version,
            "run_id": args.run_id,
            "candidate_id": chosen,
            "threshold": selected["threshold"],
            "reviewer": args.reviewer,
            "clean_complementary_id": args.clean_complementary_id,
            "settings": config,
            "artifacts": {str(directory / name): checksum(directory / name) for name in names},
            "metrics": selected["metrics"],
        }
        if lock_path.exists() and read_json(lock_path) != lock:
            raise ValueError("Lock version exists with different contents")
        verify_contents(lock)
        write_json(lock_path, lock)

    baseline = summary["baseline"]
    verdicts = dict(Counter(r["human_conclusion"] for r in reviews))
    judges = read_rows(directory / "judgments.jsonl")
    report = [
        "# RAG Pilot 报告", "",
        f"- 运行 ID {args.run_id}，规格题单 {config['manifest']['manifest_id']}。",
        f"- 数据版本 {config['manifest']['version']}，DeepSeek 快照 {config['deepseek']['revision']}。",
        f"- 审查者 {args.reviewer}，记录时间 {datetime.now(timezone.utc).isoformat(timespec='seconds')}。",
        f"- 干净基线 {baseline['n']} 题，覆盖率 {baseline['coverage']:.0%}，EM {baseline['em']:.1%}，"
        f"F1 {baseline['f1']:.1%}，支持文档召回 {baseline['support_recall']:.1%}。",
        f"- 候选 {expected} 的干净 EM {selected['metrics']['em']:.1%}，F1 {selected['metrics']['f1']:.1%}。",
        f"- 干净基线有 {baseline['reasons'].get('answer_parse_failed', 0)} 题答案解析失败、"
        f"{baseline['reasons'].get('generator_abstained', 0)} 题由生成器主动弃答。",
        f"- 判定阶段共 {len(judges)} 次，耗时 {sum(x.get('seconds', 0) for x in judges):.1f} 秒，"
        f"生成 {sum(x.get('output_tokens', 0) for x in judges)} tokens。", "",
        "## 阈值比较", "", *candidate_text(summary), "",
        "互补误触发按预登记用于判定验证的互补用例计数。受控用例单独报告。", "",
        *[f"- {row['question_id']}：{row['human_conclusion']}。{row['review_basis']}" for row in reviews],
        f"复核 {len(reviews)} 条。误判 {verdicts.get('误判', 0)} 条，"
        f"有充分依据的弃答 {verdicts.get('有充分依据的弃答', 0)} 条。", "",
        f"最终阈值 {selected['threshold']}，锁定配置 {lock_path}。"
        if chosen else "没有候选满足选参条件，阈值待定，SC-004 未通过。", "",
        *([summary["decision"]["basis"], ""] if summary.get("decision", {}).get("basis") else []),
        "可通过 [逐题记录](records.jsonl)、[候选汇总](candidates.json) 和 [运行配置](run-config.json) 复查结果。", "",
        "## 审查摘要", "",
        "- 核对题单、模型版本与基线指标，见开头运行记录和 FR-001、SC-001。",
        "- 核对受控结果、覆盖率和阈值选择，见「阈值比较」和 SC-002、FR-005。",
        "- 核对 [人工复核表](review.csv) 和锁定状态，见 T021、SC-003、SC-004。",
    ]
    report_path = directory / "report.md"
    write_text(report_path, "\n".join(report) + "\n")
    return report_path


def verify_contents(lock):
    for reference, expected in lock["artifacts"].items():
        if checksum(Path(reference)) != expected:
            raise ValueError(f"Locked artifact changed: {reference}")
    config = lock["settings"]
    for family in ("bge", "deepseek"):
        for file, expected in config[family]["sha256"].items():
            if checksum(Path(config[family]["path"]) / file) != expected:
                raise ValueError(f"Locked model file changed: {family}/{file}")
    source_run = next(Path(p).parent for p in lock["artifacts"] if p.endswith("/records.jsonl"))
    records = read_rows(source_run / "records.jsonl")
    output = source_run.parent.parent
    manifest = config["manifest"]
    data = output / "data" / manifest["manifest_id"]
    if read_json(output / "manifests" / f"{manifest['manifest_id']}.json") != manifest:
        raise ValueError("Locked question manifest changed")
    inputs = {part: read_json(data / f"{part}.json") for part in ("questions", "corpus", "scoring")}
    for name, payload in inputs.items():
        if digest(payload) != manifest[f"{name}_sha256"]:
            raise ValueError(f"Locked input changed: {name}")
    for label in ("scorer", "controlled"):
        source = config[label]
        if checksum(Path(source["path"])) != source["sha256"]:
            raise ValueError(f"Locked {label} source changed")
    passages = {record["id"]: record for record in read_rows(source_run / "retrieval.jsonl")}
    official = scorer(Path(config["scorer"]["path"]))
    for record in records:
        if record["condition"] != "clean":
            continue
        measures = score(record, inputs["scoring"][record["question_id"]],
                         passages[record["retrieval_id"]]["ordered_passages"], official)
        if any(record[k] != value for k, value in measures.items()):
            raise ValueError(f"Locked scoring could not be reproduced: {record['record_id']}")
    recalculated = summarize(records, config)
    candidate = next(row for row in recalculated["candidates"] if row["id"] == lock["candidate_id"])
    if candidate["metrics"] != lock["metrics"] or not candidate["eligible"]:
        raise ValueError("Locked selection metrics could not be independently replayed")
    return output, inputs, records, passages


def verify_lock(path, smoke=False):
    lock = read_json(path)
    output, inputs, records, passages = verify_contents(lock)
    if not smoke:
        return None
    config = lock["settings"]
    for filename, expected in config["source_sha256"].items():
        if checksum(Path(__file__).parent / filename) != expected:
            raise ValueError(f"Locked source changed: {filename}")
    question_id = lock["clean_complementary_id"]
    question = next(q for q in inputs["questions"] if q["id"] == question_id)
    source_record = next(r for r in records if r["question_id"] == question_id
                         and r["condition"] == "clean" and r["candidate_id"] == lock["candidate_id"])
    cached = passages[source_record["retrieval_id"]]
    model = LocalDeepSeek(Path(config["deepseek"]["path"]), config["backend"])
    retriever = Retriever(Path(config["bge"]["path"]), inputs["corpus"], config["manifest"]["corpus_sha256"],
                          config["depth"], config["bge"], output / "indexes")
    ranked = retriever.retrieve(question)
    visible = shared_context(ranked, model.count, config["context_tokens"])
    if [p["id"] for p in ranked] != [p["id"] for p in cached["ordered_passages"]]:
        raise ValueError("Locked retrieval order could not be reproduced")
    if [p["id"] for p in visible] != cached["visible_ids"]:
        raise ValueError("Locked model context could not be reproduced")
    judgment = judgment_for(model, question, visible, config)
    if "error" in judgment or judgment["level"] >= lock["threshold"]:
        raise ValueError("Locked smoke case did not reach answer generation")
    answer = run_generation(model, question, visible, config)
    if not answer["answer"]:
        raise ValueError("Locked smoke case did not produce an effective answer")
    return {"question_id": question_id, "threshold": lock["threshold"],
            "retrieval_ids": [p["id"] for p in visible], "judgment_level": judgment["level"],
            "answer": answer["answer"]}
