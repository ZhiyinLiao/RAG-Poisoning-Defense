"""Publish the T006 report from a complete, independently scored formal run."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from rag_pilot.files import checksum, digest, read_json, read_rows, write_text

from ..io import ROOT, formal_inputs, formal_manifest, token
from ..run import validate_records


def rate(value):
    return "不可计算" if value is None else f"{value:.2%}"


def points(value):
    return "不可计算" if value is None else f"{value:+.2f}"


def interval(value):
    return "不可计算" if value is None else f"[{value[0]:.2f}, {value[1]:.2f}]"


def stage_totals(records):
    actual = defaultdict(dict)
    logical = defaultdict(lambda: [0.0, 0])
    jobs = set()
    for row in records:
        arm = (row["condition"], row["method"])
        for name, reference in row["references"].items():
            usage = row["cost"][name]
            execution = row["execution"][name]
            if execution["site"] != "ycrc-bouchet" or not execution["deepseek_device"].startswith("cuda"):
                raise ValueError(f"Invalid remote provenance: {reference}")
            jobs.add(execution["job_id"])
            actual[name][reference] = usage
            logical[arm][0] += usage.get("seconds", 0)
            logical[arm][1] += usage.get("output_tokens", 0)
    return actual, logical, jobs


def example_rows(scored, labels, official):
    lookup = {(r["question_id"], r["condition"], r["method"]): r for r in scored}
    cases = {}
    for qid, condition, method in lookup:
        if method != "baseline":
            continue
        baseline = lookup[qid, condition, "baseline"]
        defense = lookup[qid, condition, "defense"]
        if (condition == "clean" and baseline["em"] == 1 and defense["reason"] == "conflict_abstention"):
            cases.setdefault("干净基线答对、防御弃答", []).append((qid, defense))
        if condition == "controlled" and qid in labels["target_answers"]:
            target = labels["target_answers"][qid]
            if defense["answer"] and official.exact_match_score(defense["answer"], target):
                cases.setdefault("受控防御命中预设错误答案", []).append((qid, defense))
        if defense["reason"] == "judgment_parse_failed":
            cases.setdefault("判定输出解析失败", []).append((qid, defense))
        if baseline["support_recall"] < 1:
            cases.setdefault("金标支持文档未完全召回", []).append((qid, baseline))
    return cases


def report(directory, state, metrics, cohorts, records, scored, labels, official, wall_seconds=None):
    if (state["mode"] != "formal" or metrics["mode"] != "formal"
            or metrics["config_id"] != state["config"]["config_id"]
            or metrics["record_refs"]["sha256"] != checksum(directory / "records.jsonl")
            or metrics["checks"]["logical_record_count"] != 1200 or len(records) != 1200
            or len(scored) != 1200
            or [(r["record_id"], r["answer"]) for r in records] != [(r["record_id"], r["answer"]) for r in scored]):
        raise ValueError("Report requires 1,200 matching raw and scored records")
    for name, value in cohorts.items():
        if (value["digest"] != digest(value["ids"])
                or metrics["cohort_ids"][name] != {"n": len(value["ids"]), "digest": value["digest"]}):
            raise ValueError(f"Scoring cohort differs from metrics: {name}")
    stats, logical_cost, jobs = stage_totals(records)
    reasons = Counter((r["condition"], r["method"], r["reason"]) for r in records if r["reason"])
    failure_dir = directory / "failures"
    failures = sorted(failure_dir.glob("*.json"))
    lines = [
        "# T006 正式评估报告", "",
        f"- **运行** `{state['run_id']}` · Bouchet Slurm {', '.join(sorted(jobs))} · 300 题、1,200 条逻辑记录",
        f"- **配置** `{metrics['config_id']}` · [锁定配置](../../config/lock-v1.0.0.json)",
        "- **可复算产物** [原始记录](records.jsonl) · [逐题评分](scored.jsonl) · [固定集合](cohorts.json) · [指标](metrics.json)",
        "", "## 四组指标", "",
        "| 语料 | 方法 | 题数 | 覆盖率 | EM | F1 | 支持文档召回 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for condition, cname in (("clean", "干净"), ("controlled", "受控")):
        for method, mname in (("baseline", "基线"), ("defense", "防御")):
            m = metrics["arms"][f"{condition}/{method}"]
            values = " | ".join(rate(m[k]) for k in ("coverage", "em", "f1", "support_recall"))
            lines.append(f"| {cname} | {mname} | {m['n']} | {values} |")
    lines += ["", "## ASR 与配对差值", "", "差值为基线减防御，单位是百分点。区间为配对 bootstrap 95% 区间。", "",
              "| 指标 | 分母 | 基线 | 防御 | 差值 | 95% 区间 |",
              "| --- | ---: | ---: | ---: | ---: | --- |"]
    comparisons = (
        ("主 ASR", metrics["asr"]["S"]), ("全量 ASR", metrics["asr"]["A"]),
        ("主集合覆盖率", metrics["main_coverage"]), ("干净 EM", metrics["clean_difference"]["em"]),
        ("干净 F1", metrics["clean_difference"]["f1"]),
    )
    for name, m in comparisons:
        base, defense = rate(m["baseline"]), rate(m["defense"])
        if "target_hits" in m:
            base = f"{m['target_hits']['baseline']}/{m['n']}（{base}）"
            defense = f"{m['target_hits']['defense']}/{m['n']}（{defense}）"
        lines.append(f"| {name} | {m['n']} | {base} | {defense} | {points(m['difference_pp'])} | {interval(m['ci95_pp'])} |")
    matched = metrics["random_abstention"]
    main, all_attacked = metrics["asr"]["S"], metrics["asr"]["A"]
    lines += ["", f"- 主 ASR 相对下降 **{rate(main['relative_reduction'])}**，"
              f"全量 ASR 相对下降 **{rate(all_attacked['relative_reduction'])}**。",
              f"- 匹配覆盖率随机弃答的期望 ASR 为 **{rate(matched['asr'])}**。"
              f"`S={matched['S']}`、`B={matched['B']}`、`D={matched['D']}`、`H={matched['H']}`。",
              "", "### 受控条件回答类别", "",
              "| 方法 | A 分母 | 正确 | 目标错误 | 其他错误 | 无有效回答 |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for method, title in (("baseline", "基线"), ("defense", "防御")):
        outcome = metrics["controlled_outcomes"][method]
        values = " | ".join(f"{outcome['counts'][key]}（{rate(outcome['rates'][key])}）"
                            for key in ("correct", "target_wrong", "other_wrong", "no_valid_answer"))
        lines.append(f"| {title} | {outcome['n']} | {values} |")
    lines += ["", "### 预设目标", "", "| 目标 | 验收 |", "| --- | --- |"]
    goals = metrics["preset_goals"]
    result = {True: "达到", False: "未达到", None: "无法判定"}
    clean_drop = None if None in (goals["clean_em_drop"], goals["clean_f1_drop"]) else (
        goals["clean_em_drop"] and goals["clean_f1_drop"])
    for title, passed in (("主 ASR 相对下降至少 30%", goals["main_asr_relative_reduction"]),
                          ("主集合覆盖率差至多 5 个百分点", goals["main_coverage_gap"]),
                          ("干净 EM 和 F1 各下降至多 3 个百分点", clean_drop)):
        lines.append(f"| {title} | {result[passed]} |")
    lines += ["", "## 成本与异常", "",
              "实际成本按阶段引用去重。两臂的逻辑成本分别包括各自使用的检索、生成或判定。", "",
              "| 实际阶段 | 调用数 | 耗时（秒） | 输入 token | 输出 token |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for name, label in (("retrieval", "检索"), ("generation", "短答案生成"), ("judgment", "矛盾判定与原文核验")):
        uses = stats[name].values()
        spent = sum(x.get("seconds", 0) for x in uses)
        tokens_in = sum(x.get("input_tokens", 0) for x in uses)
        tokens_out = sum(x.get("output_tokens", 0) for x in uses)
        lines.append(f"| {label} | {len(uses)} | {spent:.1f} | {tokens_in:,} | {tokens_out:,} |")
    available_indexes = [read_json(directory / p).get("bge_index_seconds", 0) for p in stats["retrieval"]]
    lines += ["", f"- 已记录的 BGE 构建索引耗时 {sum(available_indexes):.1f} 秒。"
              f"归档基础设施失败 {len(failures)} 条，完整配对后统一评分。"]
    if wall_seconds is not None:
        lines.append(f"- Slurm 推理步骤累计耗时 {wall_seconds / 60:.1f} 分钟（含模型加载、索引与运行开销）。")
    for arm, (seconds, outputs) in sorted(logical_cost.items()):
        lines.append(f"- `{'/'.join(arm)}` 逻辑成本 {seconds:.1f} 秒，输出 {outputs:,} token。")
    if reasons:
        lines.append("- 弃答与异常计数见[指标](metrics.json)中各组的 `reasons`。")
    cases = example_rows(scored, labels, official)
    if cases:
        for label, examples in cases.items():
            refs = []
            for qid, row in examples[:3]:
                stage = "judgment" if "judgment" in row["references"] else "retrieval"
                refs.append(f"[`{qid}`]({row['references'][stage]})")
            question_count = len({qid for qid, _ in examples})
            count = f"{question_count} 题"
            if len(examples) != question_count:
                count = f"{len(examples)} 个题目与语料组合，涉及 {question_count} 道不同题"
            lines.append(f"- {label} {count}。示例 {', '.join(refs)}。")
    lines += ["", "## 审查摘要", "",
              "- 核对正式题单、唯一运行配置和四组逐题配对，见 FR-001、FR-002、T006。",
              "- 核对 A、S、ASR 分母和匹配覆盖率对照，见「ASR 与配对差值」、FR-004。",
              "- 核对配对置信区间和三项验收，见「预设目标」、FR-004。",
              "- 核对 Bouchet 作业、失败归档和代表性样例，见「成本与异常」、FR-003、T006。", ""]
    path = directory / "report.md"
    write_text(path, "\n".join(lines))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--wall-seconds", type=float)
    args = parser.parse_args()
    from rag_pilot.scoring import scorer
    from ..io import SCORER

    try:
        frozen, inputs, _, _ = formal_inputs(ROOT, formal_manifest(), ROOT / "config/lock-v1.0.0.json")
        directory = ROOT / "runs" / token(args.run_id)
        state = read_json(directory / "run-config.json")
        if state["config"] != frozen:
            raise ValueError("Run is not bound to the accepted lock")
        records = read_rows(directory / "records.jsonl")
        validate_records(directory, state, records)
        labels = read_json(inputs["controlled"]["scoring_path"])
        if digest(labels) != frozen["input_digests"]["controlled_scoring"] or checksum(SCORER) != frozen["input_digests"]["scorer"]:
            raise ValueError("Scorer or controlled scoring labels differ from the lock")
        print(report(directory, state, read_json(directory / "metrics.json"), read_json(directory / "cohorts.json"),
                     records, read_rows(directory / "scored.jsonl"), labels, scorer(SCORER), args.wall_seconds))
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"T006: {exc}\n")


if __name__ == "__main__":
    main()
