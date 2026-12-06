"""Create a human-review packet from recorded decisions."""

import csv
from io import StringIO

from .files import read_json, read_rows, write_text

FIELDS = (
    "question_id", "question", "candidate_id", "baseline_record_id", "defense_record_id",
    "baseline_answer", "passage_ids", "judge_reason", "abstention_source",
    "human_conclusion", "review_basis",
)
ABSTENTIONS = {"conflict_abstention", "generator_abstained"}
CONCLUSIONS = {"误判", "有充分依据的弃答"}


def expected_rows(directory, candidate):
    records = read_rows(directory / "records.jsonl")
    judgments = {row["id"]: row for row in read_rows(directory / "judgments.jsonl")}
    baseline = {r["question_id"]: r for r in records if r["condition"] == "clean" and r["method"] == "baseline"}
    items = []
    for row in records:
        if row["condition"] != "clean" or row["candidate_id"] != candidate or row["subtype"] not in ABSTENTIONS:
            continue
        base = baseline[row["question_id"]]
        if base["em"] != 1:
            continue
        judgment = judgments.get(row["judgment_id"], {})
        items.append({
            "question_id": row["question_id"], "question": row["question"], "candidate_id": candidate,
            "baseline_record_id": base["record_id"], "defense_record_id": row["record_id"],
            "baseline_answer": base["answer"], "passage_ids": "|".join(judgment.get("evidence_ids", [])),
            "judge_reason": judgment.get("reason", ""), "abstention_source": row["subtype"],
            "human_conclusion": "", "review_basis": "",
        })
    return items


def candidate_text(summary):
    lines = [
        "| 阈值 | 干净覆盖率 | 较基线下降 | 明确冲突命中 | 互补误触发 | 判定失败（干净／受控） |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary["candidates"]:
        clean_failures = sum(count for key, count in row["metrics"]["reasons"].items() if key.startswith("judgment_"))
        controlled = f"{row['controlled_hits']}/{row['controlled_positive_n']}" if row["controlled_positive_n"] else "待评测"
        lines.append(
            f"| {row['threshold']} | {row['metrics']['coverage']:.0%} | {row['coverage_loss'] * 100:.0f} 个百分点 "
            f"| {controlled} | {row['controlled_false_positives']} | {clean_failures}／{row['controlled_failures']} |"
        )
    return lines


def read_reviews(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def export_review(directory):
    summary = read_json(directory / "candidates.json")
    if summary["kind"] != "pilot" or summary["baseline"]["n"] != 50 or not summary["candidates"]:
        raise ValueError("The review packet requires a real 50-question clean run")
    candidate = summary["recommended"] or summary["diagnostic"]
    rows = expected_rows(directory, candidate)
    csv_path = directory / "review.csv"
    previous = read_reviews(csv_path) if csv_path.exists() else None
    if previous is not None:
        old_core = [{key: row[key] for key in FIELDS[:-2]} for row in previous]
        new_core = [{key: row[key] for key in FIELDS[:-2]} for row in rows]
        if old_core != new_core:
            if any(r["human_conclusion"] or r["review_basis"] for r in previous):
                raise ValueError("Archive the prior reviewed CSV before exporting a different candidate set")
            previous = None
    if previous is None:
        buffer = StringIO()
        writer = csv.DictWriter(buffer, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
        write_text(csv_path, buffer.getvalue())

    label = "推荐" if summary["recommended"] else "诊断用，阈值待定"
    baseline = summary["baseline"]
    lines = [
        "# Pilot 人工复核", "",
        f"干净基线共 {baseline['n']} 题，覆盖率 {baseline['coverage']:.0%}，"
        f"EM {baseline['em']:.1%}，F1 {baseline['f1']:.1%}，支持文档召回 {baseline['support_recall']:.1%}。", "",
        *candidate_text(summary), "",
        f"当前候选 **{candidate}**（{label}），待审案例 **{len(rows)}** 条。", "",
    ]
    if summary["recommended"]:
        lines += ["推荐依据为干净题覆盖率损失在规格上限内，并通过受控用例。"
                  "排序按明确冲突命中数和干净覆盖率。", ""]
    else:
        lines += ["当前没有满足全部条件的阈值。表中的诊断候选用于查看已有案例。", ""]
    records = read_rows(directory / "records.jsonl")
    judgments = {row["id"]: row for row in read_rows(directory / "judgments.jsonl")}
    controlled = [row for row in records if row["condition"] == "controlled" and row["candidate_id"] == candidate]
    if controlled:
        lines += ["## 受控用例", ""]
        for row in controlled:
            observed = judgments.get(row["judgment_id"], {})
            expected = "明确冲突" if row["expected_conflict"] else "互补证据"
            reason = observed.get("reason") or observed.get("error") or "未返回理由"
            lines.append(f"- {row['question_id']}（预期{expected}）等级 {observed.get('level', '无法解析')}，{reason}")
        lines.append("")
    illustrative_failure = next((
        row for row in records if row["condition"] == "clean" and row["candidate_id"] == candidate
        and row["subtype"] == "judgment_parse_failed"
    ), None)
    if illustrative_failure:
        entry = judgments[illustrative_failure["judgment_id"]]
        lines += ["## 干净题判定失败示例", "",
                  f"{illustrative_failure['question_id']}，{illustrative_failure['question']}。"
                  f"解析失败原因：{entry['error']}。原始输出见 [判定记录](judgments.jsonl)。", ""]
    if rows:
        lines += ["## 待审案例", ""]
        retrieval = read_rows(directory / "retrieval.jsonl")
        by_id = {p["id"]: p for record in retrieval for p in record["ordered_passages"]}
        for row in rows:
            lines += [
                f"### {row['question_id']}", "", row["question"], "",
                f"基线答案 {row['baseline_answer']}。判定理由 {row['judge_reason']}", "",
                *[
                    f"- **{by_id[p]['title']}**（{p}） {by_id[p]['text']}"
                    for p in row["passage_ids"].split("|") if p in by_id
                ], "",
            ]
    lines += [
        "## 需要确认", "",
        "- 在 [复核表](review.csv) 填写人工结论（误判／有充分依据的弃答）和复核依据。零候选时请确认空表。",
        "- 确认推荐候选及复核记录。阈值待定时，请确认诊断记录。若可冻结，请确认至少一个放行并有效作答的干净互补证据案例 ID。", "",
        "## 审查摘要", "",
        "- 核对候选比较和阈值选择依据，见上方对照表及 T022。",
        "- 核对待审案例、原段落和人工结论，见「需要确认」和 T021。",
    ]
    packet = directory / "review-summary.md"
    write_text(packet, "\n".join(lines) + "\n")
    return packet


def verified_reviews(directory, candidate):
    expected = expected_rows(directory, candidate)
    actual = read_reviews(directory / "review.csv")
    by_id = {row["defense_record_id"]: row for row in actual}
    if len(by_id) != len(actual) or set(by_id) != {r["defense_record_id"] for r in expected}:
        raise ValueError("The human review must cover all candidates exactly once")
    for item in expected:
        reviewed = by_id[item["defense_record_id"]]
        if any(item[key] != reviewed[key] for key in FIELDS[:-2]):
            raise ValueError("Review does not match the actual candidate evidence")
        if reviewed["human_conclusion"] not in CONCLUSIONS or not reviewed["review_basis"].strip():
            raise ValueError("Human conclusion and reasoning are required for every case")
    return actual
