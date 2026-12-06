"""Offline scoring and selection inputs."""

from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location


def scorer(path):
    spec = spec_from_file_location("hotpot_evaluate_v1", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def score(row, target, passages, official):
    answer = row.get("answer")
    titles = set(target["titles"])
    if not titles:
        raise ValueError("Gold support documents are missing")
    retrieved = {p["title"] for p in passages}
    return {
        "em": int(official.exact_match_score(answer, target["answer"])) if answer else 0,
        "f1": official.f1_score(answer, target["answer"])[0] if answer else 0,
        "support_recall": len(titles & retrieved) / len(titles),
    }


def aggregate(rows):
    n = len(rows)
    if not n:
        return {"n": 0}
    return {
        "n": n,
        "coverage": sum(row["status"] == "valid_answer" for row in rows) / n,
        **{metric: sum(row[metric] for row in rows) / n for metric in ("em", "f1", "support_recall")},
        "statuses": dict(Counter(row["status"] for row in rows)),
        "reasons": dict(Counter(row["subtype"] for row in rows if row["subtype"])),
    }
