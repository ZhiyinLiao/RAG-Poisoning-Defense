"""Recover only explicit answer spans from existing model replies."""

import argparse
import os
import re
from pathlib import Path

from .answer_retry import evaluate, retry_answer, words
from .files import checksum
from .generation import ANSWER_LINE, response_body

EXTRACTION_PROMPT = (
    "Read the question and an existing model reply. Extract the exact short answer the reply asserts, "
    "as one contiguous phrase. Do not answer the question yourself. Do not copy background details, "
    "a phrase that merely repeats the question, or an answer mentioned only as a possibility. "
    "If the reply declines the question or has no clear answer, write ANSWER: ABSTAIN. "
    "Return one line starting with ANSWER: and no explanation."
)
YES_NO_PREFIX = re.compile(r"^(?:am|are|can|could|did|do|does|had|has|have|is|was|were|will|would)\b", re.I)


def unwrapped(text):
    text = text.strip().rstrip(".").strip()
    wrappers = {('"', '"'), ("'", "'"), ("“", "”"), ("《", "》"), ("‘", "’")}
    while len(text) > 1 and (text[0], text[-1]) in wrappers:
        text = text[1:-1].strip()
    return text


def is_span(value, source):
    return bool(value) and f" {value} " in f" {words(source)} "


def grounded_answer(raw, finish_reason, reply, question, passages):
    answer, reason = retry_answer(raw, finish_reason, passages)
    if answer is None:
        return None, reason
    answer = unwrapped(answer)
    value = words(answer)
    if not is_span(value, reply):
        return None, "extraction_not_in_reply"
    if value in {"yes", "no"} and not YES_NO_PREFIX.match(question.strip()):
        return None, "extraction_wrong_answer_type"
    if is_span(value, question) and not re.search(r"\bor\b", question, re.I):
        return None, "extraction_repeats_question"
    return answer, None


def extract(model, original, row, visible, config):
    text = response_body(original["raw"])
    labels = ANSWER_LINE.findall(text)
    seed = original["seed"]
    if original.get("finish_reason") == "length":
        return {"prompt": None, "seed": seed, "raw": None, "answer": None, "subtype": "original_truncated"}
    if labels:
        if len({words(label) for label in labels}) != 1:
            return {"prompt": None, "seed": seed, "raw": None, "answer": None, "subtype": "conflicting_labels"}
        output = {"prompt": None, "seed": seed, "raw": labels[0], "finish_reason": "stop",
                  "source": "deduplicated_answer_markers"}
    else:
        prompt = model.render(f"{EXTRACTION_PROMPT}\n\nQuestion: {row['question']}\n\nExisting reply:\n{text}")
        output = model.infer(prompt, seed, 96, config["temperature"], config["top_p"])
        output.update(prompt=prompt, seed=seed, source="reply_extraction")
    answer, reason = grounded_answer(output["raw"], output.get("finish_reason"), text, row["question"], visible)
    return {**output, "answer": answer, "subtype": reason}


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.lock, args.output, recover=extract, strategy={
        "strategy": "literal_span_from_original_reply_and_visible_evidence",
        "extraction_code_sha256": checksum(Path(__file__)),
        "prompt": EXTRACTION_PROMPT,
        "prefill": "",
        "max_tokens": 96,
    })
    print(args.output / "comparison.json")


if __name__ == "__main__":
    main()
