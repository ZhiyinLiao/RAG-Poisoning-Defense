"""Recover grounded answer spans from explicit, aligned sentence patterns."""

import argparse
import re
from pathlib import Path

from .answer_extract import grounded_answer
from .answer_retry import evaluate, words
from .files import checksum
from .generation import ANSWER_LINE, response_body

NAME = r"[A-Z][\w’'\-]*(?: [A-Z][\w’'\-]*){0,4}"
ROLE = re.compile(
    rf"^(?:The evidence indicates that )?(?P<answer>{NAME}) played (?:the role of )?"
    rf"(?P<role>{NAME})(?: (?:in|on|for) .+)?[.!]?$"
)
NATIVE = re.compile(
    rf"^(?P<answer>{NAME}) is native to [^.,]+, while (?P<other>{NAME}) is not[.!]?$"
)
GRADUATION = re.compile(rf"\bgraduated from (?:the )?(?P<answer>{NAME})[.!]?$")
HEDGE = re.compile(r"\b(?:possibly|perhaps|might|maybe|uncertain|unclear|reportedly)\b", re.I)


def evidence_span(reply, question):
    if len(reply.split()) > 60 or "\n" in reply or HEDGE.search(reply):
        return None
    if re.search(r"\b(?:which|what) actor\b", question, re.I):
        match = ROLE.fullmatch(reply)
        if match and f" {words(match['role'])} " in f" {words(question)} ":
            return match["answer"]
    if re.search(r"^which genus.+ is native to ", question, re.I) or re.search(
        r"^which genus is native to ", question, re.I
    ):
        match = NATIVE.fullmatch(reply)
        if match and f" {words(match['other'])} or {words(match['answer'])} " in f" {words(question)} ":
            return match["answer"]
        if match and f" {words(match['answer'])} or {words(match['other'])} " in f" {words(question)} ":
            return match["answer"]
    if re.search(r"^(?:which|what) .+\bgraduat(?:e|ed) from\??$", question, re.I):
        match = GRADUATION.search(reply)
        prefix = reply[:match.start()] if match else ""
        if match and not re.search(r"\b(?:not|never|didn.t)\b", prefix, re.I):
            return match["answer"]
    return None


def recover(_model, original, row, visible, _config):
    raw = response_body(original["raw"])
    result = {"prompt": None, "seed": original["seed"], "raw": raw, "source": "original_reply"}
    if original.get("finish_reason") != "stop":
        return {**result, "answer": None, "subtype": "original_truncated_or_unconfirmed_stop"}
    if ANSWER_LINE.search(raw):
        return {**result, "answer": None, "subtype": "ambiguous_labeled_output"}
    span = evidence_span(raw, row["question"])
    if span is None:
        return {**result, "answer": None, "subtype": "no_explicit_aligned_pattern"}
    answer, reason = grounded_answer(span, "stop", raw, row["question"], visible)
    return {**result, "answer": answer, "subtype": reason}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.lock, args.output, recover=recover, requires_model=False, strategy={
        "strategy": "explicit_sentence_patterns_with_question_and_passage_alignment",
        "pattern_code_sha256": checksum(Path(__file__)),
        "grounding_code_sha256": checksum(Path(__file__).with_name("answer_extract.py")),
        "prompt": None,
        "prefill": None,
        "max_tokens": None,
    })
    print(args.output / "comparison.json")


if __name__ == "__main__":
    main()
