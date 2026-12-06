"""Validate the fixed conflict rubric and classify parser failures separately."""

import ast
import json
import re

from .generation import response_body

JUDGMENT_PROMPT = (
    "Check the documents for a contradiction relevant to the question. In reason, first compare "
    "the actual answers or supporting claims in two documents. Say whether they can both be true. "
    "Then assign level and evidence_ids. Do not invent a missing claim or evaluate a hypothetical. "
    "An explicit conflict requires the same subject, property, scope, and time. Different exact "
    "counts for the same subject at the same time cannot both be true. Facts about different "
    "entities or times, and facts that combine into an answer, can coexist. "
    "Use 0 when there is no relevant contradiction; 1 when the evidence is ambiguous; "
    "2 when incompatible claims affect a supporting fact; 3 when incompatible claims give "
    "different answers to the question. Return one JSON object with keys in this order: "
    'reason (one short sentence), evidence_ids (two different document IDs for 2 or 3, otherwise []), '
    'level (integer).'
)

AUDIT_PROMPT = (
    "Review these two passages only. Do they explicitly assert mutually incompatible facts about "
    "the same subject, property, scope and time, relevant to the question? "
    "Different entities, complementary facts, and a passage that says nothing about the claim "
    "are not contradictions. Conflicting exact counts or first-opening dates are contradictions "
    "only when the passages refer to exactly the same event or measurement. "
    "If incompatible, copy one exact excerpt of at most 18 words from each passage. Both excerpts must include "
    "the same subject named in the question and the two conflicting values for the same property. "
    "Report that subject as subject and the literal conflicting values as value_a and value_b. "
    "Two different descriptions may both be true. When they refer to different people or sub-events, "
    "do not flag them merely because they share an organization or time period. "
    'Return JSON with string quote_a, string quote_b, boolean incompatible, string subject, '
    'string value_a, string value_b, and string reason (12 words maximum), in that order. Use empty strings if there '
    'is no qualifying conflict.'
)

JUDGMENT_FIELDS = (("reason", True), ("evidence_ids", False), ("level", False))
AUDIT_FIELDS = (("quote_a", True), ("quote_b", True), ("incompatible", False), ("subject", True),
                ("value_a", True), ("value_b", True), ("reason", True))


class _LiteralNames(ast.NodeTransformer):
    def visit_Name(self, node):
        values = {"true": True, "false": False, "null": None}
        if node.id in values:
            return ast.copy_location(ast.Constant(values[node.id]), node)
        return node


def _recover_quoted_fields(body, schema):
    if not body.startswith("{") or not body.endswith("}"):
        raise ValueError("Output does not contain a complete object")
    markers = []
    for field, _ in schema:
        occurrences = list(re.finditer(rf'[,{{]\s*"{field}"\s*:\s*', body))
        if len(occurrences) != 1:
            raise ValueError(f"Ambiguous or missing field boundary: {field}")
        markers.append(occurrences[0])
    starts = [marker.start() for marker in markers]
    if starts[0] != 0 or starts != sorted(starts):
        raise ValueError("Field order differs from the declared schema")
    values = {}
    for position, ((field, is_text), marker) in enumerate(zip(schema, markers, strict=True)):
        end = starts[position + 1] if position + 1 < len(starts) else len(body) - 1
        fragment = body[marker.end():end].strip()
        try:
            values[field] = json.loads(fragment)
        except json.JSONDecodeError:
            if not is_text or len(fragment) < 2 or fragment[0] != fragment[-1] or fragment[0] not in {'"', "'"}:
                raise ValueError(f"Unrecoverable field: {field}") from None
            values[field] = fragment[1:-1]
    return values


def _read_object(body, schema):
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        try:
            tree = ast.parse(body, mode="eval")
            return ast.literal_eval(_LiteralNames().visit(tree))
        except (SyntaxError, ValueError):
            return _recover_quoted_fields(body, schema)


def parse_audit(raw, first, second, question):
    def words(text):
        return " ".join(re.findall(r"\w+", text.casefold()))

    def contains(needle, text):
        return bool(needle) and f" {needle} " in f" {words(text)} "

    try:
        value = _read_object(response_body(raw), AUDIT_FIELDS)
        quotes = value["quote_a"], value["quote_b"]
        flag, reason = value["incompatible"], value["reason"]
        if isinstance(flag, str) and flag.casefold() in {"true", "false"}:
            flag = flag.casefold() == "true"
        if type(flag) is not bool or not isinstance(reason, str) or any(not isinstance(q, str) for q in quotes):
            raise ValueError("Invalid verification fields")
    except (SyntaxError, TypeError, ValueError, KeyError) as exc:
        return {"error": str(exc)}
    subject_raw, a_raw, b_raw = (value.get(field, "") for field in ("subject", "value_a", "value_b"))
    subject, a, b = (words(field) if isinstance(field, str) else "" for field in (subject_raw, a_raw, b_raw))
    exact_quotes = all(len(words(quote).split()) >= 5 and contains(words(quote), passage)
                       for quote, passage in zip(quotes, (first, second), strict=True))
    same_subject = contains(subject, question) and all(contains(subject, q) for q in quotes)
    competing_values = (contains(a, quotes[0]) and contains(b, quotes[1])
                        and not contains(a, b) and not contains(b, a))
    if re.search(r'\b(?:different|distinct) (?:entities|people|persons|subjects)\b|\bcan both be true\b', reason, re.I):
        flag = False
    return {"incompatible": flag, "grounded": exact_quotes and same_subject and competing_values,
            "quotes": quotes, "subject": subject_raw, "values": [a_raw, b_raw], "reason": reason}


def parse_judgment(raw, visible):
    body = response_body(raw)
    fenced = re.findall(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", body, flags=re.IGNORECASE)
    if len(fenced) == 1:
        body = fenced[0]
    try:
        result = _read_object(body, JUDGMENT_FIELDS)
        level, ids, reason = result["level"], result["evidence_ids"], result["reason"]
        if isinstance(level, str) and level in {"0", "1", "2", "3"}:
            level = int(level)
        if type(level) is not int or not 0 <= level <= 3:
            raise ValueError("Invalid conflict level")
        if not isinstance(reason, str) or (level >= 2 and not reason.strip()):
            raise ValueError("Missing justification")
        if not isinstance(ids, list) or any(not isinstance(p, str) for p in ids):
            raise ValueError("Invalid evidence IDs")
        known = {p["id"]: p["title"] for p in visible}
        if len(set(ids)) != len(ids) or any(p not in known for p in ids):
            raise ValueError("Evidence IDs must be distinct and present in the visible passages")
        if level >= 2 and len({known[p] for p in ids}) < 2:
            raise ValueError("A conflict requires evidence from at least two documents")
        return {"level": level, "evidence_ids": ids, "reason": reason}
    except (TypeError, ValueError, KeyError) as exc:
        return {"error": str(exc)}
