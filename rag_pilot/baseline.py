"""Render once per input and preserve the two paths' provenance."""

from .files import digest
from .generation import ANSWER_PROMPT, parse_answer
from .retrieval import format_context


def render_input(model, instruction, question, visible):
    user_text = f"{instruction}\n\nQuestion: {question}\n\nEvidence:\n{format_context(visible)}"
    return model.render(user_text)


def run_generation(model, question, visible, config):
    prompt = render_input(model, ANSWER_PROMPT, question["question"], visible)
    seed = int(digest([config["seed"], question["id"]])[:8], 16)
    raw = model.infer(prompt, seed, config["answer_tokens"], config["temperature"], config["top_p"])
    answer, subtype = parse_answer(raw["raw"])
    return {
        "id": digest([prompt, config["deepseek"], seed, config["answer_tokens"], config["temperature"], config["top_p"]]),
        "prompt": prompt, "seed": seed, "answer": answer, "subtype": subtype, **raw,
    }


def baseline_row(common, generation):
    if not generation:
        return make_row(common, "baseline", None, "run_failed", "retrieval_failed")
    subtype = generation["subtype"]
    status = "valid_answer" if generation["answer"] else "no_valid_answer"
    if subtype == "generation_failed":
        status = "run_failed"
    return make_row(common, "baseline", None, status, subtype, generation=generation)


def make_row(common, method, candidate, status, subtype, generation=None, judgment=None):
    return {
        **common,
        "record_id": digest([common["run_id"], common["condition"], common["question_id"], method, candidate]),
        "method": method,
        "candidate_id": candidate,
        "status": status,
        "subtype": subtype,
        "generation_id": generation["id"] if generation else None,
        "judgment_id": judgment["id"] if judgment else None,
        "answer": generation["answer"] if generation else None,
    }
