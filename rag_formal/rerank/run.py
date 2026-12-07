"""Frozen run identity, shared candidate checkpoints and paired execution."""

import fcntl
import re
import time
from contextlib import contextmanager
from functools import partial
from math import isfinite
from pathlib import Path

from rag_formal.bouchet import BouchetBackend, live_config, slurm_cuda
from rag_formal.io import PILOT_LOCK, token
from rag_formal.run import execute, stage_path
from rag_pilot.files import checksum, digest, read_json, write_json
from rag_pilot.retrieval import shared_context

from .ranking import evidence_order

PACKAGE = Path(__file__).resolve().parent
SOURCE_FILES = ("__main__.py", "ranking.py", "run.py", "score.py", "report.py")
POLICIES = ("original", "reranked")
RANKING_CONVENTIONS = {
    "algorithm": "bge-bm25-rrf-v1",
    "tokenization": "nfkc-casefold-alphanumeric",
    "tie_break": ["bge_rank", "passage_id"],
}


def load_parent_lock(path, manifest):
    parent = read_json(path)
    payload = {key: value for key, value in parent.items() if key != "config_id"}
    if (parent["config_id"] != digest(payload) or parent["execution_site"] != "ycrc-bouchet"
            or parent["pilot_lock_sha256"] != checksum(PILOT_LOCK)):
        raise ValueError("Parent lock identity, execution site or pilot lock mismatch")
    inputs = parent["input_digests"]
    if inputs["manifest"] != digest(manifest) or inputs["questions"] != manifest["questions_sha256"]:
        raise ValueError("Parent lock does not bind the supplied formal manifest and questions")
    return parent


def check_runtime(parent):
    torch, execution = slurm_cuda()
    runtime = live_config(torch, execution)
    if ({key: value for key, value in parent.items() if key not in {"config_id", "input_digests"}}
            != {key: value for key, value in runtime.items() if key != "config_id"}):
        raise ValueError("Model snapshots, runtime or sources differ from the frozen parent lock")
    return torch, execution


def source_hashes(*, complete):
    sources = PACKAGE.parents[1]
    hashes = {}
    for name in SOURCE_FILES:
        path = PACKAGE / name
        if not complete and name in {"score.py", "report.py"} and not path.is_file():
            continue
        hashes[path.relative_to(sources).as_posix()] = checksum(path)
    return hashes


def preset_settings(parent):
    return {
        **RANKING_CONVENTIONS,
        "candidate_depth": 20,
        "prefix_depth": parent["depth"],
        "k1": 1.2,
        "b": 0.75,
        "rrf_k": 60,
    }


def _finite(value):
    return type(value) in (int, float) and isfinite(value)


def validate_settings(settings, parent):
    if (set(settings) != set(preset_settings(parent))
            or any(settings[key] != value for key, value in RANKING_CONVENTIONS.items())):
        raise ValueError("Unknown reranking algorithm or ranking settings")
    prefix, depth = settings["prefix_depth"], settings["candidate_depth"]
    if (type(prefix) is not int or type(depth) is not int
            or prefix != parent["depth"] or not 0 < prefix <= depth):
        raise ValueError("Reranking depths do not match the frozen parent and candidate limits")
    k1, b, rrf_k = (settings[key] for key in ("k1", "b", "rrf_k"))
    if not (all(_finite(value) for value in (k1, b, rrf_k)) and k1 > 0 and 0 <= b <= 1 and rrf_k > 0):
        raise ValueError("Invalid BM25 or RRF parameters")


def validate_rerank_lock(lock, parent):
    payload = {key: value for key, value in lock.items() if key != "config_id"}
    if (lock["config_id"] != digest(payload) or lock["parent_config_id"] != parent["config_id"]
            or not re.fullmatch(r"[0-9a-f]{64}", lock["diagnostic_digest"])):
        raise ValueError("Rerank lock identity, parent or diagnostic digest mismatch")
    validate_settings(lock["settings"], parent)
    if lock["source_sha256"] != source_hashes(complete=True):
        raise ValueError("Reranking sources differ from the frozen lock")


def checked_candidate_pool(directory, state_id, condition, question_id, depth, retrieve):
    key = [token(condition), token(question_id)]
    path = directory / "candidates" / key[0] / f"{key[1]}.json"
    saved = path.is_file()
    if saved:
        pool = read_json(path)
    else:
        if retrieve is None:
            raise ValueError(f"Missing candidate checkpoint for {condition}/{question_id}")
        result = retrieve()
        passages = [
            {field: passage[field] for field in ("id", "title", "text", "score")}
            for passage in result["ordered_passages"]
        ]
        pool = {"key": key, "input_identity": state_id, "passages": passages,
                "id": digest([key, state_id, passages]), "index_id": result["index_id"],
                "seconds": result["seconds"], "bge_index_seconds": result["bge_index_seconds"]}
    passages = pool["passages"]
    if (pool["key"] != key or pool["input_identity"] != state_id or len(passages) > depth
            or pool["id"] != digest([key, state_id, passages])
            or any(set(passage) != {"id", "title", "text", "score"}
                   or not _finite(passage["score"])
                   or any(not isinstance(passage[field], str) for field in ("title", "text"))
                   for passage in passages)):
        raise ValueError(f"Invalid candidate checkpoint for {condition}/{question_id}")
    ids = [token(passage["id"]) for passage in passages]
    if (len(set(ids)) != len(ids)
            or passages != sorted(passages, key=lambda passage: (-passage["score"], passage["id"]))):
        raise ValueError(f"Invalid BGE candidate order for {condition}/{question_id}")
    if not saved:
        write_json(path, pool)
    return pool


class PolicyBackend:
    def __init__(self, backend, policy, directory, identity, settings, context_tokens, prepared=False):
        self.backend = backend
        self.policy = policy
        self.directory = directory
        self.identity = identity
        self.settings = settings
        self.context_tokens = context_tokens
        self.prepared = prepared
        self.judge = backend.judge
        self.generate = backend.generate

    @property
    def execution(self):
        return self.backend.execution

    def retrieve(self, condition, question):
        if self.prepared and self.policy == "original":
            return read_json(prepared_trace_path(self.directory, condition, question["id"]))
        retrieve = None if self.prepared else lambda: self.backend.retrieve(condition, question)
        pool = checked_candidate_pool(
            self.directory, self.identity, condition, question["id"], self.settings["candidate_depth"], retrieve,
        )
        started = time.monotonic()
        trace = evidence_order(self.policy, question["question"], pool["passages"], self.settings)
        visible = shared_context(trace["ordered_passages"], self.backend.model.count, self.context_tokens)
        visible_ids = [passage["id"] for passage in visible]
        return {
            **trace, "candidate_id": pool["id"], "index_id": pool["index_id"], "visible_ids": visible_ids,
            "id": digest([pool["id"], self.policy, trace["ranking"], visible_ids]),
            "seconds": time.monotonic() - started,
        }


def run_state(run_id, mode, questions, corpora, config, input_identity):
    return {
        "run_id": token(run_id), "mode": mode, "question_ids": [token(question["id"]) for question in questions],
        "questions_digest": digest(questions), "corpora": {key: value["digest"] for key, value in corpora.items()},
        "config": config, "input_identity": input_identity,
    }


@contextmanager
def bound_run(directory, state):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state_path = directory / "run-config.json"
        if state_path.is_file():
            if read_json(state_path) != state:
                raise ValueError("This run ID is already bound to different inputs or configuration")
        else:
            write_json(state_path, state)
        yield


def policy_config(config, policy, parent):
    return {"config_id": digest([config["config_id"], policy]), "policy": policy,
            "threshold": parent["threshold"]}


def execute_policies(directory, run_id, mode, questions, corpora, parent, config, input_identity, backend_factory):
    """Share one candidate pool and model backend across two formal pair executors."""
    state = run_state(run_id, mode, questions, corpora, config, input_identity)
    identity = digest(state)
    backend = None
    prepared = mode == "formal"

    def policy_backend(policy):
        nonlocal backend
        if backend is None:
            backend = backend_factory()
        return PolicyBackend(backend, policy, directory, identity, config["settings"], parent["context_tokens"],
                             prepared=prepared)

    with bound_run(directory, state):
        if prepared:
            validate_preflight(directory, state)
        return {
            policy: execute(directory / policy, f"{run_id}.{policy}", mode, questions, corpora,
                            policy_config(config, policy, parent), partial(policy_backend, policy),
                            input_identity=identity)
            for policy in POLICIES
        }


def run_diagnostic(directory, run_id, questions, corpora, parent, input_identity):
    torch, execution = check_runtime(parent)
    settings = preset_settings(parent)
    validate_settings(settings, parent)
    payload = {"parent_config_id": parent["config_id"], "settings": settings,
               "source_sha256": source_hashes(complete=False)}
    config = {**payload, "config_id": digest(payload)}
    retrieval_config = {**parent, "depth": settings["candidate_depth"]}
    return execute_policies(
        directory, run_id, "diagnostic", questions, corpora, parent, config, input_identity,
        lambda: BouchetBackend(torch, execution, corpora, retrieval_config, directory),
    )


def prepared_trace_path(directory, condition, question_id):
    return stage_path(directory / "preflight", condition, question_id, "retrieval")


def context_signature(trace):
    return [passage["id"] for passage in trace["ordered_passages"]], trace["visible_ids"]


def contexts(state):
    return [(condition, qid) for condition in sorted(state["corpora"]) for qid in state["question_ids"]]


def read_reference(directory, state, parent):
    original = read_json(directory / "run-config.json")
    for field in ("mode", "question_ids", "questions_digest", "corpora"):
        if original[field] != state[field]:
            raise ValueError(f"Reference run differs in {field}")
    if original["config"] != parent or original["run_id"] != directory.name:
        raise ValueError("Reference run does not match the frozen parent lock")
    traces = {key: read_json(stage_path(directory, *key, "retrieval")) for key in contexts(state)}
    reference = {"run_id": original["run_id"], "config_digest": digest(original),
                 "retrieval_digest": digest([[*key, digest(trace)] for key, trace in traces.items()])}
    return original, traces, reference


def context_entry(directory, state, key, trace):
    pool = checked_candidate_pool(directory, digest(state), *key,
                                  state["config"]["settings"]["candidate_depth"], None)
    if trace["candidate_id"] != pool["id"]:
        raise ValueError(f"Original trace does not reference the verified candidate pool: {key}")
    return {"key": list(key), "candidate_id": pool["id"], "candidate_digest": digest(pool),
            "trace_digest": digest(trace)}


def validate_preflight(directory, state):
    path = directory / "preflight.json"
    if not path.is_file():
        raise ValueError("Run preflight successfully before formal inference")
    verified = read_json(path)
    if verified["run_identity"] != digest(state):
        raise ValueError("Preflight is bound to a different run configuration")
    current = []
    for key in contexts(state):
        prepared = read_json(prepared_trace_path(directory, *key))
        current.append(context_entry(directory, state, key, prepared))
        checkpoint = stage_path(directory / "original", *key, "retrieval")
        if checkpoint.is_file():
            saved = read_json(checkpoint)
            if {name: value for name, value in saved.items() if name != "execution"} != prepared:
                raise ValueError(f"Original retrieval checkpoint differs from preflight: {key}")
    if current != verified["verified_contexts"]:
        raise ValueError("Verified candidate pools or original evidence traces were changed")
    return verified


def preflight(directory, state, questions, parent, reference_directory, backend_factory):
    with bound_run(directory, state):
        _, reference_traces, reference = read_reference(reference_directory, state, parent)
        path = directory / "preflight.json"
        if path.is_file():
            existing = validate_preflight(directory, state)
            if existing["reference"] != reference:
                raise ValueError("Preflight is bound to a different reference run")
            return path

        backend = PolicyBackend(backend_factory(), "original", directory, digest(state),
                                state["config"]["settings"], parent["context_tokens"])
        query_by_id = {question["id"]: question for question in questions}
        entries, mismatches = [], []
        for key, expected in reference_traces.items():
            trace_path = prepared_trace_path(directory, *key)
            trace = read_json(trace_path) if trace_path.is_file() else backend.retrieve(key[0], query_by_id[key[1]])
            actual = context_signature(trace)
            reference_context = context_signature(expected)
            if actual != reference_context:
                mismatches.append({"key": list(key), "original": actual, "reference": reference_context})
                continue
            entries.append(context_entry(directory, state, key, trace))
            if not trace_path.is_file():
                write_json(trace_path, trace)
        if mismatches:
            write_json(directory / "preflight-mismatches.json", mismatches)
            raise ValueError(f"Original contexts differ from the reference in {len(mismatches)} pairs")
        write_json(path, {"run_identity": digest(state), "reference": reference, "verified_contexts": entries})
        return path


def freeze_lock(output, diagnostic, parent, formal_ids):
    config = diagnostic["config"]
    case = diagnostic["top20_case"]
    diagnostic_ids = diagnostic["question_ids"] + [case["question_id"]]
    if (not diagnostic["passed"] or not case["passed"] or not diagnostic["checks"]
            or not all(diagnostic["checks"].values())
            or len(set(diagnostic_ids)) != len(diagnostic_ids) or set(diagnostic_ids) & set(formal_ids)):
        raise ValueError("Diagnostic acceptance or formal-cohort exclusion failed")
    payload = {"parent_config_id": config["parent_config_id"], "settings": config["settings"],
               "source_sha256": config["source_sha256"], "diagnostic_digest": digest(diagnostic)}
    lock = {**payload, "config_id": digest(payload)}
    validate_rerank_lock(lock, parent)
    if output.exists() and read_json(output) != lock:
        raise ValueError(f"Refusing to replace a different frozen lock: {output}")
    if not output.exists():
        write_json(output, lock)
    return output
