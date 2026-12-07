"""Bouchet-only adapters for the existing pilot model components."""

import importlib.metadata
import os
import platform
import re
import socket
import subprocess
import time
from pathlib import Path

from rag_pilot.baseline import run_generation
from rag_pilot.files import checksum, digest, read_json
from rag_pilot.generation import ANSWER_PROMPT, LocalDeepSeek
from rag_pilot.judgment import AUDIT_PROMPT, JUDGMENT_PROMPT
from rag_pilot.paired import judgment_for
from rag_pilot.retrieval import QUERY_PREFIX, Retriever, shared_context

from .io import PILOT_LOCK

MODELS = {"bge": "BAAI/bge-base-en-v1.5", "deepseek": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"}
DIFFERENT_TIME_SCOPE = re.compile(
    r"\b(?:different|distinct|separate|non[- ]overlapping) "
    r"(?:time (?:periods|frames|ranges)|periods in time|years|decades|centuries)\b",
    re.IGNORECASE,
)


def enforce_audit_time_scope(judgment):
    """Disallow an explicit conflict when its own evidence audit distinguishes the time scopes."""
    audit = judgment.get("audit")
    if judgment.get("level", 0) < 2 or not audit or not DIFFERENT_TIME_SCOPE.search(audit["reason"]):
        return judgment
    reason = "The evidence audit identifies different time scopes for the quoted claims."
    return {**judgment, "level": 1, "reason": reason, "evidence_ids": [],
            "time_scope_review": {"previous_level": judgment["level"],
                                  "previous_evidence_ids": judgment["evidence_ids"],
                                  "audit_reason": audit["reason"]}}


def slurm_cuda():
    hostname = socket.gethostname().lower()
    cluster = os.environ.get("SLURM_CLUSTER_NAME", "").lower()
    job = os.environ.get("SLURM_JOB_ID")
    if platform.system() != "Linux" or not job or hostname.startswith("login"):
        raise ValueError("Model inference requires a Bouchet Slurm Linux compute node")
    if cluster != "bouchet" and not re.search(r"\.bouchet(?:\.|$)", hostname):
        result = subprocess.run(["scontrol", "show", "config"], capture_output=True, text=True,
                                check=False, timeout=10)
        if result.returncode or not re.search(r"^ClusterName\s*=\s*bouchet\s*$", result.stdout, re.M | re.I):
            raise ValueError("Could not verify the Bouchet Slurm cluster")
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("The Bouchet job must expose exactly one CUDA GPU")
    if not torch.cuda.is_bf16_supported():
        raise ValueError("The allocated GPU must support the configured BF16 model")
    return torch, {"site": "ycrc-bouchet", "job_id": job, "hostname": hostname,
                   "account": os.environ.get("SLURM_JOB_ACCOUNT"),
                   "partition": os.environ.get("SLURM_JOB_PARTITION"),
                   "gpu": torch.cuda.get_device_name(0),
                   "cuda": torch.version.cuda, "deepseek_device": "cuda:0", "bge_device": "cpu"}


def snapshot(role, path, revision):
    if not path:
        raise ValueError(f"Set FORMAL_{role.upper()}_PATH to the existing Bouchet model snapshot")
    original = Path(path).expanduser()
    folder = original.resolve(strict=True)
    configured = read_json(folder / "source.json") if (folder / "source.json").is_file() else {}
    if configured and configured["repo"].lower() != MODELS[role].lower():
        raise ValueError(f"Unexpected {role} model repo: {configured['repo']}")
    if folder.parent.name == "snapshots":
        inferred = folder.name
        if folder.parent.parent.name.lower() != f"models--{MODELS[role].replace('/', '--')}".lower():
            raise ValueError(f"Unexpected Hugging Face cache repo for {role}")
    else:
        inferred = configured.get("revision")
    if revision and inferred and revision != inferred:
        raise ValueError(f"Configured and detected revisions differ for {role}")
    revision = revision or inferred
    if not revision or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError(f"Set FORMAL_{role.upper()}_REVISION to the 40-character source commit")
    files = [file for file in sorted(folder.iterdir()) if file.is_file()
             and (file.suffix == ".safetensors" or file.name in {
                 "config.json", "generation_config.json", "model.safetensors.index.json",
                 "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                 "vocab.txt", "vocab.json", "merges.txt", "added_tokens.json", "chat_template.jinja",
             })]
    hashes = {file.name: checksum(file) for file in files}
    if not any(name.endswith(".safetensors") for name in hashes) or "config.json" not in hashes:
        raise ValueError(f"Missing config or safetensors weights for {role}")
    tokenizer = {name: value for name, value in hashes.items() if
                 name.startswith(("tokenizer", "vocab", "special_tokens", "merges", "added_tokens", "chat_template"))}
    if not tokenizer:
        raise ValueError(f"Missing tokenizer files for {role}")
    return {"repo": MODELS[role], "path": str(folder), "revision": revision,
            "tokenizer_digest": digest(tokenizer), "sha256": hashes}


def live_config(torch, execution):
    pilot = read_json(PILOT_LOCK)
    config = {key: pilot["settings"][key] for key in (
        "seed", "depth", "context_tokens", "answer_tokens", "judge_tokens", "audit_tokens", "temperature",
        "judge_temperature", "top_p", "answer_prompt", "judgment_prompt", "audit_prompt", "retrieval_instruction",
        "ordering",
    )}
    config.update(
        backend="transformers-cuda", execution_site="ycrc-bouchet", precision="bfloat16",
        threshold=pilot["threshold"], pilot_lock_sha256=checksum(PILOT_LOCK),
        bge=snapshot("bge", os.environ.get("FORMAL_BGE_PATH"), os.environ.get("FORMAL_BGE_REVISION")),
        deepseek=snapshot("deepseek", os.environ.get("FORMAL_DEEPSEEK_PATH"),
                          os.environ.get("FORMAL_DEEPSEEK_REVISION")),
        environment={"python": platform.python_version(), "cuda": torch.version.cuda, "gpu": execution["gpu"],
                     **{name: importlib.metadata.version(name) for name in ("torch", "transformers", "safetensors")}},
        source_sha256={str(file.relative_to(Path(__file__).resolve().parent.parent)): checksum(file)
                       for folder in (Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent / "rag_pilot")
                       for file in sorted(folder.glob("*.py"))},
        bootstrap={"seed": 42, "samples": 10_000},
    )
    return {**config, "config_id": digest(config)}


class BouchetBackend:
    def __init__(self, torch, execution, corpora, config, directory):
        for key, expected in (("answer_prompt", ANSWER_PROMPT), ("judgment_prompt", JUDGMENT_PROMPT),
                              ("audit_prompt", AUDIT_PROMPT), ("retrieval_instruction", QUERY_PREFIX)):
            if config[key] != expected:
                raise ValueError(f"Runtime differs from configured {key}")
        self.torch = torch
        self.execution = execution
        self.config = config
        self.corpora = corpora
        self.directory = directory
        self.retrievers = {}
        start = time.monotonic()
        self.model = LocalDeepSeek(config["deepseek"]["path"], "torch")
        torch.cuda.synchronize()
        self.load_seconds = time.monotonic() - start
        parameter = next(self.model.model.parameters())
        if parameter.device.type != "cuda" or parameter.dtype != torch.bfloat16:
            raise ValueError(f"Unexpected DeepSeek device or dtype: {parameter.device}, {parameter.dtype}")
        self.execution = {**execution, "deepseek_device": str(parameter.device), "deepseek_dtype": str(parameter.dtype)}

    def retrieve(self, condition, question):
        corpus = self.corpora[condition]
        load_seconds = 0
        if condition not in self.retrievers:
            start = time.monotonic()
            # Each logical run has one writer. Use an in-memory CPU index so a killed job cannot corrupt a shared cache.
            from tempfile import TemporaryDirectory
            with TemporaryDirectory(dir=self.directory) as workspace:
                retriever = Retriever(self.config["bge"]["path"], corpus["passages"], corpus["digest"],
                                      self.config["depth"], digest(self.config["bge"]), Path(workspace))
            parameter = next(retriever.model.parameters())
            self.execution = {**self.execution, "bge_device": str(parameter.device), "bge_dtype": str(parameter.dtype)}
            self.retrievers[condition] = retriever
            load_seconds = time.monotonic() - start
        retriever = self.retrievers[condition]
        start = time.monotonic()
        ordered = retriever.retrieve(question)
        visible = shared_context(ordered, self.model.count, self.config["context_tokens"])
        ids = [p["id"] for p in visible]
        return {"id": digest([condition, question, retriever.index_id, ordered, ids]),
                "index_id": retriever.index_id, "ordered_passages": ordered, "visible_ids": ids,
                "seconds": time.monotonic() - start, "bge_index_seconds": load_seconds}

    def model_stage(self, operation, question, visible):
        self.torch.cuda.reset_peak_memory_stats()
        response = operation(self.model, question, visible, self.config)
        self.torch.cuda.synchronize()
        return {**response, "peak_memory_gb": self.torch.cuda.max_memory_allocated() / 1e9}

    def judge(self, question, visible):
        return enforce_audit_time_scope(self.model_stage(judgment_for, question, visible))

    def generate(self, question, visible):
        return self.model_stage(run_generation, question, visible)
