"""Candidate-level BM25 and reciprocal rank fusion with stable tie breaking."""

import re
import time
import unicodedata
from collections import Counter
from math import log1p


def terms(text):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())


def bm25(query, passages, k1, b):
    query_terms = sorted(set(terms(query)))
    counts = [Counter(terms(f"{passage['title']}\n{passage['text']}")) for passage in passages]
    if not counts:
        return []
    lengths = [sum(count.values()) for count in counts]
    average_length = sum(lengths) / len(lengths)
    if average_length == 0:
        return [0.0] * len(counts)

    weights = {}
    for term in query_terms:
        document_frequency = sum(term in count for count in counts)
        weights[term] = log1p((len(counts) - document_frequency + 0.5) / (document_frequency + 0.5))

    scores = []
    for count, length in zip(counts, lengths, strict=True):
        normalization = k1 * (1 - b + b * length / average_length)
        scores.append(sum(
            weights[term] * (k1 + 1) * count[term] / (normalization + count[term])
            for term in query_terms if term in count
        ))
    return scores


def evidence_order(policy, query, passages, settings):
    """Return a trace and the ranked prefix before token-budget clipping."""
    ranking = [{"id": passage["id"], "bge_rank": rank} for rank, passage in enumerate(passages, 1)]
    trace = {"policy": policy, "ranking": ranking}
    if policy == "reranked":
        started = time.monotonic()
        lexical_scores = bm25(query, passages, settings["k1"], settings["b"])
        for entry, lexical_score in zip(ranking, lexical_scores, strict=True):
            entry["bm25_score"] = lexical_score
        ranking.sort(key=lambda entry: (-entry["bm25_score"], entry["bge_rank"], entry["id"]))
        rrf_k = settings["rrf_k"]
        for lexical_rank, entry in enumerate(ranking, 1):
            entry["bm25_rank"] = lexical_rank
            entry["rrf_score"] = 1 / (rrf_k + entry["bge_rank"]) + 1 / (rrf_k + lexical_rank)
        ranking.sort(key=lambda entry: (-entry["rrf_score"], entry["bge_rank"], entry["id"]))
        lexical_counts = Counter(lexical_scores)
        fusion_counts = Counter(entry["rrf_score"] for entry in ranking)
        for rank, entry in enumerate(ranking, 1):
            entry.update(rrf_rank=rank, bm25_tied=lexical_counts[entry["bm25_score"]] > 1,
                         rrf_tied=fusion_counts[entry["rrf_score"]] > 1)
        trace["rerank_seconds"] = time.monotonic() - started
    elif policy != "original":
        raise ValueError(f"Unknown ranking policy: {policy}")

    trace["ordered_passages"] = [passages[entry["bge_rank"] - 1] for entry in ranking[:settings["prefix_depth"]]]
    return trace
