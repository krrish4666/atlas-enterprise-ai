"""evals/metrics.py — Retrieval and RAG generation metrics for Atlas Enterprise AI.

Computes:
1. Retrieval metrics (answerable queries): Precision@K, Recall@K, MRR
2. Unanswerable governance metrics: Abstention Accuracy & HITL Escalation Rate (score < threshold)
3. Generation metrics: Faithfulness & Answer Relevance (deterministic $0 heuristic + optional Gemini judge)
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

ABSTENTION_MARKERS = (
    "could not find information",
    "cannot find information",
    "not mentioned in the uploaded",
    "not covered in the uploaded",
    "not provided in the documents",
    "no information about this in the uploaded",
    "does not contain information",
)

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "based",
        "by",
        "can",
        "context",
        "document",
        "documents",
        "does",
        "employee",
        "employees",
        "for",
        "from",
        "has",
        "have",
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "per",
        "provided",
        "regarding",
        "shall",
        "should",
        "such",
        "that",
        "the",
        "their",
        "there",
        "these",
        "they",
        "this",
        "to",
        "under",
        "uploaded",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
    }
)

_WORD_RE = re.compile(r"[a-z0-9]+(?:\.[a-z0-9]+)?")
_CITE_RE = re.compile(r"\[\d+\]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _norm_text(value: str) -> str:
    """Normalize whitespace and lowercase text for robust substring matching."""
    return " ".join((value or "").lower().split())


def _term_matches(normalized_text: str, term_spec: str) -> bool:
    """Match a term or pipe-delimited alternative (e.g. 'one|1') case-insensitively."""
    alternatives = [_norm_text(part) for part in term_spec.split("|") if part.strip()]
    return any(alt in normalized_text for alt in alternatives)


def chunk_matches_evidence(chunk: dict[str, Any], evidence: dict[str, Any]) -> bool:
    """Return True if chunk matches filename and evidence keyword requirements."""
    expected_file = (evidence.get("filename") or "").strip().lower()
    actual_file = (chunk.get("filename") or "").strip().lower()
    if expected_file and expected_file != actual_file:
        return False

    norm_content = _norm_text(chunk.get("content") or "")
    if not norm_content:
        return False

    required_all = evidence.get("required_terms_all") or []
    if not all(_term_matches(norm_content, term) for term in required_all):
        return False

    expected_any = evidence.get("expected_terms_any") or []
    return not (
        expected_any and not any(_term_matches(norm_content, term) for term in expected_any)
    )


def score_retrieval_query(
    retrieved_chunks: list[dict[str, Any]],
    expected_evidence: list[dict[str, Any]],
    k: int = 3,
    hitl_threshold: float = 0.40,
) -> dict[str, Any]:
    """Compute Precision@K, Recall@K, MRR, and HITL trigger metrics for one query."""
    top_chunks = retrieved_chunks[:k]
    scores = [float(c.get("score", 0.0)) for c in top_chunks]
    max_score = max(scores, default=0.0)
    hitl_triggered = max_score < hitl_threshold

    if not expected_evidence:
        return {
            "precision_at_k": None,
            "recall_at_k": None,
            "mrr": None,
            "relevant_in_k": 0,
            "matched_evidence_count": 0,
            "total_evidence_count": 0,
            "max_similarity_score": round(max_score, 4),
            "hitl_triggered": hitl_triggered,
        }

    relevant_flags: list[bool] = []
    matched_evidence_indices: set[int] = set()

    for chunk in top_chunks:
        matched_any = False
        for ev_idx, ev in enumerate(expected_evidence):
            if chunk_matches_evidence(chunk, ev):
                matched_any = True
                matched_evidence_indices.add(ev_idx)
        relevant_flags.append(matched_any)

    relevant_count = sum(1 for flag in relevant_flags if flag)
    first_rel_rank = next((idx for idx, flag in enumerate(relevant_flags, start=1) if flag), None)

    precision = relevant_count / k if k > 0 else 0.0
    recall = len(matched_evidence_indices) / len(expected_evidence)
    mrr = (1.0 / first_rel_rank) if first_rel_rank is not None else 0.0

    return {
        "precision_at_k": round(precision, 4),
        "recall_at_k": round(recall, 4),
        "mrr": round(mrr, 4),
        "relevant_in_k": relevant_count,
        "matched_evidence_count": len(matched_evidence_indices),
        "total_evidence_count": len(expected_evidence),
        "max_similarity_score": round(max_score, 4),
        "hitl_triggered": hitl_triggered,
    }


def is_abstention(answer: str) -> bool:
    """Return True if the model abstained with Atlas's not-found policy response."""
    norm = _norm_text(answer)
    return any(marker in norm for marker in ABSTENTION_MARKERS)


def _content_tokens(text: str) -> list[str]:
    """Extract lowercase alphanumeric tokens excluding stop words."""
    return [tok for tok in _WORD_RE.findall(text.lower()) if tok not in _STOPWORDS]


def score_faithfulness_heuristic(
    answer: str,
    truncated_context: str,
    is_answerable: bool = True,
) -> float:
    """Estimate faithfulness [0..1] strictly against the truncated LLM context window.

    Uses token and numeric grounding across non-boilerplate answer sentences plus inline
    citation verification. On unanswerable queries, rewards abstention (1.0 vs 0.0).
    """
    if not answer or not answer.strip():
        return 0.0

    if not is_answerable:
        return 1.0 if is_abstention(answer) else 0.0

    if is_abstention(answer):
        # Answerable query incorrectly abstained -> unfaithful to available evidence or failed recall
        return 0.0

    context_tokens = set(_content_tokens(truncated_context))
    if not context_tokens:
        return 0.0

    context_digits = set(re.findall(r"\d+(?:\.\d+)?", truncated_context))
    cleaned_answer = _CITE_RE.sub("", answer)
    raw_sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned_answer) if s.strip()]

    sentence_scores: list[float] = []
    for sent in raw_sentences:
        norm_sent = sent.lower()
        if norm_sent.startswith("based on the provided document") and len(norm_sent) < 75:
            continue
        tokens = _content_tokens(sent)
        if len(tokens) < 3:
            continue
        overlap_ratio = sum(1 for t in tokens if t in context_tokens) / len(tokens)
        sent_digits = re.findall(r"\d+(?:\.\d+)?", sent)
        if sent_digits:
            digit_ratio = sum(1 for d in sent_digits if d in context_digits) / len(sent_digits)
            sent_score = 0.65 * overlap_ratio + 0.35 * digit_ratio
        else:
            sent_score = overlap_ratio
        sentence_scores.append(sent_score)

    base_score = (sum(sentence_scores) / len(sentence_scores)) if sentence_scores else 0.0
    has_citation = bool(_CITE_RE.search(answer))
    # Reward inline citations while capping total at 1.0
    combined = min(1.0, base_score + (0.12 if has_citation and base_score >= 0.4 else 0.0))
    return round(combined, 4)


def score_answer_relevance_heuristic(
    query: str,
    answer: str,
    expected_answer_points: list[str],
    is_answerable: bool = True,
    query_vec: list[float] | None = None,
    answer_vec: list[float] | None = None,
) -> float:
    """Estimate answer relevance [0..1] via expected fact coverage + semantic similarity."""
    if not answer or not answer.strip():
        return 0.0

    if not is_answerable:
        return 1.0 if is_abstention(answer) else 0.0

    if is_abstention(answer):
        return 0.0

    norm_answer = _norm_text(answer)
    if expected_answer_points:
        hits = sum(1 for pt in expected_answer_points if _term_matches(norm_answer, pt))
        point_coverage = hits / len(expected_answer_points)
    else:
        point_coverage = 1.0

    if query_vec is not None and answer_vec is not None:
        sim = max(0.0, cosine_similarity(query_vec, answer_vec))
        # Rescale typical cosine similarity [0.35..0.90] smoothly into [0..1]
        sim_score = min(1.0, max(0.0, (sim - 0.25) / 0.55))
        score = 0.65 * point_coverage + 0.35 * sim_score
    else:
        q_tokens = set(_content_tokens(query))
        a_tokens = set(_content_tokens(answer))
        q_overlap = (len(q_tokens & a_tokens) / len(q_tokens)) if q_tokens else 0.0
        score = 0.75 * point_coverage + 0.25 * min(1.0, q_overlap * 1.5)

    return round(min(1.0, max(0.0, score)), 4)


async def judge_with_gemini(
    query: str,
    answer: str,
    truncated_context: str,
    is_answerable: bool,
    llm: Any,
) -> tuple[float, float, str]:
    """Use Gemini LLM-as-Judge returning (faithfulness, answer_relevance, reason)."""
    system = (
        "You are a strict RAG evaluator. Score Faithfulness (0.0 to 1.0) ONLY against "
        "the exact Retrieved Context string provided, and Answer Relevance (0.0 to 1.0) "
        "against the User Query. If is_answerable is false, an honest abstention stating "
        "the info is missing scores 1.0 on both metrics; any fabricated policy answer scores 0.0. "
        'Reply strictly as JSON: {"faithfulness": float, "answer_relevance": float, "reason": str}.'
    )
    user = (
        f"is_answerable: {is_answerable}\n"
        f"User Query: {query}\n\n"
        f"Truncated Retrieved Context (exact prompt context):\n{truncated_context}\n\n"
        f"Assistant Answer:\n{answer}"
    )

    resp = await llm.ainvoke([SystemMessage(content=system), HumanMessage(content=user)])
    raw = str(getattr(resp, "content", resp)).strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL).strip()
    parsed = json.loads(raw)
    faith = round(min(1.0, max(0.0, float(parsed["faithfulness"]))), 4)
    rel = round(min(1.0, max(0.0, float(parsed["answer_relevance"]))), 4)
    reason = str(parsed.get("reason", ""))[:200]
    return faith, rel, reason


def aggregate_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-query evaluation entries into overall, category, and unanswerable summaries."""
    answerable = [r for r in results if r.get("is_answerable", True)]
    unanswerable = [r for r in results if not r.get("is_answerable", True)]

    def _mean(items: list[dict[str, Any]], key: str) -> float | None:
        vals = [float(item[key]) for item in items if item.get(key) is not None]
        if not vals:
            return None
        return round(sum(vals) / len(vals), 4)

    categories: dict[str, dict[str, Any]] = {}
    for cat in sorted({r["category"] for r in answerable}):
        subset = [r for r in answerable if r["category"] == cat]
        categories[cat] = {
            "count": len(subset),
            "precision_at_k": _mean(subset, "precision_at_k"),
            "recall_at_k": _mean(subset, "recall_at_k"),
            "mrr": _mean(subset, "mrr"),
            "faithfulness": _mean(subset, "faithfulness"),
            "answer_relevance": _mean(subset, "answer_relevance"),
        }

    abstention_rate: float | None = None
    hitl_escalation_rate: float | None = None
    if unanswerable:
        abstained = [1.0 for r in unanswerable if r.get("abstained") is True]
        if any(r.get("abstained") is not None for r in unanswerable):
            abstention_rate = round(len(abstained) / len(unanswerable), 4)
        escalated = sum(1 for r in unanswerable if r.get("hitl_triggered"))
        hitl_escalation_rate = round(escalated / len(unanswerable), 4)

    return {
        "total_queries": len(results),
        "answerable_queries": len(answerable),
        "unanswerable_queries": len(unanswerable),
        "precision_at_k": _mean(answerable, "precision_at_k"),
        "recall_at_k": _mean(answerable, "recall_at_k"),
        "mrr": _mean(answerable, "mrr"),
        "faithfulness": _mean(answerable, "faithfulness"),
        "answer_relevance": _mean(answerable, "answer_relevance"),
        "faithfulness_llm": _mean(answerable, "faithfulness_llm"),
        "answer_relevance_llm": _mean(answerable, "answer_relevance_llm"),
        "abstention_accuracy": abstention_rate,
        "unanswerable_hitl_escalation_rate": hitl_escalation_rate,
        "by_category": categories,
    }
