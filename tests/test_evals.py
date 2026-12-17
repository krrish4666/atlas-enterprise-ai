"""tests/test_evals.py — Unit tests for evals golden dataset and RAG evaluation metrics."""

import json
from pathlib import Path

from app.config import settings
from app.rag.generator import FALLBACK_NO_DOCS, format_retrieved_context
from evals.metrics import (
    aggregate_results,
    chunk_matches_evidence,
    score_answer_relevance_heuristic,
    score_faithfulness_heuristic,
    score_retrieval_query,
)


def test_golden_dataset_schema_and_grounding() -> None:
    """Validate golden_dataset.json size, required fields, and handbook alignment."""
    dataset_path = Path("evals/golden_dataset.json")
    data = json.loads(dataset_path.read_text(encoding="utf-8"))

    assert 30 <= len(data) <= 50
    seen_ids: set[str] = set()
    for item in data:
        assert item["id"] not in seen_ids
        seen_ids.add(item["id"])
        assert item["category"] in {"semantic", "lexical_numeric", "multi_evidence", "unanswerable"}
        assert isinstance(item["query"], str) and len(item["query"]) > 10
        if item["is_answerable"]:
            assert len(item["expected_evidence"]) >= 1
            assert len(item["expected_answer_points"]) >= 1
        else:
            assert item["expected_evidence"] == []

    # When local Company_Docs PDF is present, verify every expected_evidence matches real chunks
    pdf_path = Path("Company_Docs/CAM-Employee-Handbook.pdf")
    if pdf_path.exists():
        from app.ingestion.chunker import chunk_pages
        from app.ingestion.parser import parse_document

        chunks = [
            {"filename": pdf_path.name, "content": c.content}
            for c in chunk_pages(
                parse_document(pdf_path.read_bytes(), pdf_path.name), pdf_path.name
            )
        ]
        for item in data:
            for ev in item["expected_evidence"]:
                assert any(chunk_matches_evidence(ch, ev) for ch in chunks), (
                    f"No chunk in {pdf_path.name} matched evidence for {item['id']}: {ev}"
                )


def test_score_retrieval_query_metrics() -> None:
    """Precision@K, Recall@K, MRR, and HITL trigger are computed accurately."""
    retrieved = [
        {"filename": "CAM-Employee-Handbook.pdf", "content": "Unrelated section.", "score": 0.45},
        {
            "filename": "CAM-Employee-Handbook.pdf",
            "content": "Privilege Leave is 15 days/year and Sick Leave is 09 days.",
            "score": 0.72,
        },
        {
            "filename": "CAM-Employee-Handbook.pdf",
            "content": "Earned leave may be accumulated up to 45 days.",
            "score": 0.65,
        },
    ]
    evidence = [
        {"filename": "CAM-Employee-Handbook.pdf", "required_terms_all": ["15 days", "09 days"]},
        {"filename": "CAM-Employee-Handbook.pdf", "required_terms_all": ["45 days"]},
    ]
    res = score_retrieval_query(retrieved, evidence, k=3, hitl_threshold=0.40)
    assert res["precision_at_k"] == round(2 / 3, 4)
    assert res["recall_at_k"] == 1.0
    assert res["mrr"] == 0.5
    assert res["max_similarity_score"] == 0.72
    assert res["hitl_triggered"] is False


def test_faithfulness_uses_exact_truncated_context() -> None:
    """Faithfulness is scored against format_retrieved_context() truncated window."""
    long_content = (
        "A" * (settings.max_chunk_chars + 20)
    ) + " Secret fact: reimbursement is 999 rupees."
    chunks = [
        {
            "filename": "CAM-Employee-Handbook.pdf",
            "metadata": {"page": 1},
            "content": long_content,
            "score": 0.8,
        }
    ]
    truncated = format_retrieved_context(chunks)
    assert "999" not in truncated  # Truncated at settings.max_chunk_chars

    answer = "The reimbursement is 999 rupees [1]."
    # Because 999 was truncated out of context, faithfulness penalizes the ungrounded number
    faith = score_faithfulness_heuristic(answer, truncated, is_answerable=True)
    assert faith < 0.7


def test_unanswerable_abstention_and_aggregation() -> None:
    """Aggregate report includes Precision/Recall/MRR plus Abstention & HITL escalation rate."""
    assert (
        score_faithfulness_heuristic(FALLBACK_NO_DOCS, "some context", is_answerable=False) == 1.0
    )
    assert (
        score_answer_relevance_heuristic(
            "Crypto allowance?",
            FALLBACK_NO_DOCS,
            [],
            is_answerable=False,
        )
        == 1.0
    )

    summary = aggregate_results(
        [
            {
                "id": "q1",
                "category": "semantic",
                "is_answerable": True,
                "precision_at_k": 0.6667,
                "recall_at_k": 1.0,
                "mrr": 1.0,
                "faithfulness": 0.9,
                "answer_relevance": 0.85,
                "hitl_triggered": False,
            },
            {
                "id": "u1",
                "category": "unanswerable",
                "is_answerable": False,
                "precision_at_k": None,
                "recall_at_k": None,
                "mrr": None,
                "abstained": True,
                "hitl_triggered": True,
            },
            {
                "id": "u2",
                "category": "unanswerable",
                "is_answerable": False,
                "precision_at_k": None,
                "recall_at_k": None,
                "mrr": None,
                "abstained": False,
                "hitl_triggered": False,
            },
        ]
    )
    assert summary["answerable_queries"] == 1
    assert summary["unanswerable_queries"] == 2
    assert summary["precision_at_k"] == 0.6667
    assert summary["abstention_accuracy"] == 0.5
    assert summary["unanswerable_hitl_escalation_rate"] == 0.5
