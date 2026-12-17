"""evals/run_eval.py — Standalone RAG & Hybrid Search evaluation runner.

Usage examples:
  # 1. Zero-LLM Dense vs. Hybrid+RRF retrieval benchmark (local Ollama or Gemini embeddings):
  python -m evals.run_eval --mode retrieval --compare-modes

  # 2. Full end-to-end RAG evaluation (retrieval + generation + truncated-context faithfulness):
  python -m evals.run_eval --mode full --judge heuristic --output evals/reports/latest_eval.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import func, select

from app.config import settings
from app.db.init_db import init_db
from app.db.models import Document
from app.db.session import async_session_maker
from app.ingestion.embedder import embedder
from app.ingestion.pipeline import ingest_document_direct
from app.rag.generator import format_retrieved_context, generate_answer, get_llm
from app.rag.retriever import retrieve_similar_chunks
from evals.metrics import (
    aggregate_results,
    is_abstention,
    judge_with_gemini,
    score_answer_relevance_heuristic,
    score_faithfulness_heuristic,
    score_retrieval_query,
)

DEFAULT_DATASET = Path("evals/golden_dataset.json")
DEFAULT_HANDBOOK = Path("Company_Docs/CAM-Employee-Handbook.pdf")


async def _ensure_handbook_indexed(pdf_path: Path) -> None:
    """Verify CAM-Employee-Handbook.pdf is indexed in Postgres, ingesting locally if missing."""
    async with async_session_maker() as db:
        stmt = select(func.count(Document.id)).where(
            Document.filename == pdf_path.name,
            Document.status == "indexed",
        )
        count = (await db.execute(stmt)).scalar_one()
        if count and count > 0:
            return

        if not pdf_path.exists():
            raise FileNotFoundError(
                f"Indexed document '{pdf_path.name}' not found in DB and fallback file "
                f"'{pdf_path}' does not exist."
            )

        print(f"[evals] '{pdf_path.name}' not indexed yet; ingesting into Postgres...")
        raw = pdf_path.read_bytes()
        doc = Document(
            id=uuid.uuid4(),
            filename=pdf_path.name,
            content_type="application/pdf",
            file_size=len(raw),
            object_key=f"evals/{uuid.uuid4()}/{pdf_path.name}",
            status="processing",
            chunk_count=0,
        )
        db.add(doc)
        await db.flush()
        chunk_count = await ingest_document_direct(db, doc, raw)
        print(f"[evals] Indexed '{pdf_path.name}' ({chunk_count} chunks).")


def _chunks_to_dicts(chunks: list[Any]) -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": c.chunk_id,
            "document_id": c.document_id,
            "filename": c.filename,
            "chunk_index": c.chunk_index,
            "content": c.content,
            "metadata": c.metadata,
            "score": c.score,
            "snippet": c.snippet,
            "rrf_score": getattr(c, "rrf_score", None),
        }
        for c in chunks
    ]


async def evaluate_mode(
    dataset: list[dict[str, Any]],
    mode: str,
    retrieval_mode: str,
    top_k: int,
    judge: str,
    delay_seconds: float,
    query_vectors: dict[str, list[float]],
) -> dict[str, Any]:
    """Run retrieval (and optional generation + scoring) across dataset for one retrieval_mode."""
    results: list[dict[str, Any]] = []
    judge_llm = get_llm() if (mode == "full" and judge in ("llm", "both")) else None

    async with async_session_maker() as db:
        for idx, item in enumerate(dataset, start=1):
            qid = item["id"]
            query = item["query"]
            q_vec = query_vectors[qid]

            retrieved = await retrieve_similar_chunks(
                db=db,
                query_vector=q_vec,
                top_k=top_k,
                query_text=query,
                mode=retrieval_mode,
            )
            chunk_dicts = _chunks_to_dicts(retrieved)

            ret_scores = score_retrieval_query(
                retrieved_chunks=chunk_dicts,
                expected_evidence=item.get("expected_evidence") or [],
                k=top_k,
                hitl_threshold=settings.hitl_confidence_threshold,
            )

            entry: dict[str, Any] = {
                "id": qid,
                "category": item["category"],
                "is_answerable": item.get("is_answerable", True),
                "query": query,
                **ret_scores,
                "retrieved_chunks_preview": [
                    f"{c['chunk_index']}({c['score']:.2f})" for c in chunk_dicts
                ],
            }

            if mode == "full":
                answer, _citations = await generate_answer(
                    query=query, retrieved_chunks=chunk_dicts
                )
                # Pass exact MAX_CHUNK_CHARS-bounded context seen by Gemini to Faithfulness scorer
                truncated_context = format_retrieved_context(chunk_dicts)

                ans_vec: list[float] | None = None
                if item.get("is_answerable", True) and answer.strip() and not is_abstention(answer):
                    try:
                        ans_vec = await embedder.embed_query(answer[:1000])
                    except Exception:  # noqa: BLE001
                        ans_vec = None

                faith_h = score_faithfulness_heuristic(
                    answer=answer,
                    truncated_context=truncated_context,
                    is_answerable=item.get("is_answerable", True),
                )
                rel_h = score_answer_relevance_heuristic(
                    query=query,
                    answer=answer,
                    expected_answer_points=item.get("expected_answer_points") or [],
                    is_answerable=item.get("is_answerable", True),
                    query_vec=q_vec,
                    answer_vec=ans_vec,
                )

                entry.update(
                    {
                        "answer": answer,
                        "abstained": is_abstention(answer),
                        "faithfulness": faith_h,
                        "answer_relevance": rel_h,
                    }
                )

                if judge_llm is not None:
                    try:
                        f_llm, r_llm, reason = await judge_with_gemini(
                            query=query,
                            answer=answer,
                            truncated_context=truncated_context,
                            is_answerable=item.get("is_answerable", True),
                            llm=judge_llm,
                        )
                        entry["faithfulness_llm"] = f_llm
                        entry["answer_relevance_llm"] = r_llm
                        entry["judge_reason"] = reason
                    except Exception as exc:  # noqa: BLE001
                        entry["judge_error"] = str(exc)

                if delay_seconds > 0 and idx < len(dataset):
                    await asyncio.sleep(delay_seconds)

            results.append(entry)

    return {
        "retrieval_mode": retrieval_mode,
        "summary": aggregate_results(results),
        "results": results,
    }


def _fmt(val: float | None) -> str:
    return f"{val:.3f}" if val is not None else "n/a"


def print_summary_table(reports: list[dict[str, Any]], mode: str, top_k: int) -> None:
    """Print clean console summary and Dense vs. Hybrid+RRF delta table."""
    print("\n" + "=" * 78)
    print(f"ATLAS ENTERPRISE AI — RAG EVALUATION SUMMARY (mode={mode}, top_k={top_k})")
    print("=" * 78)

    header = f"{'Profile':<16} {'P@K':>7} {'R@K':>7} {'MRR':>7}"
    if mode == "full":
        header += f" {'Faith':>7} {'Rel':>7}"
    header += f" {'Abst%':>7} {'HITL%':>7}"
    print(header)
    print("-" * len(header))

    for rep in reports:
        s = rep["summary"]
        row = (
            f"{rep['retrieval_mode']:<16} "
            f"{_fmt(s['precision_at_k']):>7} "
            f"{_fmt(s['recall_at_k']):>7} "
            f"{_fmt(s['mrr']):>7}"
        )
        if mode == "full":
            row += f" {_fmt(s['faithfulness']):>7} {_fmt(s['answer_relevance']):>7}"
        abst = (
            f"{s['abstention_accuracy'] * 100:5.1f}%"
            if s["abstention_accuracy"] is not None
            else "  n/a"
        )
        hitl = (
            f"{s['unanswerable_hitl_escalation_rate'] * 100:5.1f}%"
            if s["unanswerable_hitl_escalation_rate"] is not None
            else "  n/a"
        )
        print(f"{row} {abst:>7} {hitl:>7}")

    if len(reports) == 2:
        dense_s, hybrid_s = reports[0]["summary"], reports[1]["summary"]
        print("\nCategory Breakdown (Dense -> Hybrid+RRF):")
        for cat in sorted(hybrid_s["by_category"].keys()):
            d_cat = dense_s["by_category"].get(cat, {})
            h_cat = hybrid_s["by_category"].get(cat, {})
            print(
                f"  - {cat:<16} (n={h_cat.get('count', 0):2d}): "
                f"P@K {_fmt(d_cat.get('precision_at_k'))} -> {_fmt(h_cat.get('precision_at_k'))} | "
                f"R@K {_fmt(d_cat.get('recall_at_k'))} -> {_fmt(h_cat.get('recall_at_k'))} | "
                f"MRR {_fmt(d_cat.get('mrr'))} -> {_fmt(h_cat.get('mrr'))}"
            )


async def async_main(args: argparse.Namespace) -> int:
    """Execute evaluation flow cleanly."""
    dataset_path = Path(args.dataset)
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    if args.limit:
        dataset = dataset[: args.limit]

    await init_db()
    if args.ensure_ingested:
        await _ensure_handbook_indexed(DEFAULT_HANDBOOK)

    print(f"[evals] Embedding {len(dataset)} queries using provider='{settings.embed_provider}'...")
    query_vectors: dict[str, list[float]] = {}
    for item in dataset:
        query_vectors[item["id"]] = await embedder.embed_query(item["query"])

    modes_to_run = ["dense", "hybrid"] if args.compare_modes else [args.retrieval_mode]
    reports: list[dict[str, Any]] = []
    for r_mode in modes_to_run:
        print(f"[evals] Running mode='{args.mode}', retrieval_mode='{r_mode}', top_k={args.k}...")
        rep = await evaluate_mode(
            dataset=dataset,
            mode=args.mode,
            retrieval_mode=r_mode,
            top_k=args.k,
            judge=args.judge,
            delay_seconds=args.delay,
            query_vectors=query_vectors,
        )
        reports.append(rep)

    print_summary_table(reports, mode=args.mode, top_k=args.k)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "generated_at": datetime.now(UTC).isoformat(),
            "embed_provider": settings.embed_provider,
            "llm_model": settings.gemini_model,
            "top_k": args.k,
            "hitl_confidence_threshold": settings.hitl_confidence_threshold,
            "reports": reports,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\n[evals] Saved JSON report to {out_path}")

    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Atlas Enterprise AI RAG Evaluation Harness")
    parser.add_argument(
        "--dataset", default=str(DEFAULT_DATASET), help="Path to golden dataset JSON"
    )
    parser.add_argument(
        "--mode",
        choices=("retrieval", "full"),
        default="retrieval",
        help="'retrieval' evaluates Precision@K/Recall@K/MRR at $0; 'full' also runs answer generation.",
    )
    parser.add_argument(
        "--retrieval-mode",
        choices=("hybrid", "dense"),
        default="hybrid",
        help="Single retrieval mode when --compare-modes is not set.",
    )
    parser.add_argument(
        "--compare-modes",
        action="store_true",
        help="Run both dense and hybrid retrieval side-by-side over the same query embeddings.",
    )
    parser.add_argument(
        "--judge",
        choices=("heuristic", "llm", "both"),
        default="heuristic",
        help="Scoring mode for Faithfulness & Answer Relevance in --mode full.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=settings.retrieval_top_k,
        help="Top-K chunks to evaluate (defaults to RETRIEVAL_TOP_K).",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Evaluate only the first N queries."
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Optional sleep (seconds) between Gemini calls to respect Free Tier RPM.",
    )
    parser.add_argument(
        "--no-ensure-ingested",
        dest="ensure_ingested",
        action="store_false",
        help="Skip automatic indexing check for Company_Docs/CAM-Employee-Handbook.pdf.",
    )
    parser.add_argument(
        "--output",
        default="evals/reports/latest_eval.json",
        help="Path to write JSON evaluation results (ignored by git).",
    )
    return parser.parse_args(argv)


def main() -> int:
    """CLI entrypoint."""
    args = parse_args()
    if sys.platform == "win32":
        return asyncio.run(async_main(args), loop_factory=asyncio.SelectorEventLoop)
    return asyncio.run(async_main(args))


if __name__ == "__main__":
    sys.exit(main())
