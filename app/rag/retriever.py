"""app/rag/retriever.py — Hybrid search (pgvector + tsvector RRF) for Atlas Enterprise AI.

Combines:
1. Dense semantic search via pgvector HNSW cosine distance (vector_cosine_ops).
2. Sparse lexical full-text search via PostgreSQL tsvector + GIN (OR-expanded plainto_tsquery + ts_rank).
3. Reciprocal Rank Fusion (RRF) inside a single PostgreSQL CTE round-trip.

Always preserves cosine similarity in `score` (`1 - cosine_distance`) so downstream
HITL confidence gating (`HITL_CONFIDENCE_THRESHOLD=0.40`) remains calibrated.
"""

import logging
from dataclasses import dataclass
from typing import Any

from sqlalchemy import Float, Text, case, cast, func, literal, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db.models import Document, DocumentChunk

logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    """Represents a grounded chunk retrieved from PostgreSQL."""

    chunk_id: str
    document_id: str
    filename: str
    chunk_index: int
    content: str
    metadata: dict[str, Any]
    score: float
    snippet: str
    rrf_score: float | None = None
    dense_rank: int | None = None
    fts_rank: int | None = None


def _build_snippet(content_text: str) -> str:
    """Return a clean ~200-char citation snippet."""
    snippet = content_text[:200].strip()
    if len(content_text) > 200:
        snippet += "..."
    return snippet


def build_dense_retrieval_stmt(query_vector: list[float], top_k: int) -> Any:
    """Build SQLAlchemy query for dense-only pgvector HNSW cosine similarity search."""
    score_expr = (1.0 - DocumentChunk.embedding.cosine_distance(query_vector)).label("score")
    return (
        select(
            DocumentChunk.id,
            DocumentChunk.document_id,
            Document.filename,
            DocumentChunk.chunk_index,
            DocumentChunk.content,
            DocumentChunk.chunk_metadata,
            score_expr,
        )
        .join(Document, DocumentChunk.document_id == Document.id)
        .where(Document.status == "indexed")
        .order_by(DocumentChunk.embedding.cosine_distance(query_vector))
        .limit(top_k)
    )


def build_hybrid_retrieval_stmt(
    query_vector: list[float],
    query_text: str,
    top_k: int,
    candidate_pool: int | None = None,
    rrf_k: int | None = None,
    dense_weight: float | None = None,
    fts_weight: float | None = None,
) -> Any:
    """Build single-query Hybrid (pgvector + tsvector) + RRF SQLAlchemy statement."""
    pool = max(top_k * 4, candidate_pool or settings.hybrid_candidate_pool)
    k_rrf = float(rrf_k if rrf_k is not None else settings.rrf_k)
    w_dense = float(dense_weight if dense_weight is not None else settings.hybrid_dense_weight)
    w_fts = float(fts_weight if fts_weight is not None else settings.hybrid_fts_weight)

    dist_expr = DocumentChunk.embedding.cosine_distance(query_vector)
    dense_cte = (
        select(
            DocumentChunk.id.label("chunk_id"),
            func.row_number().over(order_by=dist_expr.asc()).label("dense_rank"),
        )
        .join(Document, DocumentChunk.document_id == Document.id)
        .where(Document.status == "indexed")
        .order_by(dist_expr.asc())
        .limit(pool)
        .cte("dense_candidates")
    )

    # Expand plainto_tsquery ('a' & 'b') into OR ('a' | 'b') so natural-language queries
    # containing non-verbatim words still match exact handbook terms and rank by overlap.
    plain_tsq_text = cast(func.plainto_tsquery("english", query_text), Text)
    or_tsq_text = func.nullif(func.replace(plain_tsq_text, " & ", " | "), "")
    ts_query = func.to_tsquery("english", or_tsq_text)
    # Use ts_rank(..., 1) (normalized by 1 + log(doc length)) so dense multi-term matches rank highest
    fts_rank_expr = func.ts_rank(DocumentChunk.search_vector, ts_query, 1)
    fts_cte = (
        select(
            DocumentChunk.id.label("chunk_id"),
            func.row_number()
            .over(order_by=(fts_rank_expr.desc(), DocumentChunk.chunk_index.asc()))
            .label("fts_rank"),
        )
        .join(Document, DocumentChunk.document_id == Document.id)
        .where(
            Document.status == "indexed",
            DocumentChunk.search_vector.op("@@")(ts_query),
        )
        .order_by(fts_rank_expr.desc(), DocumentChunk.chunk_index.asc())
        .limit(pool)
        .cte("fts_candidates")
    )

    dense_rrf_term = case(
        (
            dense_cte.c.dense_rank.is_not(None),
            literal(w_dense, type_=Float)
            / (literal(k_rrf, type_=Float) + cast(dense_cte.c.dense_rank, Float)),
        ),
        else_=literal(0.0, type_=Float),
    )
    fts_rrf_term = case(
        (
            fts_cte.c.fts_rank.is_not(None),
            literal(w_fts, type_=Float)
            / (literal(k_rrf, type_=Float) + cast(fts_cte.c.fts_rank, Float)),
        ),
        else_=literal(0.0, type_=Float),
    )
    rrf_sum = (
        func.coalesce(dense_rrf_term, literal(0.0, type_=Float))
        + func.coalesce(fts_rrf_term, literal(0.0, type_=Float))
    ).label("rrf_score")

    fused_cte = (
        select(
            func.coalesce(dense_cte.c.chunk_id, fts_cte.c.chunk_id).label("chunk_id"),
            dense_cte.c.dense_rank.label("dense_rank"),
            fts_cte.c.fts_rank.label("fts_rank"),
            rrf_sum,
        )
        .select_from(
            dense_cte.outerjoin(
                fts_cte,
                dense_cte.c.chunk_id == fts_cte.c.chunk_id,
                full=True,
            )
        )
        .cte("fused")
    )

    score_expr = (1.0 - DocumentChunk.embedding.cosine_distance(query_vector)).label("score")

    return (
        select(
            DocumentChunk.id,
            DocumentChunk.document_id,
            Document.filename,
            DocumentChunk.chunk_index,
            DocumentChunk.content,
            DocumentChunk.chunk_metadata,
            score_expr,
            fused_cte.c.rrf_score,
            fused_cte.c.dense_rank,
            fused_cte.c.fts_rank,
        )
        .join(fused_cte, DocumentChunk.id == fused_cte.c.chunk_id)
        .join(Document, DocumentChunk.document_id == Document.id)
        .where(Document.status == "indexed")
        .order_by(fused_cte.c.rrf_score.desc(), score_expr.desc())
        .limit(top_k)
    )


async def retrieve_similar_chunks(
    db: AsyncSession,
    query_vector: list[float],
    top_k: int | None = None,
    query_text: str | None = None,
    mode: str | None = None,
) -> list[RetrievedChunk]:
    """Retrieve top-K document chunks via Hybrid Search + RRF or dense-only search.

    Args:
        db: Active SQLAlchemy AsyncSession.
        query_vector: 768-dimensional float embedding of the user query.
        top_k: Number of chunks to retrieve (defaults to settings.retrieval_top_k).
        query_text: Raw/sanitized user query string for tsvector lexical matching.
        mode: Retrieval mode override ('hybrid' or 'dense'). Defaults to settings.retrieval_mode.

    Returns:
        List of RetrievedChunk objects ordered by RRF rank (hybrid) or cosine similarity (dense).
    """
    k = top_k or settings.retrieval_top_k
    active_mode = (mode or settings.retrieval_mode or "hybrid").strip().lower()
    clean_text = (query_text or "").strip()

    use_hybrid = active_mode == "hybrid" and bool(clean_text)
    if use_hybrid:
        stmt = build_hybrid_retrieval_stmt(
            query_vector=query_vector,
            query_text=clean_text,
            top_k=k,
        )
    else:
        stmt = build_dense_retrieval_stmt(query_vector=query_vector, top_k=k)

    result = await db.execute(stmt)
    rows = result.all()

    chunks: list[RetrievedChunk] = []
    for row in rows:
        content_text = row.content or ""
        score_val = float(row.score) if row.score is not None else 0.0
        raw_rrf = getattr(row, "rrf_score", None)
        rrf_val = round(float(raw_rrf), 6) if isinstance(raw_rrf, int | float) else None
        raw_dr = getattr(row, "dense_rank", None)
        dense_rank_val = raw_dr if isinstance(raw_dr, int) else None
        raw_fr = getattr(row, "fts_rank", None)
        fts_rank_val = raw_fr if isinstance(raw_fr, int) else None

        chunks.append(
            RetrievedChunk(
                chunk_id=str(row.id),
                document_id=str(row.document_id),
                filename=row.filename,
                chunk_index=row.chunk_index,
                content=content_text,
                metadata=row.chunk_metadata or {},
                score=round(score_val, 4),
                snippet=_build_snippet(content_text),
                rrf_score=rrf_val,
                dense_rank=dense_rank_val,
                fts_rank=fts_rank_val,
            )
        )

    logger.info(
        "Retrieved %d chunks (mode=%s, top_k=%d)",
        len(chunks),
        "hybrid" if use_hybrid else "dense",
        k,
    )
    return chunks
