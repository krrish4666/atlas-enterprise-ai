"""app/db/init_db.py — Database and pgvector extension initialization.

Ensures the pgvector extension is enabled and all application tables
and indexes (including HNSW cosine index) are created on startup.
"""

import logging

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from app.db.models import Base
from app.db.session import engine as default_engine

logger = logging.getLogger(__name__)


async def init_db(engine: AsyncEngine | None = None) -> None:
    """Initialize pgvector extension and create all tables and indexes."""
    target_engine = engine or default_engine
    logger.info("Initializing database schema and pgvector extension…")

    async with target_engine.begin() as conn:
        # 1. Enable pgvector extension
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))

        # 2. Create tables and declarative indexes
        await conn.run_sync(Base.metadata.create_all)

        # 3. Idempotent schema migration for pre-existing DBs (generated tsvector + GIN)
        await conn.execute(
            text(
                """
                ALTER TABLE document_chunks
                ADD COLUMN IF NOT EXISTS search_vector tsvector
                GENERATED ALWAYS AS (to_tsvector('english', coalesce(content, ''))) STORED;
                """
            )
        )
        await conn.execute(
            text(
                """
                CREATE INDEX IF NOT EXISTS idx_document_chunks_search_vector_gin
                ON document_chunks USING gin (search_vector);
                """
            )
        )

    logger.info("Database schema initialized successfully.")
