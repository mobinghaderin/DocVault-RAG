"""Forward-only SQL migration runner (same approach as DocVault).

Applies `migrations/*.sql` in filename order, once each, as the schema owner. The vector
dimension is templated from settings and pinned in `index_meta` together with the
embedding model, because vectors from two different models are not comparable.
"""

from __future__ import annotations

import asyncio
from importlib.resources import files

import asyncpg

from docvault_rag.config import Settings, get_settings

APP_ROLE = "rag_app"


class EmbeddingMismatchError(RuntimeError):
    pass


async def ensure_app_role(conn: asyncpg.Connection, password: str) -> None:
    exists = await conn.fetchval("SELECT 1 FROM pg_roles WHERE rolname = $1", APP_ROLE)
    verb = "ALTER" if exists else "CREATE"
    quoted = await conn.fetchval("SELECT quote_literal($1)", password)
    await conn.execute(
        f"{verb} ROLE {APP_ROLE} WITH LOGIN NOSUPERUSER NOBYPASSRLS PASSWORD {quoted}"
    )


def _migrations() -> list[tuple[str, str]]:
    folder = files("docvault_rag") / "migrations"
    paths = sorted((p for p in folder.iterdir() if p.name.endswith(".sql")), key=lambda p: p.name)
    return [(p.name, p.read_text()) for p in paths]


async def migrate(settings: Settings | None = None) -> list[str]:
    settings = settings or get_settings()
    app_password = settings.database_url.hosts()[0]["password"] or ""
    conn = await asyncpg.connect(str(settings.migration_database_url))
    applied: list[str] = []
    try:
        await ensure_app_role(conn, app_password)
        await conn.execute(
            """CREATE TABLE IF NOT EXISTS schema_migrations (
                   filename   text PRIMARY KEY,
                   applied_at timestamptz NOT NULL DEFAULT now())"""
        )
        done = {r["filename"] for r in await conn.fetch("SELECT filename FROM schema_migrations")}
        for name, sql in _migrations():
            if name in done:
                continue
            sql = sql.replace("{{EMBEDDING_DIM}}", str(int(settings.embedding_dim)))
            async with conn.transaction():
                await conn.execute(sql)
                await conn.execute("INSERT INTO schema_migrations (filename) VALUES ($1)", name)
            applied.append(name)
        await pin_embedding_model(conn, settings)
    finally:
        await conn.close()
    return applied


def embedding_identity(settings: Settings) -> dict[str, str]:
    return {
        "embedding_model": f"{settings.embedding_provider}:{settings.embedding_model}",
        "embedding_dim": str(settings.embedding_dim),
    }


async def pin_embedding_model(conn: asyncpg.Connection, settings: Settings) -> None:
    """Record the embedding model on first run; refuse a different one afterwards."""
    wanted = embedding_identity(settings)
    for key, value in wanted.items():
        await conn.execute(
            "INSERT INTO index_meta (key, value) VALUES ($1, $2) ON CONFLICT DO NOTHING",
            key,
            value,
        )
    await check_embedding_model(conn, settings)


async def check_embedding_model(conn: asyncpg.Connection, settings: Settings) -> None:
    stored = dict(await conn.fetch("SELECT key, value FROM index_meta"))
    wanted = embedding_identity(settings)
    if any(stored.get(k) != v for k, v in wanted.items()):
        raise EmbeddingMismatchError(
            f"index was built with {stored.get('embedding_model')} "
            f"(dim {stored.get('embedding_dim')}) but settings ask for "
            f"{wanted['embedding_model']} (dim {wanted['embedding_dim']}); "
            "re-create the database or switch back"
        )


def main() -> None:
    applied = asyncio.run(migrate())
    print("Applied:", ", ".join(applied) if applied else "nothing (already up to date)")


if __name__ == "__main__":
    main()
