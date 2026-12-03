"""Print the contents of the forgery database (see docs/database.md for the schema).

Usage:  python scripts/inspect_db.py
Reads FORGERY_DATABASE_URL from the environment or .env (default: local PostgreSQL from docker-compose.dev.yml).
"""
import os

from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv()
DEFAULT_URL = "postgresql+psycopg://forgery:forgery@localhost:5432/forgery"
# `or` (not a getenv default) so an empty FORGERY_DATABASE_URL also falls back
DATABASE_URL = os.getenv("FORGERY_DATABASE_URL") or DEFAULT_URL


def inspect_database() -> None:
    engine = create_engine(DATABASE_URL)
    with engine.connect() as conn:
        # `status` lives on predictions (one row per analysis run), not on videos.
        print("=== VIDEOS TABLE ===")
        videos = conn.execute(text("SELECT id, filename, created_at FROM videos ORDER BY created_at DESC")).fetchall()
        for v in videos:
            print(dict(v._mapping))

        print("\n=== PREDICTIONS TABLE ===")
        preds = conn.execute(
            text(
                "SELECT id, video_id, status, label, forged_probability, processing_sec, error "
                "FROM predictions ORDER BY id DESC"
            )
        ).fetchall()
        for p in preds:
            print(dict(p._mapping))


if __name__ == "__main__":
    inspect_database()
