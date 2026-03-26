"""
LLM Response Cache
Caches LLM responses in a local SQLite database.
Supports exact match and fuzzy match lookup.
"""
import hashlib
import json
import logging
import sqlite3
import time
from pathlib import Path

from config import cargar_config

logger = logging.getLogger(__name__)

_DB_SCHEMA = """
CREATE TABLE IF NOT EXISTS llm_cache (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    modelo TEXT NOT NULL,
    prompt_hash TEXT NOT NULL,
    prompt TEXT NOT NULL,
    respuesta TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_cache_lookup
    ON llm_cache (modelo, prompt_hash);
"""


class LLMCache:
    """SQLite-backed cache for LLM responses.

    Parameters
    ----------
    modo : str
        "exact" (default) — match by SHA-256 hash of (model, prompt).
        "fuzzy"           — if exact miss, fall back to cosine similarity
                            against cached prompts for the same model.
    umbral_similitud : float
        Minimum cosine similarity for a fuzzy hit (default 0.95).
    """

    def __init__(
        self,
        modo: str = "exact",
        umbral_similitud: float = 0.95,
        db_path: str | Path | None = None,
    ):
        cfg = cargar_config()
        if db_path is None:
            db_path = Path(cfg["rutas"]["cache"]) / "llm_cache.db"
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self.modo = modo
        self.umbral_similitud = umbral_similitud
        self._embedding_model = None

        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.executescript(_DB_SCHEMA)
        self._conn.commit()

        count = self._conn.execute("SELECT COUNT(*) FROM llm_cache").fetchone()[0]
        logger.info(
            f"LLM cache initialized: {self.db_path} "
            f"({count} entries, mode={self.modo})"
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get(self, modelo: str, prompt: str) -> str | None:
        """Look up a cached response. Returns None on miss."""
        # 1. Try exact match
        prompt_hash = self._hash(modelo, prompt)
        row = self._conn.execute(
            "SELECT respuesta FROM llm_cache WHERE modelo = ? AND prompt_hash = ? LIMIT 1",
            (modelo, prompt_hash),
        ).fetchone()
        if row is not None:
            logger.debug("LLM cache HIT (exact)")
            return row[0]

        # 2. Fuzzy fallback
        if self.modo == "fuzzy":
            return self._fuzzy_lookup(modelo, prompt)

        return None

    def put(self, modelo: str, prompt: str, respuesta: str) -> None:
        """Store a response in the cache."""
        prompt_hash = self._hash(modelo, prompt)
        self._conn.execute(
            "INSERT INTO llm_cache (modelo, prompt_hash, prompt, respuesta, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (modelo, prompt_hash, prompt, respuesta, time.time()),
        )
        self._conn.commit()

    def stats(self) -> dict:
        """Return cache statistics."""
        row = self._conn.execute(
            "SELECT COUNT(*), COUNT(DISTINCT modelo) FROM llm_cache"
        ).fetchone()
        return {"total_entries": row[0], "distinct_models": row[1]}

    def close(self) -> None:
        self._conn.close()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _hash(modelo: str, prompt: str) -> str:
        key = f"{modelo}||{prompt}"
        return hashlib.sha256(key.encode("utf-8")).hexdigest()

    def _fuzzy_lookup(self, modelo: str, prompt: str) -> str | None:
        """Cosine-similarity search over cached prompts for the same model."""
        rows = self._conn.execute(
            "SELECT prompt, respuesta FROM llm_cache WHERE modelo = ?",
            (modelo,),
        ).fetchall()
        if not rows:
            return None

        embedder = self._get_embedding_model()
        import numpy as np

        prompt_emb = embedder.encode([prompt], normalize_embeddings=True)
        cached_prompts = [r[0] for r in rows]
        cached_embs = embedder.encode(cached_prompts, normalize_embeddings=True)

        sims = np.dot(cached_embs, prompt_emb.T).flatten()
        best_idx = int(np.argmax(sims))
        best_sim = float(sims[best_idx])

        if best_sim >= self.umbral_similitud:
            logger.debug(f"LLM cache HIT (fuzzy, sim={best_sim:.4f})")
            return rows[best_idx][1]

        logger.debug(f"LLM cache MISS (fuzzy, best_sim={best_sim:.4f})")
        return None

    def _get_embedding_model(self):
        if self._embedding_model is None:
            from sentence_transformers import SentenceTransformer
            self._embedding_model = SentenceTransformer(
                "paraphrase-multilingual-MiniLM-L12-v2"
            )
        return self._embedding_model
