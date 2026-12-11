from __future__ import annotations

import os
import random
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, TypeVar

_T = TypeVar("_T")

_SCHEMA_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS entries (
        cache_key TEXT PRIMARY KEY,
        payload BLOB NOT NULL,
        meta TEXT,
        size_bytes INTEGER NOT NULL,
        created_at REAL NOT NULL,
        last_accessed REAL NOT NULL
    ) WITHOUT ROWID
    """,
    "CREATE INDEX IF NOT EXISTS idx_entries_lru ON entries (last_accessed, cache_key)",
    """
    CREATE TABLE IF NOT EXISTS stats (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        entry_count INTEGER NOT NULL,
        total_bytes INTEGER NOT NULL
    )
    """,
    "INSERT OR IGNORE INTO stats (id, entry_count, total_bytes) VALUES (1, 0, 0)",
)

_THREAD_LOCAL = threading.local()
_LOCKED_TOKENS = ("locked", "busy")


@dataclass
class _CachedConnection:
    conn: sqlite3.Connection
    dev: int
    ino: int


def _is_busy_error(exc: sqlite3.OperationalError) -> bool:
    message = str(exc).lower()
    return any(token in message for token in _LOCKED_TOKENS)


def _run_with_retry(fn: Callable[[], _T], *, max_attempts: int = 24) -> _T:
    delay = 0.002
    for attempt in range(max_attempts):
        try:
            return fn()
        except sqlite3.OperationalError as exc:
            if not _is_busy_error(exc) or attempt + 1 >= max_attempts:
                raise
            time.sleep(delay + random.uniform(0.0, delay))
            delay = min(delay * 1.6, 0.05)
    raise sqlite3.OperationalError("database is locked")


def _connection_store() -> dict[tuple[int, str], _CachedConnection]:
    store = getattr(_THREAD_LOCAL, "connections", None)
    if store is None:
        store = {}
        _THREAD_LOCAL.connections = store
    return store


def close_cached_connections() -> None:
    store = getattr(_THREAD_LOCAL, "connections", None)
    if not store:
        return
    for entry in list(store.values()):
        try:
            entry.conn.close()
        except sqlite3.Error:
            pass
    store.clear()


def _parse_positive_int_env(name: str, default: int) -> int:
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        parsed = int(raw)
    except ValueError:
        return default
    return parsed if parsed > 0 else default


class SqliteLruCache:
    def __init__(
        self,
        db_path: Path,
        *,
        max_entries: int,
        max_bytes: int,
        touch_interval: float = 60.0,
        busy_timeout_ms: int = 30_000,
    ) -> None:
        self.db_path = Path(db_path)
        self.max_entries = max(1, int(max_entries))
        self.max_bytes = max(1, int(max_bytes))
        self.touch_interval = max(0.0, float(touch_interval))
        self.busy_timeout_ms = max(100, int(busy_timeout_ms))

    def _open_connection(self, *, create: bool) -> sqlite3.Connection | None:
        resolved = str(self.db_path.resolve(strict=False))
        key = (os.getpid(), resolved)
        store = _connection_store()
        cached = store.get(key)
        try:
            stat_result = os.stat(self.db_path)
        except FileNotFoundError:
            stat_result = None

        if cached is not None:
            if (
                stat_result is not None
                and cached.dev == stat_result.st_dev
                and cached.ino == stat_result.st_ino
            ):
                return cached.conn
            try:
                cached.conn.close()
            except sqlite3.Error:
                pass
            store.pop(key, None)

        if stat_result is None and not create:
            return None

        if create:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        conn = sqlite3.connect(
            str(self.db_path),
            timeout=self.busy_timeout_ms / 1000.0,
            isolation_level=None,
        )
        try:
            self._configure_connection(conn, initialize_schema=create)
        except Exception:
            conn.close()
            raise

        stat_after = os.stat(self.db_path)
        store[key] = _CachedConnection(
            conn=conn,
            dev=stat_after.st_dev,
            ino=stat_after.st_ino,
        )
        return conn

    def _configure_connection(
        self,
        conn: sqlite3.Connection,
        *,
        initialize_schema: bool,
    ) -> None:
        def _setup() -> None:
            conn.execute(f"PRAGMA busy_timeout = {self.busy_timeout_ms}")
            conn.execute("PRAGMA temp_store = MEMORY")
            conn.execute("PRAGMA synchronous = NORMAL")
            if initialize_schema:
                conn.execute("PRAGMA journal_mode = WAL")
                conn.execute("BEGIN IMMEDIATE")
                try:
                    for stmt in _SCHEMA_STATEMENTS:
                        conn.execute(stmt)
                    conn.execute("COMMIT")
                except Exception:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                    raise

        _run_with_retry(_setup)

    def get(self, cache_key: str) -> tuple[bytes, str | None, float] | None:
        try:
            conn = self._open_connection(create=False)
            if conn is None:
                return None

            def _read() -> tuple[bytes, str | None, float, float] | None:
                row = conn.execute(
                    "SELECT payload, meta, created_at, last_accessed "
                    "FROM entries WHERE cache_key = ?",
                    (cache_key,),
                ).fetchone()
                if row is None:
                    return None
                return bytes(row[0]), row[1], float(row[2]), float(row[3])

            record = _run_with_retry(_read)
            if record is None:
                return None
            payload, meta, created_at, last_accessed = record
            now = time.time()
            if now - last_accessed >= self.touch_interval:
                self._touch_best_effort(conn, cache_key, now)
            return payload, meta, created_at
        except (OSError, sqlite3.Error):
            return None

    def _touch_best_effort(
        self,
        conn: sqlite3.Connection,
        cache_key: str,
        now: float,
    ) -> None:
        try:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    "UPDATE entries SET last_accessed = ? WHERE cache_key = ?",
                    (now, cache_key),
                )
                conn.execute("COMMIT")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
        except sqlite3.Error:
            return

    def put(
        self,
        cache_key: str,
        payload: bytes,
        meta: str | None = None,
        *,
        created_at: float | None = None,
    ) -> bool:
        meta_size = len(meta.encode("utf-8")) if meta is not None else 0
        size_bytes = len(payload) + meta_size
        if size_bytes > self.max_bytes:
            return False

        now = time.time()
        created = now if created_at is None else float(created_at)

        try:
            conn = self._open_connection(create=True)
            assert conn is not None

            def _write() -> None:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    existing = conn.execute(
                        "SELECT size_bytes FROM entries WHERE cache_key = ?",
                        (cache_key,),
                    ).fetchone()
                    conn.execute(
                        "INSERT INTO entries "
                        "(cache_key, payload, meta, size_bytes, created_at, last_accessed) "
                        "VALUES (?, ?, ?, ?, ?, ?) "
                        "ON CONFLICT(cache_key) DO UPDATE SET "
                        "payload = excluded.payload, "
                        "meta = excluded.meta, "
                        "size_bytes = excluded.size_bytes, "
                        "created_at = excluded.created_at, "
                        "last_accessed = excluded.last_accessed",
                        (cache_key, sqlite3.Binary(payload), meta, size_bytes, created, now),
                    )
                    if existing is None:
                        conn.execute(
                            "UPDATE stats SET entry_count = entry_count + 1, "
                            "total_bytes = total_bytes + ? WHERE id = 1",
                            (size_bytes,),
                        )
                    else:
                        delta = size_bytes - int(existing[0])
                        conn.execute(
                            "UPDATE stats SET total_bytes = total_bytes + ? WHERE id = 1",
                            (delta,),
                        )
                    self._evict_locked(conn, keep_key=cache_key)
                    conn.execute("COMMIT")
                except Exception:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                    raise

            _run_with_retry(_write)
            return True
        except (OSError, sqlite3.Error):
            return False

    def _evict_locked(self, conn: sqlite3.Connection, *, keep_key: str) -> None:
        row = conn.execute(
            "SELECT entry_count, total_bytes FROM stats WHERE id = 1"
        ).fetchone()
        if row is None:
            return
        entry_count, total_bytes = int(row[0]), int(row[1])
        if entry_count <= self.max_entries and total_bytes <= self.max_bytes:
            return

        while entry_count > self.max_entries or total_bytes > self.max_bytes:
            excess = max(entry_count - self.max_entries, 1)
            batch_limit = max(excess, 32)
            victims = conn.execute(
                "SELECT cache_key, size_bytes FROM entries "
                "WHERE cache_key != ? "
                "ORDER BY last_accessed ASC, cache_key ASC LIMIT ?",
                (keep_key, batch_limit),
            ).fetchall()
            if not victims:
                break
            to_delete: list[str] = []
            for victim_key, victim_size in victims:
                to_delete.append(victim_key)
                entry_count -= 1
                total_bytes -= int(victim_size)
                if entry_count <= self.max_entries and total_bytes <= self.max_bytes:
                    break
            placeholders = ",".join("?" for _ in to_delete)
            conn.execute(
                f"DELETE FROM entries WHERE cache_key IN ({placeholders})",
                to_delete,
            )
            conn.execute(
                "UPDATE stats SET entry_count = ?, total_bytes = ? WHERE id = 1",
                (max(0, entry_count), max(0, total_bytes)),
            )

    def delete(self, cache_key: str) -> None:
        try:
            conn = self._open_connection(create=False)
            if conn is None:
                return

            def _remove() -> None:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    existing = conn.execute(
                        "SELECT size_bytes FROM entries WHERE cache_key = ?",
                        (cache_key,),
                    ).fetchone()
                    if existing is not None:
                        conn.execute(
                            "DELETE FROM entries WHERE cache_key = ?",
                            (cache_key,),
                        )
                        conn.execute(
                            "UPDATE stats SET entry_count = MAX(0, entry_count - 1), "
                            "total_bytes = MAX(0, total_bytes - ?) WHERE id = 1",
                            (int(existing[0]),),
                        )
                    conn.execute("COMMIT")
                except Exception:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                    raise

            _run_with_retry(_remove)
        except (OSError, sqlite3.Error):
            return

    def stats(self) -> tuple[int, int]:
        conn = self._open_connection(create=False)
        if conn is None:
            return 0, 0
        row = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(size_bytes), 0) FROM entries"
        ).fetchone()
        if row is None:
            return 0, 0
        return int(row[0]), int(row[1])

    def integrity_check(self) -> str:
        conn = self._open_connection(create=False)
        if conn is None:
            return "ok"
        row = conn.execute("PRAGMA integrity_check").fetchone()
        return str(row[0]) if row else "error"
