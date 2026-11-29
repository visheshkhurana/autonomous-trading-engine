"""Paged SQLite backups that stay off the trading loop.

The OKX process keeps one ledger file on the machine volume. A single-shot
``backup()`` of that file, followed by ``PRAGMA integrity_check`` on the same
CPU, saturates the box for minutes. Fly's ``/health`` check shares the
process, so the check times out even though the handler itself does no work.

This module copies in small page chunks, sleeping between chunks, and runs
``integrity_check`` against the copy on a low-priority thread. The live
database is never the target of the check. Retention is at most ``keep``
completed copies, and a copy is not started (and older copies are deleted)
when it would leave the volume under ``min_free_ratio`` free.
"""

from __future__ import annotations

import ctypes
import logging
import os
import shutil
import sqlite3
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

LOG = logging.getLogger("trader.db_backup")

BACKUP_KEEP = 6
BACKUP_MIN_FREE_RATIO = 0.35
BACKUP_PAGES = 8
BACKUP_PAGE_SLEEP_S = 0.05
BACKUP_INTERVAL_S = 3600.0

_BACKUP_NAME = "trader-{stamp}.db"
_PARTIAL_PREFIX = ".partial-"


@dataclass(frozen=True)
class BackupResult:
    status: str
    path: Optional[str]
    integrity: Optional[str]
    steps: int
    deleted: tuple[str, ...]
    detail: str


def backup_sqlite(
    src_path: str,
    dest_path: str,
    *,
    pages: int = BACKUP_PAGES,
    sleep_s: float = BACKUP_PAGE_SLEEP_S,
    progress: Optional[Callable[[int, int, int], None]] = None,
) -> int:
    """Copy ``src_path`` to ``dest_path`` in pages, yielding between steps.

    Returns how many backup steps ran. ``pages`` must be at least 1 so the
    copy cannot be one unbounded read. ``sleep_s`` is the pause between
    steps (the sqlite3 ``backup(sleep=)`` argument).
    """
    if isinstance(pages, bool) or not isinstance(pages, int) or pages < 1:
        raise ValueError(f"pages must be an int >= 1, got {pages!r}")
    if isinstance(sleep_s, bool) or not isinstance(sleep_s, (int, float)) or sleep_s < 0:
        raise ValueError(f"sleep_s must be >= 0, got {sleep_s!r}")

    src = sqlite3.connect(src_path)
    dest = sqlite3.connect(dest_path)
    steps = 0
    try:
        src.execute("PRAGMA query_only=ON")
        src.execute("PRAGMA busy_timeout=5000")
        dest.execute("PRAGMA busy_timeout=5000")

        def _progress(status: int, remaining: int, total: int) -> None:
            nonlocal steps
            steps += 1
            if progress is not None:
                progress(status, remaining, total)
            # sqlite3's own sleep= only pauses when a step returns BUSY or
            # LOCKED. A successful chunk returns immediately, so the pause
            # that keeps a large copy from saturating the disk lives here,
            # between steps, while pages remain.
            if remaining > 0 and sleep_s > 0:
                time.sleep(sleep_s)

        src.backup(dest, pages=pages, progress=_progress, sleep=sleep_s)
        dest.commit()
    finally:
        dest.close()
        src.close()
    return steps


def integrity_check_copy(path: str) -> str:
    """``PRAGMA integrity_check`` on ``path``, which must be a backup copy.

    Lowers this thread's priority first so the check yields the CPU to the
    trading loop on a shared core. Opens the file read-only.
    """
    _deprioritize_thread()
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True)
    except sqlite3.Error as exc:
        return f"open failed: {exc}"
    try:
        try:
            row = conn.execute("PRAGMA integrity_check").fetchone()
        except sqlite3.Error as exc:
            return f"integrity_check failed: {exc}"
        if row is None:
            return "integrity_check returned no row"
        return str(row[0])
    finally:
        conn.close()


def run_backup_cycle(
    src_path: str,
    *,
    keep: int = BACKUP_KEEP,
    min_free_ratio: float = BACKUP_MIN_FREE_RATIO,
    pages: int = BACKUP_PAGES,
    sleep_s: float = BACKUP_PAGE_SLEEP_S,
    disk_usage: Callable[[str], object] = shutil.disk_usage,
    now: Optional[datetime] = None,
) -> BackupResult:
    """One backup of ``src_path``, then an integrity check of the copy.

    Does not run ``integrity_check`` on the live database. A failed check
    deletes the partial copy so it is not retained. ``:memory:`` and a
    missing file are skipped.
    """
    if keep < 1:
        raise ValueError(f"keep must be >= 1, got {keep!r}")
    if not 0 <= min_free_ratio < 1:
        raise ValueError(f"min_free_ratio must be in [0, 1), got {min_free_ratio!r}")
    if src_path == ":memory:" or not src_path:
        return BackupResult("skipped", None, None, 0, (), "no file database")
    src = Path(src_path)
    if not src.is_file():
        return BackupResult("skipped", None, None, 0, (), f"{src} does not exist")

    dest_dir = src.parent / "backups"
    dest_dir.mkdir(parents=True, exist_ok=True)
    deleted = _drop_partials(dest_dir)
    db_bytes = _db_bytes(src)
    deleted.extend(_make_room(
        dest_dir, db_bytes, min_free_ratio=min_free_ratio, disk_usage=disk_usage,
    ))
    if not _room_for(dest_dir, db_bytes, min_free_ratio, disk_usage):
        return BackupResult(
            "skipped", None, None, 0, tuple(deleted),
            f"free space would fall under {min_free_ratio:.0%} of the volume",
        )

    stamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    partial = dest_dir / f"{_PARTIAL_PREFIX}{_BACKUP_NAME.format(stamp=stamp)}"
    final = dest_dir / _BACKUP_NAME.format(stamp=stamp)
    try:
        steps = backup_sqlite(str(src), str(partial), pages=pages, sleep_s=sleep_s)
    except Exception as exc:
        partial.unlink(missing_ok=True)
        return BackupResult("failed", None, None, 0, tuple(deleted),
                            f"backup failed: {exc!r}")

    checked = _integrity_on_copy(str(partial))
    if checked != "ok":
        partial.unlink(missing_ok=True)
        return BackupResult(
            "failed", None, checked, steps, tuple(deleted),
            f"integrity_check on the copy: {checked}",
        )
    os.replace(partial, final)
    deleted.extend(prune_backups(dest_dir, keep=keep))
    deleted.extend(_make_room(
        dest_dir, 0, min_free_ratio=min_free_ratio, disk_usage=disk_usage,
    ))
    if not final.is_file():
        return BackupResult(
            "skipped", None, checked, steps, tuple(deleted),
            "copy removed to keep the volume above the free-space floor",
        )
    return BackupResult("ok", str(final), checked, steps, tuple(deleted), "ok")


def prune_backups(directory: Path, *, keep: int = BACKUP_KEEP) -> list[str]:
    """Delete completed backups beyond ``keep``. Newest mtime stays."""
    removed: list[str] = []
    files = _completed(directory)
    files.sort(key=lambda path: path.stat().st_mtime)
    extra = files[:-keep] if keep > 0 else files
    for path in extra:
        path.unlink(missing_ok=True)
        removed.append(str(path))
    return removed


def _integrity_on_copy(path: str) -> str:
    """Run the check on a different thread from the caller."""
    box: dict[str, str] = {}

    def _run() -> None:
        box["result"] = integrity_check_copy(path)
        box["thread"] = str(threading.get_ident())

    thread = threading.Thread(target=_run, name="trader-db-integrity", daemon=True)
    thread.start()
    thread.join()
    return box.get("result", "integrity thread returned nothing")


def _completed(directory: Path) -> list[Path]:
    return [
        path for path in directory.glob("trader-*.db")
        if path.is_file() and not path.name.startswith(_PARTIAL_PREFIX)
    ]


def _drop_partials(directory: Path) -> list[str]:
    removed: list[str] = []
    for path in directory.glob(f"{_PARTIAL_PREFIX}*"):
        if path.is_file():
            path.unlink(missing_ok=True)
            removed.append(str(path))
    return removed


def _db_bytes(path: Path) -> int:
    total = path.stat().st_size
    for suffix in ("-wal", "-shm"):
        extra = Path(str(path) + suffix)
        if extra.is_file():
            total += extra.stat().st_size
    return total


def _space(path: Path, disk_usage: Callable[[str], object]) -> tuple[int, int]:
    usage = disk_usage(str(path))
    total = int(getattr(usage, "total"))
    free = int(getattr(usage, "free"))
    return total, free


def _room_for(
    directory: Path,
    extra_bytes: int,
    min_free_ratio: float,
    disk_usage: Callable[[str], object],
) -> bool:
    total, free = _space(directory if directory.exists() else directory.parent, disk_usage)
    if total <= 0:
        return False
    remain = free - extra_bytes
    return remain >= 0 and (remain / total) >= min_free_ratio


def _make_room(
    directory: Path,
    extra_bytes: int,
    *,
    min_free_ratio: float,
    disk_usage: Callable[[str], object],
) -> list[str]:
    """Delete oldest completed backups until a copy of ``extra_bytes`` fits.

    ``extra_bytes`` is 0 when the question is only "is the volume still at
    the free-space floor after the copy".
    """
    removed: list[str] = []
    while not _room_for(directory, extra_bytes, min_free_ratio, disk_usage):
        files = _completed(directory)
        if not files:
            break
        files.sort(key=lambda path: path.stat().st_mtime)
        oldest = files[0]
        oldest.unlink(missing_ok=True)
        removed.append(str(oldest))
    return removed


def _deprioritize_thread() -> None:
    """Raise this thread's niceness so a long integrity check yields the CPU.

    ``os.nice`` is process-wide on Linux. ``setpriority`` on the thread id
    is per-thread. Best-effort: a failure leaves the thread at its current
    priority and the check still runs on the copy, not on the live file.
    """
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        tid = threading.get_native_id()
        if libc.setpriority(0, tid, 10) != 0:
            LOG.debug("setpriority failed: errno %s", ctypes.get_errno())
    except Exception as exc:
        LOG.debug("could not lower integrity-check priority: %r", exc)


def thread_nice() -> int:
    """Niceness of the calling thread. Tests use this."""
    libc = ctypes.CDLL(None, use_errno=True)
    tid = threading.get_native_id()
    return int(libc.getpriority(0, tid))
