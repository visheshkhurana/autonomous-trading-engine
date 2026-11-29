"""Paged backups stay off the live database.

The deployed OKX process copied trader.db in one shot and then ran
PRAGMA integrity_check while the event loop had nothing else to do. These
tests pin the replacement: small pages, the check runs on the copy, and
retention stays at 6 copies unless the volume would drop under 35% free.
"""

from __future__ import annotations

import os
import sqlite3
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from core import db_backup


def _filled(path: Path, rows: int = 30) -> None:
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE t (b BLOB)")
    conn.executemany("INSERT INTO t VALUES (?)", [(os.urandom(2000),)] * rows)
    conn.commit()
    conn.close()


def test_backup_steps_in_pages_and_sleeps_between_them(tmp_path: Path) -> None:
    src = tmp_path / "live.db"
    dst = tmp_path / "copy.db"
    _filled(src)
    seen: list[tuple[int, int]] = []

    def progress(status: int, remaining: int, total: int) -> None:
        seen.append((remaining, total))

    started = time.perf_counter()
    steps = db_backup.backup_sqlite(
        str(src), str(dst), pages=2, sleep_s=0.02, progress=progress)
    elapsed = time.perf_counter() - started

    assert steps == len(seen)
    assert steps > 1
    for previous, current in zip(seen, seen[1:]):
        # Each step copies at most `pages` pages. A single-shot backup
        # would drop straight to zero.
        assert previous[0] - current[0] <= 2
    assert seen[-1][0] == 0
    # sleep= is between steps, so a multi-step copy cannot be instantaneous.
    assert elapsed >= (steps - 1) * 0.02 * 0.5

    live = sqlite3.connect(src)
    copy = sqlite3.connect(dst)
    try:
        assert live.execute("SELECT COUNT(*) FROM t").fetchone()[0] == 30
        assert copy.execute("SELECT COUNT(*) FROM t").fetchone()[0] == 30
    finally:
        live.close()
        copy.close()


def test_integrity_check_runs_on_the_copy_in_another_thread(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = tmp_path / "trader.db"
    _filled(src, rows=4)
    seen: dict[str, object] = {}
    real = db_backup.integrity_check_copy

    def spy(path: str) -> str:
        seen["path"] = os.path.abspath(path)
        seen["thread"] = threading.get_ident()
        return real(path)

    monkeypatch.setattr(db_backup, "integrity_check_copy", spy)
    result = db_backup.run_backup_cycle(
        str(src), pages=1, sleep_s=0, min_free_ratio=0)

    assert result.status == "ok"
    assert result.integrity == "ok"
    assert result.path is not None
    assert seen["thread"] != threading.get_ident()
    assert seen["path"] != os.path.abspath(src)
    assert ".partial-" in str(seen["path"])
    assert db_backup.integrity_check_copy(result.path) == "ok"
    # The live file is untouched and still readable.
    conn = sqlite3.connect(src)
    try:
        assert conn.execute("SELECT COUNT(*) FROM t").fetchone()[0] == 4
    finally:
        conn.close()


def test_a_failed_integrity_check_does_not_keep_the_copy(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = tmp_path / "trader.db"
    _filled(src, rows=2)
    monkeypatch.setattr(
        db_backup, "integrity_check_copy", lambda path: "malformed")
    result = db_backup.run_backup_cycle(
        str(src), pages=1, sleep_s=0, min_free_ratio=0)
    assert result.status == "failed"
    assert result.integrity == "malformed"
    assert list((tmp_path / "backups").glob("trader-*.db")) == []
    assert list((tmp_path / "backups").glob(".partial-*")) == []


def test_retention_keeps_six_newest(tmp_path: Path) -> None:
    directory = tmp_path / "backups"
    directory.mkdir()
    for i in range(8):
        path = directory / f"trader-2026010{i}T000000Z.db"
        path.write_bytes(b"x" * 10)
        os.utime(path, (1_700_000_000 + i, 1_700_000_000 + i))
    removed = db_backup.prune_backups(directory, keep=6)
    left = sorted(p.name for p in directory.glob("trader-*.db"))
    assert len(left) == 6
    assert len(removed) == 2
    assert "trader-20260100T000000Z.db" in {Path(p).name for p in removed}
    assert "trader-20260107T000000Z.db" in left


def test_low_free_space_deletes_old_copies_and_skips_the_new_one(
        tmp_path: Path) -> None:
    src = tmp_path / "trader.db"
    _filled(src, rows=2)
    backups = tmp_path / "backups"
    backups.mkdir()
    for i in range(3):
        path = backups / f"trader-2026010{i}T000000Z.db"
        path.write_bytes(b"old")
        os.utime(path, (1_700_000_000 + i, 1_700_000_000 + i))

    def disk_usage(path: str):
        # Constant and already under the floor, so deleting copies cannot
        # invent free space. The cycle must still not write a new file.
        return SimpleNamespace(total=1000, used=900, free=100)

    result = db_backup.run_backup_cycle(
        str(src), keep=6, min_free_ratio=0.35, pages=1, sleep_s=0,
        disk_usage=disk_usage)
    assert result.status == "skipped"
    assert "35%" in result.detail
    assert list(backups.glob("trader-*.db")) == []
    assert src.is_file()


def test_integrity_thread_runs_at_low_priority() -> None:
    box: dict[str, int] = {}

    def _run() -> None:
        box["before"] = db_backup.thread_nice()
        db_backup._deprioritize_thread()
        box["after"] = db_backup.thread_nice()

    thread = threading.Thread(target=_run)
    thread.start()
    thread.join()
    assert box["after"] >= 10
    assert box["after"] >= box["before"]


def test_pages_below_one_are_refused(tmp_path: Path) -> None:
    src = tmp_path / "s.db"
    _filled(src, rows=1)
    with pytest.raises(ValueError):
        db_backup.backup_sqlite(str(src), str(tmp_path / "d.db"), pages=0)
    with pytest.raises(ValueError):
        db_backup.backup_sqlite(str(src), str(tmp_path / "d.db"), pages=-1)
