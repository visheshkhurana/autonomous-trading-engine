"""/health must answer while the tick is blocked on the venue.

The feed call used to run on the event loop. A blocked fake feed then
holds GET /health for as long as the venue call. After the offload, the
handler returns while that call is still sitting in a worker, and a
second tick for the same class does not start.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import engine as engine_mod
from fastapi.testclient import TestClient

from api.server import create_app
from tests.test_api_server import build_handle, settings
from tests.test_engine import build

# Production crypto ticks are 5s apart and then sleep that interval again.
# The spacing harness uses the same 5s so the numbers are the loop's real
# cadence, with 1s/2s/3s of simulated venue latency and an 8s backup.
_INTERVAL_S = 5.0
_LATENCIES_S = (1.0, 2.0, 3.0)
_BACKUP_S = 12.0


def test_health_answers_while_the_feed_blocks() -> None:
    blocked = threading.Event()
    release = threading.Event()
    idents: list[int] = []
    inflight = {"n": 0, "max": 0}
    gate = threading.Lock()

    def extra(asset_class: Any, now: Any) -> dict[str, Any]:
        with gate:
            inflight["n"] += 1
            inflight["max"] = max(inflight["max"], inflight["n"])
        idents.append(threading.get_ident())
        try:
            blocked.set()
            release.wait(timeout=8)
            return {}
        finally:
            with gate:
                inflight["n"] -= 1

    harness = build(extra_provider=extra, tick_interval_s=0.05)
    loop_ident: dict[str, int] = {}

    @asynccontextmanager
    async def _lifespan(_app: Any):
        loop_ident["id"] = threading.get_ident()
        await harness.engine.start()
        try:
            yield
        finally:
            release.set()
            await harness.engine.stop()

    app = create_app(build_handle(), settings())
    app.router.lifespan_context = _lifespan

    with TestClient(app) as client:
        assert blocked.wait(3), "the tick never called the feed"
        time.sleep(0.25)
        assert inflight["max"] == 1
        assert inflight["n"] == 1
        box: dict[str, Any] = {}

        def _get() -> None:
            started = time.perf_counter()
            box["response"] = client.get("/health")
            box["elapsed"] = time.perf_counter() - started

        getter = threading.Thread(target=_get)
        getter.start()
        getter.join(1.0)
        if getter.is_alive():
            release.set()
            getter.join(5)
            raise AssertionError("/health did not return within 1s while the feed was blocked")
        response = box["response"]
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}
        assert box["elapsed"] < 0.5
        assert idents[0] != loop_ident["id"]
        release.set()


def test_tick_spacing_with_venue_latency_and_a_backup(capsys: Any) -> None:
    """Paper loop, before (inline) vs after (offloaded). Prints the stats."""
    before = asyncio.run(_measure(inline=True))
    after = asyncio.run(_measure(inline=False))
    payload = {"before": before, "after": after,
               "interval_s": _INTERVAL_S, "backup_s": _BACKUP_S,
               "venue_latency_s": list(_LATENCIES_S)}
    text = json.dumps(payload)
    Path("/tmp/tick_spacing.json").write_text(text)
    print("TICK_SPACING " + text)
    # The backup used to freeze the loop for its whole duration. Offloaded,
    # the probe keeps waking and tick spacing stays near latency + interval.
    assert before["max_probe_gap_s"] > _BACKUP_S * 0.7
    assert after["max_probe_gap_s"] < 1.0
    # The gap that contains the backup stretches by about backup - interval
    # when the copy runs on the loop, and does not when it runs on a thread.
    assert before["spacings_s"][0] > (
        after["spacings_s"][0] + (_BACKUP_S - _INTERVAL_S) * 0.5)
    assert after["spacings_s"]
    for spacing, latency in zip(after["spacings_s"], _LATENCIES_S):
        assert spacing < latency + _INTERVAL_S + 2.0


async def _measure(*, inline: bool) -> dict[str, Any]:
    starts: list[float] = []
    calls = {"n": 0}

    def extra(asset_class: Any, now: Any) -> dict[str, Any]:
        n = calls["n"]
        calls["n"] += 1
        starts.append(time.perf_counter())
        time.sleep(_LATENCIES_S[min(n, len(_LATENCIES_S) - 1)])
        return {}

    harness = build(extra_provider=extra, tick_interval_s=_INTERVAL_S)
    original = engine_mod._offload
    if inline:
        async def _inline(fn, *args):  # type: ignore[no-untyped-def]
            return fn(*args)
        engine_mod._offload = _inline

    gaps: list[float] = []
    stop = asyncio.Event()

    async def probe() -> None:
        previous = time.perf_counter()
        while not stop.is_set():
            await asyncio.sleep(0.05)
            now = time.perf_counter()
            gaps.append(now - previous)
            previous = now

    async def backup() -> None:
        await asyncio.sleep(0.05)
        if inline:
            time.sleep(_BACKUP_S)
        else:
            await asyncio.to_thread(time.sleep, _BACKUP_S)

    try:
        await harness.engine.start()
        probe_task = asyncio.create_task(probe())
        backup_task = asyncio.create_task(backup())
        deadline = time.perf_counter() + 60
        while (len(starts) < 3 or not backup_task.done()) and time.perf_counter() < deadline:
            await asyncio.sleep(0.05)
        await backup_task
    finally:
        stop.set()
        engine_mod._offload = original
        await harness.engine.stop()

    spacings = [round(b - a, 3) for a, b in zip(starts, starts[1:])]
    return {
        "inline": inline,
        "ticks": len(starts),
        "spacings_s": spacings,
        "min_spacing_s": min(spacings) if spacings else None,
        "max_spacing_s": max(spacings) if spacings else None,
        "mean_spacing_s": (round(sum(spacings) / len(spacings), 3)
                           if spacings else None),
        "max_probe_gap_s": round(max(gaps), 3) if gaps else None,
    }
