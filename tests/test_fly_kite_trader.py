"""The OKX app's fly.toml. kite-trader-kraken is a different app and has
no file in this repo; this test only reads fly.toml."""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FLY = ROOT / "fly.toml"


def test_okx_health_check_timeout_and_grace() -> None:
    text = FLY.read_text()
    doc = tomllib.loads(text)
    assert doc["app"] == "kite-trader"
    check = doc["checks"]["health"]
    assert check["type"] == "http"
    assert check["port"] == 8080
    assert check["method"] == "GET"
    assert check["path"] == "/health"
    assert check["interval"] == "30s"
    assert check["timeout"] == "20s"
    assert check["grace_period"] == "1m"
    # Fly's checks table does not define max_retries. Leaving it out is
    # the supported shape; a made-up key would fail a later deploy.
    assert "max_retries" not in check
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        assert "max_retries" not in stripped
    env = doc["env"]
    assert env["TRADER_FEED"] == "okx"
    assert "KRAKEN_LIVE" not in env
    assert "TRADER_CRYPTO_VENUE" not in env
    assert "CRYPTO_LIVE" not in env
    assert "TRADER_MODE" not in env
    assert "/ready" not in check["path"]
