"""A cron report lost to a network error before sending is retried, not dropped.

A DNS outage on the host made the live lane fail with the request never sent (the platform never
saw it) and a token-less satellite has no standalone fallback, so the run's report was lost. Such a
payload now waits in the delivery ledger as ``cron_network:<error>`` and is retried 1, 5 and 15 minutes
after each failure, then abandoned and logged as not delivered. A disconnect or timeout mid-send is
not retried: the platform may already have it. Separately, a reconnect-only row queued after the
adapter had already reconnected is replayed by the gateway's housekeeping instead of waiting for a
restart (the 2026-11-20 report that was abandoned two days later).
"""

import asyncio
import threading
import time
from unittest.mock import AsyncMock, MagicMock

import pytest

import cron.scheduler_delivery as sd
from gateway import delivery_ledger as dl
from gateway.config import GatewayConfig, Platform
from gateway.platforms.base import SendResult
from tests.fixtures.storage_holder import raw_holder
from tests.gateway.fixtures.storage_handles import storage_handle

DNS = "Cannot connect to host discord.com:443 ssl:default [nodename nor servname provided, or not known]"


@pytest.fixture(autouse=True)
def _fresh_ledger(monkeypatch):
    monkeypatch.setattr(dl, "ledger_enabled", lambda config=None: True)
    monkeypatch.setattr(sd, "_maybe_mirror_cron_delivery", lambda *a, **k: None)


@pytest.fixture
def gateway_loop():
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    yield loop
    loop.call_soon_threadsafe(loop.stop)


def _deliver(monkeypatch, loop, live_error):
    """The live lane raises ``live_error``; the token-less standalone lane fails. Returns the errors."""
    class Transport:
        adapter = type("Adapter", (), {"_owner_profile": "satellite"})()
        is_relay = False

        async def send(self, platform, chat_id, content, metadata=None):
            raise RuntimeError(live_error)

    fields = {name: None for name in sd._TargetDelivery.__dataclass_fields__}
    fields.update(job={"id": "job-1"}, platform=Platform.DISCORD, platform_name="discord", chat_id="155",
                  thread_id=None, transport=Transport(), config=GatewayConfig(), loop=loop,
                  target_adapters={}, mirror_text="", origin={})
    t = sd._TargetDelivery(**fields)
    monkeypatch.setattr(sd, "_standalone_send", lambda t, c, m: (None, "DISCORD_BOT_TOKEN is not set"))
    target_errors, delivery_errors = [], []
    assert not sd._deliver_via_live_adapter(
        t, "the report", [], target_errors=target_errors, delivery_errors=delivery_errors, unverified_targets=[])
    sd._deliver_standalone(t, "the report", [], target_errors, delivery_errors)
    return delivery_errors


def _only_row():
    with raw_holder(storage_handle(dl._scope().profile_dir))._read_ctx() as conn:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='delivery_obligations'").fetchone():
            return None  # the ledger table is created on its first write
        return conn.execute("SELECT state, attempts, last_error, updated_at FROM delivery_obligations").fetchone()


def test_never_sent_network_errors_are_told_apart_from_mid_send_ones():
    assert dl.is_never_sent_network_error(DNS)
    assert dl.is_never_sent_network_error("ClientConnectorError: [Errno 61] Connection refused")
    for maybe_sent in ("Server disconnected", "TimeoutError", "chat not found", "send_path_degraded", None):
        assert not dl.is_never_sent_network_error(maybe_sent)


def test_retry_schedule_is_1_5_15_minutes_then_nothing():
    err = dl.CRON_NETWORK_PREFIX + DNS
    assert [dl.retry_not_before(1000.0, err, n) for n in range(4)] == [1060.0, 1300.0, 1900.0, None]


def test_dns_failure_is_queued_and_retried_on_the_timer_without_a_marker(monkeypatch, gateway_loop):
    errors = _deliver(monkeypatch, gateway_loop, DNS)
    assert any("retries in 1, 5 and 15 minutes" in e for e in errors)
    state, attempts, last_error, updated = _only_row()
    assert (state, attempts, last_error) == ("failed", 0, dl.CRON_NETWORK_PREFIX + DNS)
    # The gateway's timer owns it, not the reconnect sweep.
    assert dl.reconnect_waiting() == []
    assert [r["platform"] for r in dl.pending_retries()] == ["discord"]
    assert dl.sweep_failed_for_runtime("discord", now=updated + 30, profile="satellite") == []
    [row] = dl.sweep_failed_for_runtime("discord", now=updated + 61, profile="satellite")
    assert row["content"] == "the report" and not row["needs_marker"] and "marker" not in row


def test_mid_send_disconnect_is_not_retried(monkeypatch, gateway_loop):
    errors = _deliver(monkeypatch, gateway_loop, "Server disconnected")
    assert not any("queued" in e for e in errors)
    assert _only_row() is None


def _runner(adapter):
    from gateway.run import GatewayRunner
    runner = object.__new__(GatewayRunner)
    runner.adapters = {}
    runner._profile_adapters = {"satellite": {Platform.DISCORD: adapter}} if adapter else {}
    runner._active_profile_name = lambda: "default"
    store = MagicMock()
    store.clear_resume_pending = AsyncMock()
    store._store = None
    runner.session_store = None
    runner._async_session_store = store
    return runner


def _adapter(*results, connected=True):
    adapter = MagicMock()
    adapter.is_connected = connected
    adapter.send_path_degraded = False
    adapter.send = AsyncMock(side_effect=list(results))
    return adapter


@pytest.mark.asyncio
async def test_failed_retries_keep_the_timer_then_end_not_delivered(monkeypatch, gateway_loop, caplog):
    _deliver(monkeypatch, gateway_loop, DNS)
    adapter = _adapter(*[SendResult(success=False, error=DNS)] * 3)
    runner = _runner(adapter)
    for _ in range(3):
        updated = _only_row()[3]
        claimed = dl.sweep_failed_for_runtime("discord", now=updated + 901, profile="satellite")
        await runner._redeliver_claimed_obligations(claimed)
    assert adapter.send.await_count == 3
    state, attempts, _, _ = _only_row()
    assert (state, attempts) == ("abandoned", 3)
    assert "not delivered after 3 retries" in caplog.text


@pytest.mark.asyncio
async def test_a_retry_that_gets_through_is_delivered_once(monkeypatch, gateway_loop):
    _deliver(monkeypatch, gateway_loop, DNS)
    adapter = _adapter(SendResult(success=False, error=DNS), SendResult(success=True, message_id="1"))
    runner = _runner(adapter)
    for wait in (61, 301):
        claimed = dl.sweep_failed_for_runtime("discord", now=_only_row()[3] + wait, profile="satellite")
        await runner._redeliver_claimed_obligations(claimed)
    assert adapter.send.await_count == 2
    assert _only_row()[:2] == ("delivered", 2)
    assert adapter.send.await_args.kwargs["content"] == "the report"


@pytest.mark.asyncio
async def test_housekeeping_replays_a_reconnect_only_row_once_the_adapter_is_back(monkeypatch, gateway_loop):
    _deliver(monkeypatch, gateway_loop, "send_path_degraded")  # queued after the reconnect sweep ran
    assert dl.reconnect_waiting() == [("discord", "satellite")]
    down = _adapter(connected=False)
    assert await _runner(down)._retry_waiting_ledger_rows() == 0
    assert down.send.await_count == 0 and _only_row()[:2] == ("failed", 0)  # no attempt spent while down
    up = _adapter(SendResult(success=True, message_id="1"))
    assert await _runner(up)._retry_waiting_ledger_rows() == 1
    assert _only_row()[0] == "delivered"
    assert up.send.await_args.kwargs["content"].endswith("the report")
