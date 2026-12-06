"""A confirmed `gateway restart --yes` shortens the restart's after-turn wait to a short grace."""
import asyncio
import time
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.run_active_work_verb import interrupt_restart_wait_verb
from gateway.run_shutdown import arm_restart_interrupt, restart_interrupt_grace
from tests.gateway.restart_test_helpers import make_restart_runner


def _busy_runner(timeout=60.0):
    runner, _adapter = make_restart_runner()
    runner.stop = AsyncMock()
    runner._restart_after_turn_timeout = timeout
    runner._running_agents["agent:main:telegram:dm:1"] = MagicMock()
    return runner


@pytest.mark.asyncio
async def test_armed_interrupt_caps_the_wait_before_it_starts():
    runner = _busy_runner()
    arm_restart_interrupt(runner, 0.2)
    started = time.monotonic()
    assert runner.request_restart(detached=False, via_service=True) is True
    await asyncio.wait_for(runner._restart_task, timeout=5)
    assert time.monotonic() - started < 3
    runner.stop.assert_awaited_once()
    assert runner._running_agents  # still there: stop() owns the interrupt


@pytest.mark.asyncio
async def test_interrupt_armed_during_the_wait_shortens_it():
    runner = _busy_runner()
    assert runner.request_restart(detached=False, via_service=True) is True
    await asyncio.sleep(0.3)
    runner.stop.assert_not_awaited()
    arm_restart_interrupt(runner, 0.2)
    await asyncio.wait_for(runner._restart_task, timeout=5)
    runner.stop.assert_awaited_once()


def test_arm_expires_when_no_restart_follows(monkeypatch):
    runner, _adapter = make_restart_runner()
    arm_restart_interrupt(runner, 30)
    assert restart_interrupt_grace(runner) == 30
    real = time.monotonic
    monkeypatch.setattr(time, "monotonic", lambda: real() + 3600)
    assert restart_interrupt_grace(runner) is None


def test_grace_is_clamped():
    runner, _adapter = make_restart_runner()
    assert arm_restart_interrupt(runner, -5) == 0
    assert arm_restart_interrupt(runner, 10_000) == 600


@pytest.mark.asyncio
async def test_control_verb_arms_on_the_loop():
    runner, _adapter = make_restart_runner()
    handler = interrupt_restart_wait_verb(runner, asyncio.get_running_loop())
    answer = await asyncio.get_running_loop().run_in_executor(None, handler, {"grace_s": "12"})
    assert answer["armed"] is True and answer["grace_s"] == 12
    assert restart_interrupt_grace(runner) == 12
    bad = await asyncio.get_running_loop().run_in_executor(None, handler, {"grace_s": "soon"})
    assert bad["grace_s"] == 30
