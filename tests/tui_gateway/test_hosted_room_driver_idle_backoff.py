"""Idle-supervisor backoff: profiles with no rooms must not poll their store flat out (upstream #143256).

On a multiplexed gateway every served profile owns a hosted-room driver thread, and each tick
re-reads the room store through the bindings provider. An empty pass doubles the next recheck
up to ``idle_poll_backoff_max_seconds``; a pass that finds rooms, or a wakeup, goes back to
``poll_interval_seconds``. The loop runs on the test thread with a scripted wake event, so the
requested waits are checked exactly, with no wall clock.
"""

from __future__ import annotations

from contextlib import contextmanager

from tests.waiting import wait_until
from tui_gateway.hosted_room_driver import HostedRoomRuntime


class _IdleRPC:
    """Never called: the scripted cycles route no turn; satisfies the constructor."""


@contextmanager
def _idle_turn_lock(_profile: str):
    yield


class _ScriptedWake:
    """The worker's wake event: records each requested wait and answers from ``woken``; when the
    script runs out it stops the runtime."""

    def __init__(self, runtime: HostedRoomRuntime, woken: list[bool]) -> None:
        self.runtime, self.woken, self.waits = runtime, list(woken), []

    def clear(self) -> None:
        pass

    def set(self) -> None:
        pass

    def wait(self, timeout: float) -> bool:
        self.waits.append(timeout)
        woke = self.woken.pop(0)
        if not self.woken:
            self.runtime._stop.set()
        return woke


def _runtime(tmp_path) -> HostedRoomRuntime:
    return HostedRoomRuntime(
        db_path=tmp_path / "state.db", rooms=list, rpc=_IdleRPC(), turn_lock=_idle_turn_lock,
        poll_interval_seconds=1.0, idle_poll_backoff_max_seconds=4.0)


def test_idle_passes_back_off_to_the_ceiling_and_a_pass_with_rooms_waits_the_base_interval(tmp_path):
    runtime = _runtime(tmp_path)
    passes = iter([True] * 5 + [False, True])

    def scripted_cycle() -> None:  # an empty pass flags itself idle, as _run_cycle does
        runtime._idle_tick = next(passes)

    runtime._run_cycle = scripted_cycle
    wake = runtime._wake = _ScriptedWake(runtime, [False] * 7)
    runtime._worker_loop()
    assert wake.waits == [1.0, 2.0, 4.0, 4.0, 4.0, 1.0, 1.0]


def test_a_wakeup_ends_the_idle_backoff_on_the_real_supervisor(tmp_path):
    """The started supervisor's real cycle: an empty roster backs off; a wakeup resets it."""
    runtime = _runtime(tmp_path)
    wake = runtime._wake = _ScriptedWake(runtime, [False, False, True, False, False])
    runtime.start()
    wait_until(lambda: not runtime._thread.is_alive(), timeout=10, what="the supervisor exited")
    assert wake.waits == [1.0, 2.0, 4.0, 1.0, 2.0]
