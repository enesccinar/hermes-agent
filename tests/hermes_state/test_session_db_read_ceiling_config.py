"""The process-wide read-connection ceiling follows ``gateway.state_read_pool_max``."""

import pytest

import hermes_state_readpool
from hermes_state import SessionDB, _READ_POOL_MAX
from hermes_state_readpool import DEFAULT_READ_POOL_PROCESS_MAX, set_process_read_ceiling


@pytest.fixture
def restore_ceiling():
    yield
    set_process_read_ceiling(DEFAULT_READ_POOL_PROCESS_MAX)


def _open_dbs(tmp_path, n_files):
    dbs = []
    for i in range(n_files):
        d = SessionDB(db_path=tmp_path / f"p{i}" / "state.db")
        d.create_session(session_id="s1", source="cli", model="m")
        dbs.append(d)
    return dbs


def _fill_pools(dbs):
    held = []
    for d in dbs:
        for _ in range(_READ_POOL_MAX):
            conn = d._checkout_read_conn()
            if conn is None:
                break
            held.append((d, conn))
    return held


@pytest.mark.requires_wal
def test_raised_ceiling_lets_every_profile_fill_its_pool(tmp_path, restore_ceiling):
    """A multiplexer serving more profiles than the default fits keeps every pool full when raised."""
    n_files = DEFAULT_READ_POOL_PROCESS_MAX // _READ_POOL_MAX + 2
    set_process_read_ceiling(n_files * _READ_POOL_MAX)
    dbs = _open_dbs(tmp_path, n_files)
    try:
        held = _fill_pools(dbs)
        assert len(held) == n_files * _READ_POOL_MAX > DEFAULT_READ_POOL_PROCESS_MAX
        for d, conn in held:
            d._close_read_conn(conn)
    finally:
        for d in dbs:
            d.close()


@pytest.mark.requires_wal
def test_lowered_ceiling_refuses_new_reads_without_closing_open_ones(tmp_path, restore_ceiling):
    """Lowering below what is held keeps open connections and refuses new ones until enough release."""
    dbs = _open_dbs(tmp_path, 2)
    try:
        first, second = dbs
        held = [(first, first._checkout_read_conn()) for _ in range(3)]
        assert all(conn is not None for _, conn in held)
        set_process_read_ceiling(2)

        assert second._checkout_read_conn() is None
        assert all(conn.execute("SELECT 1").fetchone()[0] == 1 for _, conn in held)

        for d, conn in held:
            d._close_read_conn(conn)
        conn = second._checkout_read_conn()
        assert conn is not None
        second._close_read_conn(conn)
    finally:
        for d in dbs:
            d.close()
    assert hermes_state_readpool._process_read_permits.try_acquire(), "a process permit was stranded"
    hermes_state_readpool._process_read_permits.release()


def test_ceiling_below_one_is_rejected(restore_ceiling):
    with pytest.raises(ValueError):
        set_process_read_ceiling(0)
