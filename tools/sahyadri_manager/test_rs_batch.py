"""Tests of the size limit of a Rockstar batch (``manager.rs_batch_cap``)."""
import os
import sys
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import manager as M  # noqa: E402

CFG = dict(sites=dict(pride=dict(rs_local_gb=650), leap={}))


def test_default():
    """20 snapshots at 2048^3, eight times as many at 1024^3; also where a site sets nothing."""
    assert M.rs_batch_cap(dict(NPART='2048'), CFG) == 20
    assert M.rs_batch_cap(dict(NPART='1024'), CFG) == 160
    assert M.rs_batch_cap(dict(NPART='2048'), CFG, 'leap') == 20


def test_settings():
    """The site's disk, RS_BATCH_MAX, and no limit (0)."""
    assert M.rs_batch_cap(dict(NPART='2048'), CFG, 'pride') == 10
    assert M.rs_batch_cap(dict(NPART='2048', RS_BATCH_MAX='15'), CFG) == 15
    assert M.rs_batch_cap(dict(NPART='2048', RS_BATCH_MAX='0'), CFG) is None
    assert M.rs_batch_cap(dict(NPART='2048'), dict(rs_local_gb=0)) is None


def test_shared_output():
    """No limit when Rockstar writes to the shared halo directory."""
    assert M.rs_batch_cap(dict(NPART='2048', RS_LOCAL_OUT='0'), CFG) is None
    assert M.rs_batch_cap(dict(NPART='2048', RS_NODES='2'), CFG) is None


def submitted(done, sim_done=True, ready=range(101)):
    """Snapshot range that ``Manager.policy`` submits for a 2048^3 run with the snapshots ``done`` (None: nothing)."""
    run = mock.MagicMock(E=dict(NPART='2048', RS_BATCH='1'), site=M.LOCAL, ms={}, outs=list(range(101)),
                         stalled=None, busy=False, err=None, remote=False)
    run.stage_site.return_value = M.LOCAL
    m = mock.MagicMock(cfg=dict(M.DEFAULT_CFG), queues={}, qtime=0.0)
    m.qinfo.return_value = {}
    D = dict(jobs=[], active=[], rs_done=list(done), ready=list(ready), sim_done=sim_done, last={}, archive=None)
    M.Manager.policy(m, run, D, 0)
    c = [x for x in run.submit.call_args_list if x[0][0] == 'rockstar']
    return c[0][0][1][1] if c else None


def test_policy():
    """r15 on 1 Jan 2027 (70-100 left): 70-89, then 90-100; short batches and the minimum of 10 as before."""
    assert submitted(range(70)) == '70-89'
    assert submitted(range(90)) == '90-100'
    assert submitted(range(70), sim_done=False, ready=range(82)) == '70-81'
    assert submitted(range(70), sim_done=False, ready=range(75)) is None


if __name__ == '__main__':
    for n, f in sorted(globals().items()):
        if n.startswith('test_'):
            f()
            print('ok', n)
