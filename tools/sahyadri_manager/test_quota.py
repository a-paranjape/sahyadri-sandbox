"""Tests of a submission that PBS refuses because of its limit per user (``manager.QuotaWait``)."""
import os
import subprocess
import sys
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import manager as M  # noqa: E402

REFUSED = 'qsub: would exceed per-user limit on resource ncpus in complex\n'


def attempt(run, rc, out, err):
    """``Run.submit`` of ctrees with this answer of submit_pipeline.sh; returns (result or exception, ssh calls)."""
    with mock.patch.object(M, 'ssh', return_value=subprocess.CompletedProcess([], rc, out, err)) as s, \
            mock.patch.object(M, 'BUDGETS'):
        try:
            return M.Run.submit(run, 'ctrees'), s.call_count
        except Exception as e:  # noqa: BLE001
            return e, s.call_count


def remote_run():
    """A run on leap whose merger trees go to swarm (as r100)."""
    run = mock.MagicMock(remote=True, site='leap', ms=dict(submitted=[]), quota=None, E={})
    run.stage_site.return_value = 'swarm'
    run.site_conf.return_value = '/c'
    return run


def test_text():
    """Only the refusals for a limit on our jobs count."""
    assert M.quota_refusal('NOTE: x\n' + REFUSED) == REFUSED.strip()
    assert M.quota_refusal("qsub: would exceed queue generic's per-user limit of jobs in 'Q' state")
    assert M.quota_refusal('qsub: Job violates queue and/or server resource limits') is None
    assert M.quota_refusal('ssh: connect to host swarm port 22: Connection refused') is None


def test_submit():
    """Refused for the limit: wait, ask qsub again only after a while, then submit. Another error stays a failure."""
    with mock.patch.multiple(M.Run, GATE=None, PLACE=None, CFG=dict(sites=dict(swarm=dict(sandbox='/s', login='l')))):
        run = remote_run()
        e, n = attempt(run, 39, '', REFUSED)
        assert isinstance(e, M.QuotaWait) and 'swarm' in str(e) and n == 1
        e2, n = attempt(run, 39, '', REFUSED)
        assert isinstance(e2, M.QuotaWait) and str(e2) == str(e) and n == 0
        run.quota = (run.quota[0], 0, run.quota[2])
        res, n = attempt(run, 0, 'ctrees 123.swarm (1 node, 24:00:00)\n', '')
        assert not isinstance(res, Exception) and n == 1 and run.ms['submitted'][0]['job'] == '123'
        e, n = attempt(remote_run(), 1, '', 'qsub: Unknown queue\n')
        assert type(e) is RuntimeError


def test_partial():
    """Part of a chain went in before the refusal: a failure as before, so that nothing is submitted twice."""
    with mock.patch.multiple(M.Run, GATE=None, PLACE=None, CFG=dict(sites=dict(swarm=dict(sandbox='/s', login='l')))):
        e, n = attempt(remote_run(), 39, 'ctrees 123.swarm (1 node, 24:00:00)\n', REFUSED)
        assert type(e) is RuntimeError


if __name__ == '__main__':
    for n_, f in sorted(globals().items()):
        if n_.startswith('test_'):
            f()
            print('ok', n_)
