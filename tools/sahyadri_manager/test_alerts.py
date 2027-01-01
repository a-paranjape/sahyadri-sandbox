"""Tests of the alerts: ``manager.alert_items`` (what is a problem) and ``mac_alerts.update`` (when to send)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mac_alerts as A  # noqa: E402
import manager as M  # noqa: E402

TB = 2.0 ** 40


def snap(**k):
    """A healthy state with the given changes."""
    s = dict(t=1000.0, heartbeat_s=1800, qok=True, host='pawna', nodes=[dict(host='node%d' % i, status='ok') for i in range(1, 5)],
             disk={'/user/x/scratch': dict(total=164 * TB, free=46 * TB), '/user1/y': dict(total=1, free=0, site='leap')},
             runs=[dict(name='Sahyadri_L200N2048/default2048/r14', failed=None, alerts={}, err=None, stage_names={'fits': 'parquet'})])
    s.update(k)
    return s


def keys(s, t=1010.0):
    """Keys of the problems in state ``s``."""
    return [i['key'] for i in M.alert_items(s, dict(alert_free_tb=[15, 5]), t)]


def test_healthy():
    """No problem in a healthy state; another site's full disk is not reported."""
    assert keys(snap()) == []


def test_nodes():
    """One bad node has to be confirmed; several at once are reported at once, as a file-system problem."""
    s = snap()
    s['nodes'][1]['status'] = 'bad'
    i = M.alert_items(s, {}, 1010.0)
    assert i[0]['key'] == 'node:node2' and i[0]['confirm']
    for n in s['nodes']:
        n['status'] = 'bad'
    i = M.alert_items(s, {}, 1010.0)
    assert len(i) == 4 and not i[0]['confirm'] and '/user' in i[0]['text']


def test_disk():
    """Both limits; just above a limit the alert is only kept."""
    for free, want in ((46, []), (16, [('disk:/user:15', True)]), (14, [('disk:/user:15', False)]),
                       (4, [('disk:/user:15', False), ('disk:/user:5', False)])):
        i = M.alert_items(snap(disk={'/user/x': dict(total=164 * TB, free=free * TB)}), dict(alert_free_tb=[15, 5]), 1010.0)
        assert [(x['key'], x['keep']) for x in i] == want


def test_runs():
    """Failures (not those the manager retries itself), watchdog alerts without their paths, a stuck manager."""
    s = snap()
    r = s['runs'][0]
    r['failed'] = dict(stage='fits', job='123.pawna')
    i = M.alert_items(s, {}, 1010.0)
    assert i[0]['text'] == 'L200N2048/default2048/r14: stage parquet failed (job 123)'
    r['failed']['auto_retry'] = True
    r['alerts'] = dict(sim_stalled=dict(t=1, msg='/user/shadab/secret'), rs_redo=dict(t=1, msg='x'))
    i = M.alert_items(s, {}, 1010.0)
    assert len(i) == 1 and 'secret' not in i[0]['text']
    assert keys(snap(), 1000.0 + 5000) == ['manager']


def test_update():
    """Opens once, confirms, keeps, clears after two checks, and stays quiet about the rest while pawna is unreachable."""
    st, x, c = {}, dict(key='a', text='A'), dict(key='c', text='C', confirm=True)
    assert A.update(st, [x, c], 0) == (['A'], [])
    assert A.update(st, [x, c], 1) == (['C'], [])
    assert A.update(st, [x, c], 2) == ([], [])
    assert A.update(st, [dict(x, keep=True)], 3) == ([], [])
    assert len(A.update(st, [dict(x, keep=True)], 4)[1]) == 1          # C cleared
    p = dict(key='pawna', text='P', confirm=True)
    for i, want in enumerate(([], ['P'], [], [])):
        assert A.update(st, [p], 5 + i) == (want, [])
    assert set(st['open']) == {'a', 'pawna'}
    A.update(st, [], 9)
    assert len(A.update(st, [], 10)[1]) == 2 and not st['open']
    assert A.update(st, [dict(x, keep=True)], 11) == ([], [])
    s, b = A.message(['A', 'B'], [], ['C'])
    assert s == 'Sahyadri: A (+1 more)' and 'Still open:\n- C' in b


if __name__ == '__main__':
    for n, f in sorted(globals().items()):
        if n.startswith('test_'):
            f()
            print('ok', n)
