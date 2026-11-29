#!/usr/bin/env python3
"""Make a read-only, static copy of the run manager's page, to be put on a web server.

    static_snapshot.py --out DIR [--host USER@HOST] [--sock PATH]

Runs on the Mac. It reads the live manager over ssh (``curl --unix-socket`` on the manager's host, so nothing is
installed on that host and the manager is only read, never changed), and writes into DIR:

  * ``index.html``  the page the manager serves, with a small prelude that makes it read-only: ``/api/state`` is
                    read from ``state.json``, every other ``/api/...`` call (actions, job logs) answers "read-only
                    snapshot", the P(k) images come from ``plots/``, and a ``noindex`` tag is added;
  * ``state.json``  the manager's state, redacted (see ``redact``) and with ``snapshot_t`` (time of the snapshot);
  * ``plots/*.png`` the P(k) summary plot of each run that has one (only when the manager serves it).

Files are written through a temporary name and renamed, so a half-written file is never uploaded.
The page re-reads ``state.json`` every two minutes; the copy is only as new as the last snapshot.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

DEFAULT_HOST = os.environ.get('SAHYADRI_HOST', 'shadab@pawna.theory.tifr.res.in')
DEFAULT_SOCK = os.environ.get('SAHYADRI_SOCK', '/user/shadab/.sahyadri_mgr/gui.sock')
KEEP_LAST = 40                 # events and actions kept per run (the page shows them as a list)
USER_AT_HOST = re.compile(r'\b[A-Za-z0-9._-]+@(?=[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.(?:tifr|iucaa)\.)')

PRELUDE = """<script>
// static snapshot: the manager is not reachable from here, so the page reads state.json and cannot act
(function(){
  const of = window.fetch.bind(window);
  const ro = () => new Response(JSON.stringify({ok:false, result:'This is a read-only snapshot: actions and job logs are only available in the live manager.', error:'not available in the snapshot'}), {headers:{'Content-Type':'application/json'}});
  window.fetch = function(u, o){
    u = String(u);
    if (u.startsWith('/api/state')) return of('state.json?t=' + Date.now()).then(r => {
      r.clone().json().then(s => { const b = document.getElementById('snapbanner');
        if (b && s.snapshot_t) b.textContent = 'Read-only snapshot of the run manager, generated ' + new Date(s.snapshot_t*1000).toLocaleString() +
          ' (' + Math.max(0, Math.round((Date.now()/1000 - s.snapshot_t)/60)) + ' min ago). Reload the page for the newest copy; buttons and job logs are disabled.'; }).catch(() => {});
      return r; });
    if (u.startsWith('/api/')) return Promise.resolve(ro());
    return of(u, o);
  };
})();
</script>
"""
BANNER = ('<div id="snapbanner" style="background:#fff3cd;color:#664d03;border-bottom:1px solid #e0c36a;'
          'padding:6px 12px;font:13px system-ui,sans-serif">Read-only snapshot of the run manager.</div>\n')


def ssh(host, remote_cmd, timeout=120):
    """Bytes printed by ``remote_cmd`` on ``host`` (ssh without prompts)."""
    p = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', host, remote_cmd],
                       capture_output=True, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError('ssh %s failed (rc %d): %s' % (host, p.returncode, p.stderr.decode('utf-8', 'replace').strip()[:300]))
    return p.stdout


def curl(host, sock, path, timeout=120):
    """Bytes the manager answers for GET ``path`` (single-quoted for the remote shell)."""
    if "'" in path:
        raise ValueError('quote in path: %r' % path)
    return ssh(host, "curl -sf --unix-socket '%s' 'http://x%s'" % (sock, path), timeout)


def redact(state):
    """The state without what a public page should not carry: the manager's raw log lines, the budgets table (account
    names, tool errors), the per-run job log paths and the user names in ``user@host`` strings. Events and actions are
    cut to the newest ``KEEP_LAST``. Returns a new object."""
    s = json.loads(json.dumps(state))
    s['log'] = []
    s['budgets'] = []
    for r in s.get('runs', []):
        r['events'] = (r.get('events') or [])[-KEEP_LAST:]
        r['actions'] = (r.get('actions') or [])[-KEEP_LAST:]
        for j in (r.get('jobs') or []) + (r.get('active') or []):
            j.pop('log', None)
    return json.loads(USER_AT_HOST.sub('', json.dumps(s)))


def safe_name(name):
    """File name for a run name ('pegasus:Sahyadri_L200N2048/default2048/r2' -> 'pegasus_Sahyadri_L200N2048_default2048_r2')."""
    return re.sub(r'[^A-Za-z0-9._-]+', '_', name).strip('_')


def make_page(html):
    """The manager's page as a static page (see the module docstring)."""
    out = html.replace('<title>Sahyadri runs</title>',
                       '<title>Sahyadri runs (snapshot)</title>\n<meta name="robots" content="noindex,nofollow">', 1)
    if 'name="robots"' not in out:
        raise RuntimeError('the page has no <title>Sahyadri runs</title>: the manager page changed, adapt make_page')
    # the P(k) image comes from the snapshot's plots/ (state.json carries the relative path)
    old = 'src="/api/file?path=${encodeURIComponent(pk.plot)}&t=${Date.now()>>16}"'
    if old not in out:
        raise RuntimeError('the P(k) image tag changed in the manager page, adapt make_page')
    out = out.replace(old, 'src="${h(pk.plot)}"', 1)
    if 'setInterval(load, 15000)' not in out:
        raise RuntimeError('the refresh interval changed in the manager page, adapt make_page')
    out = out.replace('setInterval(load, 15000)', 'setInterval(load, 120000)', 1)
    if '<script>' not in out or '<body' not in out:
        raise RuntimeError('unexpected page layout')
    out = out.replace('<script>', PRELUDE + '<script>', 1)       # before the page's own script
    body = re.search(r'<body[^>]*>', out)
    return out[:body.end()] + '\n' + BANNER + out[body.end():]


def write_atomic(path, data):
    tmp = path + '.tmp%d' % os.getpid()
    with open(tmp, 'wb') as f:
        f.write(data)
    os.replace(tmp, path)


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True, help='directory to write (created)')
    ap.add_argument('--host', default=DEFAULT_HOST)
    ap.add_argument('--sock', default=DEFAULT_SOCK)
    a = ap.parse_args(argv)
    os.makedirs(os.path.join(a.out, 'plots'), exist_ok=True)

    state = json.loads(curl(a.host, a.sock, '/api/state'))
    html = curl(a.host, a.sock, '/').decode('utf-8')
    page = make_page(html)

    wanted, got, missed = set(), [], []
    for r in state.get('runs', []):
        pk = (r.get('verify') or {}).get('pk')
        if not pk or not pk.get('plot'):
            continue
        fn = 'plots/%s.png' % safe_name(r['name'])
        try:
            from urllib.parse import quote
            png = curl(a.host, a.sock, '/api/file?path=' + quote(pk['plot'], safe='/'))
            if not png.startswith(b'\x89PNG'):
                raise RuntimeError('not a PNG')
            write_atomic(os.path.join(a.out, fn), png)
            pk['plot'] = fn
            got.append(fn)
        except Exception as e:  # noqa: BLE001
            pk['plot'] = None                    # no broken image on the page
            missed.append('%s (%s)' % (r['name'], e))
        wanted.add(fn)
    for f in os.listdir(os.path.join(a.out, 'plots')):                 # plots of runs that no longer have one
        if 'plots/' + f not in got and f.endswith('.png'):
            os.remove(os.path.join(a.out, 'plots', f))

    red = redact(state)
    red['snapshot_t'] = time.time()
    red['static'] = True
    write_atomic(os.path.join(a.out, 'state.json'), json.dumps(red, separators=(',', ':')).encode())
    write_atomic(os.path.join(a.out, 'index.html'), page.encode('utf-8'))
    size = os.path.getsize(os.path.join(a.out, 'state.json'))
    print('snapshot of %s written to %s: %d runs, state.json %.0f KB, %d plot(s)%s' % (
        a.host, a.out, len(red.get('runs', [])), size / 1e3, len(got),
        '; no plot for: ' + ', '.join(missed) if missed else ''))
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main(sys.argv[1:]))
    except Exception as e:  # noqa: BLE001
        print('static_snapshot: %s' % e, file=sys.stderr)
        sys.exit(1)
