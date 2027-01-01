#!/usr/bin/python3
"""Alerts of the run manager on this Mac: notification and email (Mail app).

Every 30 minutes (launchd) it asks the manager over ssh (``manager.py alerts`` on pawna, read only) for its current
problems: nodes that do not answer (/user stuck), failed or hung jobs, low disk space, the manager itself. A new problem
or one that has cleared gives one notification and one email (all changes of a check in one message). If pawna does not
answer while this Mac is online, that is reported too; if the Mac is offline, nothing is done until the next check.

  mac_alerts.py --install ADDRESS   copy this script to ~/.sahyadri_alerts, write config.json, start the launchd job
  mac_alerts.py --uninstall         stop and remove the launchd job (files in ~/.sahyadri_alerts stay)
  mac_alerts.py --test              send a test notification and email now
  mac_alerts.py --dry-run           print the current alerts; nothing is sent or saved
  mac_alerts.py                     one check (what launchd runs)

It works only while the Mac is awake and someone is logged in. Files: ~/.sahyadri_alerts/{config.json,state.json},
log ~/Library/Logs/sahyadri-alerts.log. Python 3.9 (/usr/bin/python3), standard library only.
"""
import json
import os
import plistlib
import shutil
import socket
import subprocess
import sys
import time

HOME = os.path.expanduser('~/.sahyadri_alerts')
LABEL = 'local.sahyadri-alerts'
PLIST = os.path.expanduser('~/Library/LaunchAgents/%s.plist' % LABEL)
LOG = os.path.expanduser('~/Library/Logs/sahyadri-alerts.log')
DEFAULTS = dict(host='pawna', every_s=1800, to='',
                cmd='python3 /user/shadab/sahyadri_prod/sahyadri-sandbox/tools/sahyadri_manager/manager.py alerts')
MAIL = '''on run argv
  tell application "Mail"
    set m to make new outgoing message with properties {subject:item 2 of argv, content:item 3 of argv, visible:false}
    tell m to make new to recipient at end of to recipients with properties {address:item 1 of argv}
    send m
  end tell
end run'''
NOTE = 'on run argv\ndisplay notification (item 2 of argv) with title (item 1 of argv) sound name "Basso"\nend run'


def read(name, default):
    """JSON file ``name`` of the alert directory, or ``default`` when it is missing or unreadable."""
    try:
        with open(os.path.join(HOME, name)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def write(name, obj):
    """Write ``obj`` as JSON to file ``name`` of the alert directory (atomically, mode 600)."""
    p = os.path.join(HOME, name)
    with open(p + '.tmp', 'w') as f:
        json.dump(obj, f, indent=1)
    os.chmod(p + '.tmp', 0o600)
    os.replace(p + '.tmp', p)


def log(msg):
    """Print with a time stamp (launchd writes it to the log)."""
    print(time.strftime('[%Y-%m-%d %H:%M:%S] ') + msg, flush=True)


def online():
    """True if this Mac reaches the internet."""
    for h in ('www.apple.com', 'www.google.com'):
        try:
            socket.create_connection((h, 443), timeout=8).close()
            return True
        except OSError:
            pass
    return False


def fetch(cfg):
    """Current problems from the manager; None when this Mac is offline (then nothing can be said)."""
    why = 'no answer'
    try:
        r = subprocess.run(['/usr/bin/ssh', '-n', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20', cfg['host'], cfg['cmd']],
                           capture_output=True, text=True, timeout=150)
        for line in r.stdout.splitlines():
            if line.startswith('{'):
                return json.loads(line)['alerts']
        why = 'no answer' if r.returncode == 255 else 'the alert command failed, rc %d' % r.returncode
    except (subprocess.TimeoutExpired, ValueError, KeyError):
        pass
    if not online():
        return None
    return [dict(key='pawna', text='%s cannot be checked from this Mac (%s): down, or not reachable from this network'
                 % (cfg['host'], why), confirm=True)]


def update(st, items, t):
    """Compare the problems found now with the open ones in ``st`` (changed in place); returns (new, cleared) texts.

    A ``confirm`` problem opens at the second check in a row, a ``keep`` one only stays open, and any problem clears
    after two checks without it. While pawna or the manager cannot be read, the other open alerts are left as they are.
    """
    op, pend, new, gone = st.setdefault('open', {}), st.get('pending', []), [], []
    seen = {i['key']: i for i in items}
    for k, i in seen.items():
        if k in op:
            op[k].update(text=i['text'], missed=0)
        elif not i.get('keep') and (not i.get('confirm') or k in pend):
            op[k] = dict(text=i['text'], since=t, missed=0)
            new.append(i['text'])
    st['pending'] = [k for k, i in seen.items() if k not in op and not i.get('keep')]
    blind = 'pawna' in seen or 'manager' in seen
    for k in list(op):
        if k not in seen and not (blind and k not in ('pawna', 'manager')):
            op[k]['missed'] += 1
            if op[k]['missed'] >= 2:
                gone.append('%s (since %s)' % (op[k]['text'], time.strftime('%d %b %H:%M', time.localtime(op[k]['since']))))
                del op[k]
    return new, gone


def message(new, gone, still):
    """(subject, body) of one message."""
    subj = 'Sahyadri: ' + (new[0] + (' (+%d more)' % (len(new) - 1) if len(new) > 1 else '') if new else
                           'cleared: ' + gone[0] + (' (+%d more)' % (len(gone) - 1) if len(gone) > 1 else ''))
    parts = [(h, x) for h, x in (('New problems', new), ('Cleared', gone), ('Still open', still)) if x]
    return subj[:150], '\n\n'.join(h + ':\n' + '\n'.join('- ' + l for l in x) for h, x in parts) + \
        '\n\nChecked %s by mac_alerts.py on this Mac.\n' % time.strftime('%d %b %Y %H:%M')


def osa(script, *args):
    """Run an AppleScript with arguments; returns an error text or None."""
    try:
        r = subprocess.run(['/usr/bin/osascript', '-e', script] + list(args), capture_output=True, text=True, timeout=120)
        return None if r.returncode == 0 else (r.stderr.strip() or 'rc %d' % r.returncode)
    except subprocess.TimeoutExpired:
        return 'no answer in 120 s (waiting for the permission dialog?)'


def deliver(cfg, st):
    """Send the messages waiting in ``st['outbox']``; one that fails stays for the next check."""
    left = []
    for m in st.get('outbox', []):
        if not m.get('noted'):
            e = osa(NOTE, 'Sahyadri run manager', m['subject'].replace('Sahyadri: ', '', 1))
            m['noted'] = True
            if e:
                log('notification failed: ' + e)
        e = osa(MAIL, cfg['to'], m['subject'], m['body']) if cfg['to'] else None
        log(('email failed, tried again at the next check: %s: ' % e if e else 'sent: ') + m['subject'])
        if e:
            left.append(m)
    st['outbox'] = left[-50:]


def check():
    """One check: fetch, compare, send, save."""
    cfg, st = dict(DEFAULTS, **read('config.json', {})), read('state.json', {})
    items = fetch(cfg)
    if items is None:
        log('this Mac is offline: nothing checked')
        return
    new, gone = update(st, items, time.time())
    if new or gone:
        s, b = message(new, gone, [a['text'] for a in st['open'].values() if a['text'] not in new])
        st.setdefault('outbox', []).append(dict(subject=s, body=b))
    st['checked'] = time.time()
    write('state.json', st)      # before sending: a crash while sending repeats a message rather than losing it
    deliver(cfg, st)
    write('state.json', st)
    log('checked: %d open, %d not yet confirmed' % (len(st['open']), len(st['pending'])))


def install(to):
    """Copy the script, write the configuration and (re)start the launchd job."""
    os.makedirs(HOME, mode=0o700, exist_ok=True)
    dst = os.path.join(HOME, 'mac_alerts.py')
    if os.path.realpath(__file__) != os.path.realpath(dst):
        shutil.copyfile(__file__, dst)
    cfg = dict(DEFAULTS, **read('config.json', {}))
    cfg['to'] = to
    write('config.json', cfg)
    with open(PLIST, 'wb') as f:
        plistlib.dump(dict(Label=LABEL, ProgramArguments=['/usr/bin/python3', dst], StartInterval=cfg['every_s'],
                           RunAtLoad=True, StandardOutPath=LOG, StandardErrorPath=LOG), f)
    dom = 'gui/%d' % os.getuid()
    subprocess.run(['/bin/launchctl', 'bootout', dom + '/' + LABEL], capture_output=True)
    time.sleep(1)
    subprocess.run(['/bin/launchctl', 'bootstrap', dom, PLIST], check=True)
    print('installed: %s, every %d s, log %s' % (PLIST, cfg['every_s'], LOG))


def main():
    """Command line (see the module docstring)."""
    a = sys.argv[1:]
    if not a:
        check()
    elif a[0] == '--install' and len(a) == 2 and '@' in a[1]:
        install(a[1])
    elif a == ['--uninstall']:
        subprocess.run(['/bin/launchctl', 'bootout', 'gui/%d/%s' % (os.getuid(), LABEL)])
        if os.path.exists(PLIST):
            os.unlink(PLIST)
    elif a == ['--test']:       # queued, and sent by the launchd job: the macOS permission is asked for that job
        st = read('state.json', {})
        st.setdefault('outbox', []).append(dict(subject='Sahyadri: test message', body='Test of the run manager alerts. '
                                                'Nothing is wrong.\n'))
        write('state.json', st)
        subprocess.run(['/bin/launchctl', 'kickstart', 'gui/%d/%s' % (os.getuid(), LABEL)], check=True)
    elif a == ['--dry-run']:
        print(json.dumps(fetch(dict(DEFAULTS, **read('config.json', {}))), indent=1))
    else:
        sys.exit(__doc__)


if __name__ == '__main__':
    main()
