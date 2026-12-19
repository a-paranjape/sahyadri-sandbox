#!/usr/bin/env python3
"""Check (or refresh) the copy of pkcreader.py that the website serves.

The master copy is scripts/post-process/pkcreader.py. The website keeps a copy in sahyadri_webpage/resources/
(branch sahyadri_webpage). This compares them by SHA-256 and exits 1 if they differ.

  python3 scripts/web_release/check_site_copies.py --web /path/to/sahyadri-sandbox-web/sahyadri_webpage
  ... --sync     copy the master over the website copy (then commit it on the web branch and deploy)

resources/reading_pkc.md is NOT compared: the website note is a user-facing rewrite of docs/reading_pkc.md
(setup via the site, example file, test snapshot), so the two differ on purpose. Keep their facts in step by hand.
"""
import argparse
import hashlib
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MASTER = os.path.normpath(os.path.join(HERE, '..', 'post-process', 'pkcreader.py'))


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--web', required=True, help='the sahyadri_webpage folder of a checkout of the web branch')
    ap.add_argument('--sync', action='store_true', help='copy the master pkcreader.py over the website copy')
    a = ap.parse_args()
    site = os.path.join(a.web, 'resources', 'pkcreader.py')
    if not os.path.exists(site):
        print('missing:', site)
        return 1
    same = sha(MASTER) == sha(site)
    print('pkcreader.py: %s' % ('same' if same else 'DIFFERENT'))
    if not same and a.sync:
        shutil.copyfile(MASTER, site)
        print('copied master ->', site, '(commit on the web branch, then deploy resources/pkcreader.py)')
        return 0
    return 0 if same else 1


if __name__ == '__main__':
    sys.exit(main())
