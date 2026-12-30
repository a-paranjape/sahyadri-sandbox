#!/usr/bin/env python3
"""Initial power spectrum of a run whose amplitude is matched to CLASS at a later redshift (back-scaling).

pkdgrav3 has no radiation in its background, so ICs taken from CLASS at z_start grow slightly too much (about 1 % in
amplitude from z = 49 and 2 % from z = 99 by z = 4). This writes P(k, z_start) = P_CLASS(k, z_match) x
[D(z_start) / D(z_match)]^2, D the growth without radiation (class_pk.growth, as pkdgrav3), so that the linear P(k)
of the simulation equals CLASS at z_match. Use the file as PK_FILE of a cosmology with Z_START and PK_MATCH_Z.

usage: make_backscaled_pk.py <cosmology, e.g. default> --z-start 99 --z-match 10 --out cosmologies/<name>_pk_z99.dat
The k values are those of the cosmology's own table. CLASS at that table's redshift is compared with it (must agree
within 1 %) before anything is written.
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from class_pk import growth  # noqa: E402
from setup_production import dark_energy, read_cosmo  # noqa: E402


def main():
    """Command line, see the module docstring."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cosmo')
    ap.add_argument('--z-start', type=float, required=True)
    ap.add_argument('--z-match', type=float, required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    from classy import Class
    c = read_cosmo(a.cosmo)
    h, Om, Ok, z0 = float(c['HUBBLE']), float(c['OMEGA_M']), float(c.get('OMEGA_K', 0)), float(c['Z_START'])
    w0, wa = dark_energy(c)
    k, P0 = np.loadtxt(c['PK_FILE'], comments='#', unpack=True)
    par = {'output': 'mPk', 'H0': 100 * h, 'Omega_b': float(c['OMEGA_B']), 'Omega_m': Om, 'Omega_k': Ok, 'k_pivot': 0.05,
           'A_s': float(c['AS']), 'n_s': float(c['NS']), 'P_k_max_h/Mpc': 1.05 * k[-1],
           'z_max_pk': max(a.z_start, a.z_match, z0) + 0.5}
    if (w0, wa) != (-1.0, 0.0):
        par.update({'Omega_Lambda': 0.0, 'w0_fld': w0, 'wa_fld': wa})
    M = Class()
    M.set(par)
    M.compute()

    def pk(z):
        """CLASS linear P(k) at redshift z on the table's k [(Mpc/h)^3]; k below CLASS's range: P ~ k^ns."""
        kmin = 1.0001 * M.pars.get('k_min', 0) if hasattr(M, 'pars') else 0
        kk = np.maximum(k, max(kmin, 2e-5))
        return np.array([M.pk_lin(x * h, z) for x in kk]) * h**3 * (k / kk)**float(c['NS'])
    sel = k > 1e-3
    dev = np.max(np.abs(pk(z0)[sel] / P0[sel] - 1))
    print('CLASS at z = %g against %s: max deviation %.3f %% (k > 1e-3 h/Mpc)' % (z0, os.path.basename(c['PK_FILE']), 100 * dev))
    if dev > 0.01:
        sys.exit('CLASS does not reproduce the table of %s: nothing written' % a.cosmo)
    D = growth([1 / (1 + a.z_start), 1 / (1 + a.z_match)], Om, Ok, w0, wa)
    P = pk(a.z_match) * (D[0] / D[1])**2
    r = P / pk(a.z_start)
    print('P / P_CLASS(z = %g): ' % a.z_start + ', '.join('%.4f at k = %.3g' % (r[np.argmin(abs(k - q))], q)
                                                          for q in (0.01, 0.1, 1, 10, 100, 1000)))
    with open(a.out, 'w') as f:
        f.write('# Linear matter P(k) at z = %g: CLASS at z = %g x [D(%g)/D(%g)]^2 = %.8e (growth without radiation, as pkdgrav3)\n'
                '# cosmology %s; k [h/Mpc], P [(Mpc/h)^3]; written by make_backscaled_pk.py\n'
                % (a.z_start, a.z_match, a.z_start, a.z_match, (D[0] / D[1])**2, a.cosmo))
        for x, y in zip(k, P):
            f.write('%22.12e %22.12e\n' % (x, y))
    print('wrote %s' % a.out)


if __name__ == '__main__':
    main()
