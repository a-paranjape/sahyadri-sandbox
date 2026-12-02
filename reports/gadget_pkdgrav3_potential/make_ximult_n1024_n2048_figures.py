#!/usr/bin/env python3
"""Gravitational-redshift dipole of L = 200 Mpc/h pkdgrav3 boxes at two resolutions, z = 0: Sahyadri_L200N1024 r1 and
Sahyadri_L200N2048 r3, from scripts/post-process/halo_xi_multipoles.py (pawna jobs 2539333 and 2539335, 2 Dec 2026):
--mbins 1e11,5e11,2e12,1e13,5e13,2e14,1e16 --sbins lin:0,100,2 --phi phi_rs,phi_Rvir --pairs all, los z, 200 mu bins,
3^3 jackknife, hosts only (pid = -1).

usage: make_ximult_n1024_n2048_figures.py [--d data/ximult_n1024_n2048] [--figs figs] [--table ximult_n1024_n2048_table.tex]
  data: N1024_r1_out100_ximult.npz, N2048_r3_out100_ximult.npz (copies of the xcorr/out_100_ximult.npz of the runs;
        the N2048 one was written to /user/shadab/ximult_r3/ because r3 is archived read-only)
  figs/ximult_n1024_n2048_s.pdf    dipole grav[phi_rs] - real against s for four mass-bin pairs, both resolutions, with
                                   the mean-shift estimate -(<v_g>_B - <v_g>_A)/(aH) dxi_0/ds (aH = 100 km/s/(Mpc/h) at z = 0)
  figs/ximult_n1024_n2048_avg.pdf  the 10-40 Mpc/h average (inverse-variance weights of the 2 Mpc/h bins, jackknife
                                   errors, bins treated as independent) for each pair, both columns, both resolutions
  ximult_n1024_n2048_table.tex     the same averages, and the mean v_g per mass bin
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = [('N1024_r1', r'$1024^3$ (r1)', '#2a78d6', 'o', -0.12), ('N2048_r3', r'$2048^3$ (r3)', '#eb6834', 's', 0.12)]
PAIRS = [(0, 3), (1, 3), (2, 4), (3, 4)]          # bins: 1e11-5e11, 5e11-2e12, 2e12-1e13, 1e13-5e13, 5e13-2e14, >2e14
MLAB = [r'$10^{11}$–$5\times10^{11}$', r'$5\times10^{11}$–$2\times10^{12}$', r'$2\times10^{12}$–$10^{13}$',
        r'$10^{13}$–$5\times10^{13}$', r'$5\times10^{13}$–$2\times10^{14}$', r'$>2\times10^{14}$']
COLS = [('phi_rs', r'$\phi_{r_s}$'), ('phi_Rvir', r'$\phi_{R_{\rm vir}}$')]
AH = 100.0                                         # a H at z = 0 in km/s/(Mpc/h)


def load(d):
    """dict run -> npz contents plus ``pairs_l`` (pairs as tuples) and ``cols`` (potential columns)."""
    D = {}
    for r, *_ in RUNS:
        X = np.load(os.path.join(d, '%s_out100_ximult.npz' % r))
        D[r] = {k: X[k] for k in X.files}
        D[r]['pairs_l'] = [tuple(int(v) for v in p) for p in X['pairs']]
        D[r]['cols'] = [str(c) for c in X['phi_cols']]
        D[r]['dn'] = [str(c) for c in X['diff_names']]
    return D


def style(ax):
    ax.grid(True, color='#e6e5e0', lw=0.6)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color('#9b9a95')
    ax.tick_params(colors='#52514e', labelsize=8)


def dipole(X, p, col, kd=0):
    """(dipole difference, error) against s: kd 0 grav[col] - real, 1 rsd+grav[col] - rsd"""
    ip = X['pairs_l'].index(p); i1 = list(X['ells']).index(1)
    k = X['dn'].index(('grav[%s] - real', 'rsd+grav[%s] - rsd')[kd] % col)
    return X['dxi_ell'][k, ip, i1], X['dxi_ell_err'][k, ip, i1]


def estimate(X, p, col):
    """mean-shift estimate -(<v_g>_B - <v_g>_A)/(aH) dxi_0^real/ds against s"""
    ip = X['pairs_l'].index(p); kc = X['cols'].index(col)
    xi0 = X['xi_ell_mean'][0, ip, 0]                # space 0 = real
    return -(X['vg_mean'][kc, p[1]] - X['vg_mean'][kc, p[0]]) / AH * np.gradient(xi0, X['s_mid'])


def avg(X, p, col, kd=0, smin=10, smax=40):
    """(mean, error, mean-shift estimate) over smin < s < smax, inverse-variance weights"""
    q = (X['s_mid'] > smin) & (X['s_mid'] < smax)
    y, e = dipole(X, p, col, kd)
    w = 1 / e[q]**2
    return (y[q] * w).sum() / w.sum(), w.sum()**-0.5, (estimate(X, p, col)[q] * w).sum() / w.sum()


def fig_s(D, out):
    """dipole against s, four pairs, phi_rs"""
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.6), sharex=True, constrained_layout=True)
    for ax, p in zip(axs, PAIRS):
        style(ax); ax.axhline(0, color='#9b9a95', lw=0.8)
        for r, lab, c, m, off in RUNS:
            X = D[r]; s = X['s_mid'] + off * 2
            y, e = dipole(X, p, 'phi_rs')
            ax.errorbar(s, y, e, color=c, marker=m, ms=3, lw=0.8, elinewidth=0.8, capsize=1.5, label=lab)
            ax.plot(X['s_mid'], estimate(X, p, 'phi_rs'), color=c, ls=':', lw=1.2)
        ax.set_title('%s  ×  %s' % (MLAB[p[0]], MLAB[p[1]]), fontsize=8)
        ax.set_xlabel(r'$s$ [$h^{-1}$Mpc]', fontsize=9); ax.set_xlim(0, 40)
    axs[0].set_ylabel(r'$\xi_1^{\rm grav}-\xi_1^{\rm real}$ ($\phi_{r_s}$)', fontsize=9)
    axs[0].legend(fontsize=8, frameon=False, title='dotted: mean-shift estimate', title_fontsize=7)
    fig.suptitle(r'Dipole from the gravitational redshift, $L=200\,h^{-1}$Mpc, $z=0$, 2 $h^{-1}$Mpc bins; '
                 r'$M_{\rm vir}$ bins in $h^{-1}M_\odot$', fontsize=10)
    fig.savefig(out); plt.close(fig)


def fig_avg(D, out):
    """10-40 Mpc/h averages"""
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True, constrained_layout=True)
    x = np.arange(len(PAIRS))
    for ax, (col, cl) in zip(axs, COLS):
        style(ax); ax.axhline(0, color='#9b9a95', lw=0.8)
        for r, lab, c, m, off in RUNS:
            v = np.array([avg(D[r], p, col) for p in PAIRS]) * 1e3
            ax.errorbar(x + off, v[:, 0], v[:, 1], color=c, marker=m, ms=5, lw=0, elinewidth=1.2, capsize=2, label=lab)
            ax.plot(x + off, v[:, 2], color=c, ls=':', marker=m, ms=4, mfc='none', lw=1.0)
        ax.set_xticks(x); ax.set_xticklabels(['%d–%d' % p for p in PAIRS], fontsize=8)
        ax.set_xlabel('mass-bin pair (bins 0–5 from $10^{11}$)', fontsize=9); ax.set_title(cl, fontsize=10)
    axs[0].set_ylabel(r'$\langle\xi_1^{\rm grav}-\xi_1^{\rm real}\rangle_{10-40}\ [10^{-3}]$', fontsize=9)
    axs[0].legend(fontsize=8, frameon=False, title='open, dotted: mean-shift estimate', title_fontsize=7)
    fig.savefig(out); plt.close(fig)


def table(D, out):
    """LaTeX table: 10-40 Mpc/h dipole (x 1e-3) and the estimate for each pair, column, run; v_g per bin"""
    L = [r'\begin{tabular}{llrrrr}', r'\hline', r'pair & column & \multicolumn{2}{c}{$1024^3$ r1} & '
         r'\multicolumn{2}{c}{$2048^3$ r3} \\', r' & & measured & estimate & measured & estimate \\', r'\hline']
    for p in PAIRS:
        for col, cl in COLS:
            a, b = (avg(D[r], p, col) for r, *_ in RUNS)
            L.append(r'%d--%d & %s & $%.2f\pm%.2f$ & %.2f & $%.2f\pm%.2f$ & %.2f \\'
                     % (p[0], p[1], cl, a[0] * 1e3, a[1] * 1e3, a[2] * 1e3, b[0] * 1e3, b[1] * 1e3, b[2] * 1e3))
    L += [r'\hline', r'\end{tabular}']
    open(out, 'w').write('\n'.join(L) + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--d', default=os.path.join(HERE, 'data/ximult_n1024_n2048'))
    ap.add_argument('--figs', default=os.path.join(HERE, 'figs'))
    ap.add_argument('--table', default=os.path.join(HERE, 'ximult_n1024_n2048_table.tex'))
    a = ap.parse_args()
    D = load(a.d)
    fig_s(D, os.path.join(a.figs, 'ximult_n1024_n2048_s.pdf'))
    fig_avg(D, os.path.join(a.figs, 'ximult_n1024_n2048_avg.pdf'))
    table(D, a.table)
    for r, *_ in RUNS:
        print(r, 'n_halos', D[r]['n_halos'], 'vg_mean', D[r]['vg_mean'].round(2).tolist())


if __name__ == '__main__':
    main()
