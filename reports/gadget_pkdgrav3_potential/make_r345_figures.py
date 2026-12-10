#!/usr/bin/env python3
"""Realization-to-realization comparison of the halo potential statistics of three Sahyadri_L200N2048 boxes
(r3, r4, r5: same cosmology and box, L = 200 Mpc/h, 2048^3 particles, different random seeds), z = 0: stacked potential
profile (vprof), halo-halo potential cross-correlation (xcorr), and dipole of the correlation function from the
gravitational redshift (ximult).

usage: make_r345_figures.py [--d data/r345] [--figs figs] [--table r345_table.tex]
  data (pawna:/storage/shadab/sahyadri_sims/halos/Sahyadri_L200N2048/default2048/r<n>/{xcorr,vprof}/, archived):
    r<n>_vprof.npz        out_100_vprof_volume.npz  halo_potential_profile.py, volume weighting, --vgrid 2048,
                          --pkc-subsamples 1,3,5 (9 % of the particles), 36 log bins 0.02-50 Mpc/h, 7 mass bins from 1e10
    r<n>_xcorr_log.npz    out_100_xcorr_log.npz     halo_potential_xcorr.py, log bins 0.2-50 Mpc/h (30), same mass bins
    r<n>_ximult_los-xyz.npz  out_100_ximult_los-xyz.npz  halo_xi_multipoles.py --los x,y,z (dipole = mean of the three; r<n>_ximult.npz: z only), lin:0,100,2, 6 mass bins from 1e11, phi_rs, phi_Rvir
  figs/r345_vprof.pdf   <phi>(r) of four mass bins, three runs (jackknife bands), and each run minus the three-run mean
  figs/r345_xcorr.pdf   sqrt structure function (auto pairs) and mean difference (cross pairs) of phi_Rvir, same layout
  figs/r345_ximult.pdf  10-40 Mpc/h dipole of the three runs for phi_rs and phi_Rvir
  r345_table.tex        scatter of the three runs against the jackknife errors, per statistic; ximult dipole table
The scatter ratio is the standard deviation of the three runs divided by the mean jackknife error of one run, taken
per bin and summarised by the median over the bins (3 runs: the standard deviation has 2 degrees of freedom). The
jackknife error is the within-box error (27 regions); a ratio below 1 means the runs agree better than that error.
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = [('r3', '#2a78d6', 'o'), ('r4', '#eb6834', 's'), ('r5', '#1baf7a', '^')]
MB = [r'$10^{10}$–$10^{11}$', r'$10^{11}$–$5\times10^{11}$', r'$5\times10^{11}$–$2\times10^{12}$',
      r'$2\times10^{12}$–$10^{13}$', r'$10^{13}$–$5\times10^{13}$', r'$5\times10^{13}$–$2\times10^{14}$',
      r'$>2\times10^{14}$']                       # vprof / xcorr mass bins 0-6
XB = [r'$10^{11}$–$5\times10^{11}$', r'$5\times10^{11}$–$2\times10^{12}$', r'$2\times10^{12}$–$10^{13}$',
      r'$10^{13}$–$5\times10^{13}$', r'$5\times10^{13}$–$2\times10^{14}$', r'$>2\times10^{14}$']   # ximult bins 0-5
VBINS = [3, 4, 5, 6]
XAUTO = [(3, 3), (4, 4), (5, 5)]
XCROSS = [(3, 4), (4, 5), (3, 5)]
XPAIRS = [(0, 3), (1, 3), (2, 4), (3, 4)]
AH = 100.0
LAST = {}


def style(ax, logx=True):
    """report axis style"""
    ax.set_facecolor('white')
    ax.grid(True, color='#e6e5e0', lw=0.6)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color('#9b9a95')
    ax.tick_params(colors='#52514e', labelsize=8)
    if logx:
        ax.set_xscale('log')


def ld(d, kind):
    """dict run -> npz contents for the runs whose file exists"""
    D = {}
    for r, *_ in RUNS:
        f = os.path.join(d, '%s_%s.npz' % (r, kind))
        if os.path.isfile(f):
            X = np.load(f, allow_pickle=True)
            D[r] = {k: X[k] for k in X.files}
    return D


def ratio(y, e):
    """median over finite bins of std(runs, ddof=1) / mean(error); y, e shape (runs, ...)"""
    sd = np.nanstd(y, axis=0, ddof=1)
    me = np.nanmean(e, axis=0)
    q = np.isfinite(sd) & np.isfinite(me) & (me > 0)
    return float(np.median(sd[q] / me[q])), int(q.sum())


def fig_vprof(V, out):
    """phi(r) of four mass bins and run minus mean in units of the mean error"""
    runs = [r for r, *_ in RUNS if r in V]
    fig, axs = plt.subplots(2, len(VBINS), figsize=(14, 6.2), sharex=True, constrained_layout=True,
                            gridspec_kw=dict(height_ratios=[2.2, 1]))
    st = {}
    for j, b in enumerate(VBINS):
        a0, a1 = axs[0, j], axs[1, j]
        style(a0); style(a1); a1.axhline(0, color='#9b9a95', lw=0.8)
        r = V[runs[0]]['r_mid']
        Y = np.array([V[k]['stack_mean'][b] for k in runs]); E = np.array([V[k]['stack_err'][b] for k in runs])
        for k, (rn, c, m) in zip(runs, [x for x in RUNS if x[0] in runs]):
            y, e = V[k]['stack_mean'][b], V[k]['stack_err'][b]
            a0.plot(r, y / 1e3, color=c, lw=1.2, label='%s (%d halos)' % (rn, V[k]['n_halos'][b]))
            a0.fill_between(r, (y - e) / 1e3, (y + e) / 1e3, color=c, alpha=0.2, lw=0)
            a1.plot(r, (y - Y.mean(0)) / E.mean(0), color=c, lw=1.0)
        a0.set_title(MB[b], fontsize=9); a1.set_xlabel(r'$r$ [$h^{-1}$Mpc]', fontsize=9)
        st[b] = ratio(Y, E)
        a1.text(0.03, 0.06, 'scatter / error = %.2f' % st[b][0], transform=a1.transAxes, fontsize=8, color='#52514e')
    axs[0, 0].set_ylabel(r'$\langle\phi\rangle(r)$ [$10^3$ km$^2$s$^{-2}$]', fontsize=9)
    axs[1, 0].set_ylabel('(run $-$ mean) / error', fontsize=9)
    axs[0, 0].legend(fontsize=7, frameon=False)
    fig.savefig(out); plt.close(fig)
    LAST['vprof'] = st


def fig_xcorr(X, out):
    """sqrt structure function (auto pairs) and mean difference (cross pairs) for phi_Rvir"""
    runs = [r for r, *_ in RUNS if r in X]
    x0 = X[runs[0]]
    k = list(x0['phi_cols']).index('phi_Rvir')
    pl = [tuple(int(v) for v in p) for p in x0['pairs']]
    fig, axs = plt.subplots(2, 3, figsize=(13, 6.4), constrained_layout=True)
    st = {}
    for row, (pairs, key, ylab) in enumerate([(XAUTO, 'sf', r'$\sqrt{\langle(\phi_i-\phi_j)^2\rangle}$ [km s$^{-1}$]'),
                                              (XCROSS, 'mean_diff', r'$\langle\phi_i-\phi_j\rangle$ [km$^2$s$^{-2}$]')]):
        for j, p in enumerate(pairs):
            ax = axs[row, j]; style(ax); ip = pl.index(p)
            Y = np.array([X[r][key][ip, k] for r in runs]); E = np.array([X[r][key + '_err'][ip, k] for r in runs])
            rr = x0['r_mid']
            for r, (rn, c, m) in zip(runs, [x for x in RUNS if x[0] in runs]):
                y, e = Y[runs.index(r)], E[runs.index(r)]
                if key == 'sf':
                    y, e = np.sqrt(np.clip(y, 0, None)), e / (2 * np.sqrt(np.clip(Y[runs.index(r)], 1e-30, None)))
                ax.errorbar(rr * (1 + 0.012 * (runs.index(r) - 1)), y, e, color=c, marker=m, ms=3, lw=0.8, elinewidth=0.8,
                            capsize=1.2, label=rn)
            ax.set_title('%s × %s' % (MB[p[0]], MB[p[1]]), fontsize=8)
            ax.set_xlabel(r'$r$ [$h^{-1}$Mpc]', fontsize=9)
            if j == 0: ax.set_ylabel(ylab, fontsize=9)
            st[p] = ratio(Y, E)
    axs[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle(r'$\phi_{R_{\rm vir}}$, $L=200\,h^{-1}$Mpc, $2048^3$, $z=0$; $M_{\rm vir}$ bins in $h^{-1}M_\odot$', fontsize=10)
    fig.savefig(out); plt.close(fig)
    LAST['xcorr'] = st


def avg(X, p, col, smin=10, smax=40):
    """inverse-variance 10-40 Mpc/h mean of the grav - real dipole, its error and the mean-shift estimate"""
    ip = [tuple(int(v) for v in q) for q in X['pairs']].index(p)
    cols = [str(c) for c in X['phi_cols']]; dn = [str(c) for c in X['diff_names']]
    i1 = list(X['ells']).index(1)
    kd = dn.index('grav[%s] - real' % col)
    q = (X['s_mid'] > smin) & (X['s_mid'] < smax)
    y, e = X['dxi_ell'][kd, ip, i1], X['dxi_ell_err'][kd, ip, i1]
    kc = cols.index(col)
    est = -(X['vg_mean'][kc, p[1]] - X['vg_mean'][kc, p[0]]) / AH * np.gradient(X['xi_ell_mean'][0, ip, 0], X['s_mid'])
    w = 1 / e[q]**2
    return (y[q] * w).sum() / w.sum(), w.sum()**-0.5, (est[q] * w).sum() / w.sum()


def fig_ximult(M, out, tab):
    """dipole averages per pair and column, three runs; table"""
    runs = [r for r, *_ in RUNS if r in M]
    cols = [('phi_rs', r'$\phi_{r_s}$'), ('phi_Rvir', r'$\phi_{R_{\rm vir}}$')]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True, constrained_layout=True)
    x = np.arange(len(XPAIRS))
    L = [r'\begin{tabular}{llrrrrr}', r'\hline', r'pair & column & r3 & r4 & r5 & mean $\pm$ std & estimate \\', r'\hline']
    rat = []
    for ax, (col, cl) in zip(axs, cols):
        style(ax, False); ax.axhline(0, color='#9b9a95', lw=0.8)
        for i, r in enumerate(runs):
            c, m = [(c, m) for rn, c, m in RUNS if rn == r][0]
            v = np.array([avg(M[r], p, col) for p in XPAIRS]) * 1e3
            ax.errorbar(x + (i - 1) * 0.12, v[:, 0], v[:, 1], color=c, marker=m, ms=5, lw=0, elinewidth=1.2, capsize=2,
                        label=r)
        ax.plot(x, np.array([avg(M[runs[0]], p, col) for p in XPAIRS])[:, 2] * 1e3, color='#52514e', ls='none', marker='_',
                ms=12, label='mean-shift estimate')
        ax.set_xticks(x); ax.set_xticklabels(['%d–%d' % p for p in XPAIRS], fontsize=8)
        ax.set_xlabel('mass-bin pair (bins 0–5 from $10^{11}$)', fontsize=9); ax.set_title(cl, fontsize=10)
    axs[0].set_ylabel(r'$\langle\xi_1^{\rm grav}-\xi_1^{\rm real}\rangle_{10-40}\ [10^{-3}]$', fontsize=9)
    axs[0].legend(fontsize=8, frameon=False)
    fig.savefig(out); plt.close(fig)
    for p in XPAIRS:
        for col, cl in cols:
            v = np.array([avg(M[r], p, col) for r in runs]) * 1e3
            rat.append(np.std(v[:, 0], ddof=1) / v[:, 1].mean())
            L.append(r'%d--%d & %s & %s & $%.2f\pm%.2f$ & %.2f \\' % (
                p[0], p[1], cl, ' & '.join(r'$%.2f\pm%.2f$' % (a, b) for a, b in v[:, :2]), v[:, 0].mean(),
                v[:, 0].std(ddof=1), v[0, 2]))
    L += [r'\hline', r'\end{tabular}']
    open(tab, 'w').write('\n'.join(L) + '\n')
    LAST['ximult'] = (float(np.median(rat)), len(rat))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--d', default=os.path.join(HERE, 'data/r345'))
    ap.add_argument('--figs', default=os.path.join(HERE, 'figs'))
    ap.add_argument('--table', default=os.path.join(HERE, 'r345_table.tex'))
    ap.add_argument('--ximult', default='ximult_los-xyz', help='file kind of the ximult data: ximult (z only) or ximult_los-xyz (mean of x, y, z)')
    a = ap.parse_args()
    V, X, M = ld(a.d, 'vprof'), ld(a.d, 'xcorr_log'), ld(a.d, a.ximult)
    print('runs: vprof', list(V), 'xcorr', list(X), 'ximult', list(M))
    if len(V) >= 2:
        fig_vprof(V, os.path.join(a.figs, 'r345_vprof.pdf'))
    fig_xcorr(X, os.path.join(a.figs, 'r345_xcorr.pdf'))
    fig_ximult(M, os.path.join(a.figs, 'r345_ximult.pdf'), a.table)
    for k, v in LAST.items():
        print(k, v)
    for r in M:
        print(r, 'n_halos ximult', M[r]['n_halos'], 'vg_mean phi_rs', M[r]['vg_mean'][0].round(2).tolist())
    for r in V:
        print(r, 'n_halos vprof', V[r]['n_halos'])


if __name__ == '__main__':
    main()
