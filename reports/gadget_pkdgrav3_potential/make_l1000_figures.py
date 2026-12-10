#!/usr/bin/env python3
"""Sahyadri_L1000N2048 r1 (L = 1000 Mpc/h, 2048^3 particles, z = 0) against the three L = 200 Mpc/h realizations
r3, r4, r5 (data/r345, make_r345_figures.py): stacked potential profile (vprof), halo-halo potential cross-correlation
(xcorr) and the dipole of the correlation function from the gravitational redshift (ximult).

usage: make_l1000_figures.py [--d data/l1000] [--d200 data/r345] [--figs figs] [--table l1000_table.tex]
  data (pawna:/storage/shadab/sahyadri_sims/halos/Sahyadri_L1000N2048/default2048/r1/{xcorr,vprof}/, archived 9 Dec 2026):
    r1_vprof.npz        out_100_vprof_volume.npz  halo_potential_profile.py, volume weighting, --vgrid 2048 (cell 0.49 Mpc/h),
                        --pkc-subsamples 1,3,5, 25 log bins 0.2-50 Mpc/h, jackknife 3^3
    r1_xcorr_log.npz    out_100_xcorr_log.npz     halo_potential_xcorr.py, log bins 0.2-50 Mpc/h (30), 3^3 jackknife
    r1_ximult_los-xyz.npz out_100_ximult_los-xyz.npz halo_xi_multipoles.py --los x,y,z (mean of the three; r1_ximult.npz is z only), lin:0,100,2, phi_rs, phi_Rvir
  Mass bins (Msun/h, Mvir) of L1000: 1e12, 2e12, 1e13, 5e13, 2e14, 1e16 (bins 0-4); the bins above 2e12 are the physical
  bins of L200 (bins 3-6 of vprof/xcorr, 2-5 of ximult there): L1000 bin k = L200 bin k + 2 (vprof, xcorr), k + 1 (ximult).
  figs/l1000_vprof.pdf   <phi>(r) of the four common mass bins: L1000 (jackknife band) and the three L200 runs, and
                         L1000 minus the L200 mean (interpolated in log r) over the L1000 jackknife error
  figs/l1000_xcorr.pdf   sqrt structure function (auto pairs) and mean difference (cross pairs) of phi_Rvir, same layout
  figs/l1000_ximult_s.pdf   dipole against s, four pairs, phi_rs, with the mean-shift estimate
  figs/l1000_ximult_avg.pdf 10-40 Mpc/h averages for all ten pairs, both columns, with the estimate
  l1000_table.tex        the same averages and the mean v_g of the five bins (L1000 and L200 mean)
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
L200 = [('r3', '#7da7d9'), ('r4', '#f0a27f'), ('r5', '#7ccaa8')]
C1000 = '#222222'
MB = [r'$10^{12}$–$2\times10^{12}$', r'$2\times10^{12}$–$10^{13}$', r'$10^{13}$–$5\times10^{13}$',
      r'$5\times10^{13}$–$2\times10^{14}$', r'$>2\times10^{14}$']          # L1000 bins 0-4
AH = 100.0
COLS = [('phi_rs', r'$\phi_{r_s}$'), ('phi_Rvir', r'$\phi_{R_{\rm vir}}$')]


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


def ld(path):
    """npz contents as a dict, None if the file does not exist"""
    if not os.path.isfile(path):
        return None
    X = np.load(path, allow_pickle=True)
    return {k: X[k] for k in X.files}


def pairs_of(X):
    """pairs of an xcorr/ximult file as tuples"""
    return [tuple(int(v) for v in p) for p in X['pairs']]


def fig_vprof(V, V2, out):
    """phi(r), four common bins, L1000 against the three L200 runs, and the difference in L1000 errors"""
    fig, axs = plt.subplots(2, 4, figsize=(14, 6.2), sharex=True, constrained_layout=True,
                            gridspec_kw=dict(height_ratios=[2.2, 1]))
    st = []
    for j in range(4):
        b2, b1 = j + 3, j + 1
        a0, a1 = axs[0, j], axs[1, j]
        style(a0); style(a1); a1.axhline(0, color='#9b9a95', lw=0.8)
        for (rn, c), X in zip(L200, V2):
            a0.plot(X['r_mid'], X['stack_mean'][b2] / 1e3, color=c, lw=1.0, label=rn + ' (L200)')
        r, y, e = V['r_mid'], V['stack_mean'][b1], V['stack_err'][b1]
        a0.plot(r, y / 1e3, color=C1000, lw=1.4, label='L1000 r1 (%d halos)' % V['n_halos'][b1])
        a0.fill_between(r, (y - e) / 1e3, (y + e) / 1e3, color=C1000, alpha=0.18, lw=0)
        ref = np.mean([np.interp(np.log(r), np.log(X['r_mid']), X['stack_mean'][b2]) for X in V2], axis=0)
        d = (y - ref) / e
        a1.plot(r, d, color=C1000, lw=1.2)
        a0.set_title(MB[b1], fontsize=9); a1.set_xlabel(r'$r$ [$h^{-1}$Mpc]', fontsize=9)
        q = r > 1.0
        st.append((float(np.median(d[q])), float(np.median((y - ref)[q]))))
        a1.text(0.03, 0.06, 'median %.2f error (r>1)' % st[-1][0], transform=a1.transAxes, fontsize=8, color='#52514e')
    axs[0, 0].set_ylabel(r'$\langle\phi\rangle(r)$ [$10^3$ km$^2$s$^{-2}$]', fontsize=9)
    axs[1, 0].set_ylabel('(L1000 $-$ L200 mean) / L1000 error', fontsize=9)
    axs[0, 0].legend(fontsize=7, frameon=False)
    fig.savefig(out); plt.close(fig)
    return st


def fig_xcorr(X, X2, out):
    """structure function of auto pairs and mean difference of cross pairs, phi_Rvir"""
    k = list(X['phi_cols']).index('phi_Rvir')
    p1, p2 = pairs_of(X), pairs_of(X2[0])
    rows = [([(1, 1), (2, 2), (3, 3)], 'sf', r'$\sqrt{\langle(\phi_i-\phi_j)^2\rangle}$ [km s$^{-1}$]'),
            ([(1, 2), (2, 3), (1, 3)], 'mean_diff', r'$\langle\phi_i-\phi_j\rangle$ [km$^2$s$^{-2}$]')]
    fig, axs = plt.subplots(2, 3, figsize=(13, 6.4), constrained_layout=True)
    st = {}
    for row, (pairs, key, ylab) in enumerate(rows):
        for j, p in enumerate(pairs):
            ax = axs[row, j]; style(ax)
            q2 = (p[0] + 2, p[1] + 2)
            ip, ip2 = p1.index(p), p2.index(q2)
            f = (lambda v: np.sqrt(np.clip(v, 0, None))) if key == 'sf' else (lambda v: v)
            for (rn, c), Y in zip(L200, X2):
                ax.plot(Y['r_mid'], f(Y[key][ip2, k]), color=c, lw=1.0, label=rn + ' (L200)')
            y, e = X[key][ip, k], X[key + '_err'][ip, k]
            if key == 'sf':
                e = e / (2 * np.sqrt(np.clip(y, 1e-30, None)))
            ax.errorbar(X['r_mid'], f(y), e, color=C1000, marker='o', ms=3, lw=1.0, elinewidth=0.8, capsize=1.2,
                        label='L1000 r1')
            ax.set_title('%s × %s' % (MB[p[0]], MB[p[1]]), fontsize=8)
            ax.set_xlabel(r'$r$ [$h^{-1}$Mpc]', fontsize=9)
            if j == 0:
                ax.set_ylabel(ylab, fontsize=9)
            r = X['r_mid']; ok = np.isfinite(f(y)) & (X['npair'][ip] > 0)
            ref = np.mean([np.interp(np.log(r), np.log(Y['r_mid']), f(Y[key][ip2, k])) for Y in X2], axis=0)
            q = ok & (r > 3) & (r < 40)
            st[p] = float(np.median(f(y)[q] / ref[q])) if q.any() else float('nan')
    axs[0, 0].legend(fontsize=7, frameon=False)
    fig.suptitle(r'$\phi_{R_{\rm vir}}$, $2048^3$, $z=0$: $L=1000\,h^{-1}$Mpc against $L=200$; $M_{\rm vir}$ bins in $h^{-1}M_\odot$',
                 fontsize=10)
    fig.savefig(out); plt.close(fig)
    return st


def dip(X, p, col, kd=0):
    """(dipole difference, error) against s"""
    ip = pairs_of(X).index(p); i1 = list(X['ells']).index(1)
    k = [str(c) for c in X['diff_names']].index(('grav[%s] - real', 'rsd+grav[%s] - rsd')[kd] % col)
    return X['dxi_ell'][k, ip, i1], X['dxi_ell_err'][k, ip, i1]


def est(X, p, col):
    """mean-shift estimate -(<v_g>_B - <v_g>_A)/(aH) dxi_0/ds"""
    ip = pairs_of(X).index(p); kc = [str(c) for c in X['phi_cols']].index(col)
    return -(X['vg_mean'][kc, p[1]] - X['vg_mean'][kc, p[0]]) / AH * np.gradient(X['xi_ell_mean'][0, ip, 0], X['s_mid'])


def avg(X, p, col, smin=10, smax=40):
    """10-40 Mpc/h inverse-variance mean of the dipole, its error, the estimate"""
    q = (X['s_mid'] > smin) & (X['s_mid'] < smax)
    y, e = dip(X, p, col)
    w = 1 / e[q]**2
    return (y[q] * w).sum() / w.sum(), w.sum()**-0.5, (est(X, p, col)[q] * w).sum() / w.sum()


def fig_ximult_s(M, out):
    """dipole against s for four pairs, phi_rs"""
    pairs = [(0, 2), (0, 3), (1, 3), (2, 3)]
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.6), sharex=True, constrained_layout=True)
    for ax, p in zip(axs, pairs):
        style(ax, False); ax.axhline(0, color='#9b9a95', lw=0.8)
        y, e = dip(M, p, 'phi_rs')
        ax.errorbar(M['s_mid'], y, e, color=C1000, marker='o', ms=3, lw=0.8, elinewidth=0.8, capsize=1.5, label='L1000 r1')
        ax.plot(M['s_mid'], est(M, p, 'phi_rs'), color='#d04a1e', ls=':', lw=1.4, label='mean-shift estimate')
        ax.set_title('%s  ×  %s' % (MB[p[0]], MB[p[1]]), fontsize=8)
        ax.set_xlabel(r'$s$ [$h^{-1}$Mpc]', fontsize=9); ax.set_xlim(0, 40)
    axs[0].set_ylabel(r'$\xi_1^{\rm grav}-\xi_1^{\rm real}$ ($\phi_{r_s}$)', fontsize=9)
    axs[0].legend(fontsize=8, frameon=False)
    fig.savefig(out); plt.close(fig)


def fig_ximult_avg(M, out, tab, M2):
    """10-40 Mpc/h averages of all ten pairs, both columns; table"""
    pairs = [(a, b) for a in range(5) for b in range(a + 1, 5)]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True, constrained_layout=True)
    x = np.arange(len(pairs))
    L = [r'\begin{tabular}{llrrr}', r'\hline', r'pair & column & measured & estimate & (meas. $-$ est.) / error \\', r'\hline']
    pulls = {}
    for ax, (col, cl) in zip(axs, COLS):
        style(ax, False); ax.axhline(0, color='#9b9a95', lw=0.8)
        v = np.array([avg(M, p, col) for p in pairs]) * 1e3
        ax.errorbar(x, v[:, 0], v[:, 1], color=C1000, marker='o', ms=5, lw=0, elinewidth=1.2, capsize=2, label='L1000 r1')
        ax.plot(x, v[:, 2], color='#d04a1e', ls='none', marker='_', ms=14, label='mean-shift estimate')
        ax.set_xticks(x); ax.set_xticklabels(['%d–%d' % p for p in pairs], fontsize=8)
        ax.set_xlabel('mass-bin pair (bins 0–4 from $10^{12}$)', fontsize=9); ax.set_title(cl, fontsize=10)
        pulls[col] = (v[:, 0] - v[:, 2]) / v[:, 1]
    axs[0].set_ylabel(r'$\langle\xi_1^{\rm grav}-\xi_1^{\rm real}\rangle_{10-40}\ [10^{-3}]$', fontsize=9)
    axs[0].legend(fontsize=8, frameon=False)
    fig.savefig(out); plt.close(fig)
    for i, p in enumerate(pairs):
        for col, cl in COLS:
            m, e, s = np.array(avg(M, p, col)) * 1e3
            L.append(r'%d--%d & %s & $%.3f\pm%.3f$ & %.3f & %.1f \\' % (p[0], p[1], cl, m, e, s, pulls[col][i]))
    L += [r'\hline', r'\end{tabular}']
    open(tab, 'w').write('\n'.join(L) + '\n')
    return pulls, pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--d', default=os.path.join(HERE, 'data/l1000'))
    ap.add_argument('--d200', default=os.path.join(HERE, 'data/r345'))
    ap.add_argument('--figs', default=os.path.join(HERE, 'figs'))
    ap.add_argument('--table', default=os.path.join(HERE, 'l1000_table.tex'))
    ap.add_argument('--ximult', default='ximult_los-xyz', help='ximult file kind: ximult (z only) or ximult_los-xyz (mean of x, y, z)')
    a = ap.parse_args()
    X, M, V = (ld(os.path.join(a.d, 'r1_%s.npz' % n)) for n in ('xcorr_log', a.ximult, 'vprof'))
    X2 = [ld(os.path.join(a.d200, '%s_xcorr_log.npz' % r)) for r, _ in L200]
    M2 = [ld(os.path.join(a.d200, '%s_%s.npz' % (r, a.ximult))) for r, _ in L200]
    V2 = [ld(os.path.join(a.d200, '%s_vprof.npz' % r)) for r, _ in L200]
    print('n_halos L1000', X['n_halos'].tolist())
    sf = fig_xcorr(X, X2, os.path.join(a.figs, 'l1000_xcorr.pdf'))
    print('xcorr L1000 / L200 mean, 3<r<40, median:', {k: round(v, 3) for k, v in sf.items()})
    fig_ximult_s(M, os.path.join(a.figs, 'l1000_ximult_s.pdf'))
    pulls, pairs = fig_ximult_avg(M, os.path.join(a.figs, 'l1000_ximult_avg.pdf'), a.table, M2)
    for col, v in pulls.items():
        print('ximult', col, 'pull (meas-est)/err:', dict(zip(['%d-%d' % p for p in pairs], v.round(1))), 'rms', float(np.sqrt(np.mean(v**2))).__round__(2))
    print('vg_mean phi_rs L1000', M['vg_mean'][0].round(2).tolist(), 'L200 mean (bins 2-5)',
          np.mean([m['vg_mean'][0][2:] for m in M2], axis=0).round(2).tolist())
    print('vg_mean phi_Rvir L1000', M['vg_mean'][1].round(2).tolist(), 'L200 mean',
          np.mean([m['vg_mean'][1][2:] for m in M2], axis=0).round(2).tolist())
    if V is not None:
        st = fig_vprof(V, V2, os.path.join(a.figs, 'l1000_vprof.pdf'))
        print('vprof median (L1000-L200 mean)/err, r>1, and absolute [km2/s2]:', [(round(a_, 2), round(b_)) for a_, b_ in st])
    else:
        print('no vprof file yet')


if __name__ == '__main__':
    main()
