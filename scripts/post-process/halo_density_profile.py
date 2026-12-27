#!/usr/bin/env python
"""
halo_density_profile.py: individual dark-matter profiles of halos (stage dprof; CDM and SIDM runs).

For every selected halo of a snapshot (host halos with at least --nmin particles in Mvir; --subhalos adds the
subhalos; Mvir is Rockstar's bound virial mass, the one Rvir belongs to), from all particles of the .pkc snapshot:
  centre   Rockstar's centre refined by --recentre shrinking-sphere steps (centre of mass of the particles within
           0.3, then 0.15, ... x Rvir of the current centre, never below 3 softening lengths); offset from Rockstar's
  profile  in nb bins of r / Rvir (first bin: the sphere inside --rmin x Rvir, then log bins from --rmin to --rmax):
           N, density rho (comoving Msun/h per (Mpc/h)^3), M(<r) at the outer bin edges, circular velocity
           Vc = sqrt(G M / r) (physical, km/s), radial and tangential (1D) velocity dispersions sigma_r, sigma_t
           and the anisotropy beta = 1 - sigma_t^2 / sigma_r^2, mean radial velocity (velocities relative to
           Rockstar's halo velocity, with the Hubble flow)
  shape    b/a and c/a of the second-moment tensor of the particles within 0.1, 0.25, 0.5 and 1 x Rvir (spheres,
           not iterated: rounder than iterated ellipsoids)
  r_conv   convergence radius of Power et al. (2003): the smallest bin edge where
           sqrt(200)/8 N(<r)/ln N(<r) (rho_mean(<r) / rho_crit(z))^-1/2 >= 1; inner bins are not resolved
  fits     halos with at least --nfit particles: NFW rho_s / (x (1+x)^2) and cored NFW (Rocha et al. 2013)
           rho_s / ((x + x_c)(1+x)^2), x = r / r_s, fitted to log rho over r_conv <= r <= Rvir (bins with >= 10
           particles, Poisson weights): r_s, r_c, rho_s, chi^2 per degree of freedom of both
  r1       SIDM runs (DM_MODEL=sidm in run.conf): the largest radius with rho sigma_eff <v> t_age >= 1 (on average
           one scatter per particle over the age of the universe); <v> = 4/sqrt(pi) sigma_1D, sigma_eff the
           Maxwellian average of sigma(v) (as pkdgrav3's time step) for velocity-dependent cross-sections
Stacked profiles per host mass bin (--mbins, Mvir): median and 16/84 percentiles of rho / rho_m, median beta.
Twin (SIDM run with a CDM run of the same realisation, run name without the _sidm... suffix: same seed, same
initial conditions): once both have this output, halos are matched (mutual nearest centre within 0.5 Rvir,
|log10 Mvir ratio| < 0.3) and the profile ratios rho_SIDM / rho_CDM and M_SIDM / M_CDM per bin are written.

Inputs: $SAHYADRI_SCRATCH/halos/<stem>/r<real>/out_<snap>.trees and the .pkc snapshot (readers.py layout). Without
the .trees file (an archived run) the halo tables basic and extended are read, Parquet or else FITS (load_halos).
Outputs: <halo dir>/dprof/out_<snap>_dprof.npz (per halo and stacked) and, for SIDM runs with a CDM twin,
out_<snap>_dprof_twin.npz. Existing outputs are skipped (rerun to complete; --overwrite to redo); the twin file
is redone whenever both profiles exist. Particles are read block by block: memory ~ halos x bins plus one chunk.
"""
import argparse
import ctypes
import os
import re
import subprocess
import sys
import time

import numpy as np

G_NEWTON = 4.30091727e-9          # Mpc (km/s)^2 / Msun
RHO_CRIT = 2.77536627e11          # h^2 Msun / Mpc^3 (as pkcreader)
MSUN_MPC3_TO_G_CM3 = 1.98847e33 / (3.0856776e24) ** 3
KM_S_TO_CM_S = 1e5
GYR_S = 3.15576e16
SHAPE_RADII = (0.1, 0.25, 0.5, 1.0)


def lib():
    """dprof_sums.so from $SAHYADRI_LIBDIR, else built next to this file (cc -O3 -fopenmp)."""
    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(here, 'dprof_sums.c')
    for d in (os.environ.get('SAHYADRI_LIBDIR', ''), here):
        f = os.path.join(d, 'dprof_sums.so')
        if d and os.path.isfile(f) and os.path.getmtime(f) >= os.path.getmtime(src):
            break
    else:
        f = os.path.join(here, 'dprof_sums.so')
        subprocess.check_call(['cc', '-O3', '-fopenmp', '-shared', '-fPIC', '-o', f, src])
    L = ctypes.CDLL(f)
    F = np.ctypeslib.ndpointer(np.float32, flags='C_CONTIGUOUS')
    D = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
    I = np.ctypeslib.ndpointer(np.int64, flags='C_CONTIGUOUS')
    cl, ci, cd = ctypes.c_long, ctypes.c_int, ctypes.c_double
    L.centre_sums.restype = ci
    L.centre_sums.argtypes = [cl, F, F, F, cl, D, D, D, D, cd, ci, ci, D, D, D, I]
    L.profile_sums.restype = ci
    L.profile_sums.argtypes = [cl, F, F, F, F, F, F, cl, D, D, D, D, D, D, D, ci, D, ci, D, cd, cd, ci, ci, D, D, I]
    return L


# ---------------------------------------------------------------- cosmology
def e_of_a(a, cosmo):
    """H(a)/H0 for Omega_m, Omega_k, a (w0, wa) dark energy (no radiation)."""
    om, ode, w0, wa = cosmo['Om'], cosmo['Ode'], cosmo['w0'], cosmo['wa']
    ok = 1.0 - om - ode
    de = ode * a ** (-3.0 * (1.0 + w0 + wa)) * np.exp(-3.0 * wa * (1.0 - a))
    return np.sqrt(om / a ** 3 + ok / a ** 2 + de)


def age_gyr(a, cosmo):
    """Cosmic time at scale factor a [Gyr]: int_0^a da / (a H)."""
    from scipy.integrate import quad
    hub = 100.0 * cosmo['h'] / 3.0856776e19      # 1/s
    t = quad(lambda x: 1.0 / (x * e_of_a(x, cosmo)), 1e-8, a, limit=200)[0]
    return t / hub / GYR_S


def mean_sigma_v(sig1d, s0, w):
    """<sigma(v) v> / <v> over the relative speeds of a Maxwellian of 1D dispersion sig1d (km/s): the effective
    cross-section [cm^2/g] (as sidm.h sidmMeanSigmaV); w <= 0: constant s0."""
    sig1d = np.asarray(sig1d, np.float64)
    if not w or w <= 0:
        return np.full_like(sig1d, s0)
    from scipy.special import exp1
    s = np.sqrt(2.0) * np.maximum(sig1d, 1e-30)
    b = w * w / (2.0 * s * s)
    with np.errstate(over='ignore', invalid='ignore'):
        small = b < 50
        H = np.empty_like(b)
        bs = b[small]
        H[small] = (1.0 + bs) * np.exp(bs) * exp1(bs) - 1.0
        ib = 1.0 / b[~small]
        H[~small] = ib * ib * (1.0 - ib * (4.0 - ib * (18.0 - 96.0 * ib)))
        sv = s0 * s * np.sqrt(2.0 / np.pi) * 2.0 * b * b * H
    return sv / (4.0 / np.sqrt(np.pi) * sig1d)


# ---------------------------------------------------------------- particles
def stream(pkc, threads, chunk, with_vel):
    """Yield chunks (x, y, z[, vx, vy, vz]) of float32 positions in [0, L) Mpc/h and velocities km/s. The blocks are
    read with pread, one call per block and ``threads`` at a time: the page faults of the reader's memory map gave
    about 3 MB/s from Lustre over a shared link (pride, 27 Dec 2026)."""
    from concurrent.futures import ThreadPoolExecutor
    from pkcreader import decode_block_full
    jobs = [(f, i) for f in pkc.files for i in range(len(f.counts))]

    def decode(job):
        f, i = job
        h = f.header
        X, V = decode_block_full(h, memoryview(read_block(fds[id(f)], int(f.offsets[i]), int(f.sizes[i]))))[:2]
        x = ((X + 0.5) / h['q'] * h['box_size']).astype(np.float32)
        v = (V * h['vel_step']).astype(np.float32) if with_vel else None
        return x, v

    buf, nb = [], 0
    fds = {id(f): os.open(f.path, os.O_RDONLY) for f in pkc.files}
    try:
        with ThreadPoolExecutor(max(1, threads)) as ex:
            for k in range(0, len(jobs), 4 * max(1, threads)):
                for x, v in ex.map(decode, jobs[k:k + 4 * max(1, threads)]):
                    buf.append((x, v))
                    nb += x.shape[0]
                    if nb >= chunk:
                        yield _cat(buf, with_vel)
                        buf, nb = [], 0
        if buf:
            yield _cat(buf, with_vel)
    finally:
        for fd in fds.values():
            os.close(fd)


def read_block(fd, offset, size):
    """``size`` bytes of the open file ``fd`` from ``offset`` (pread may return fewer: repeated until complete)."""
    out = b''
    while len(out) < size:
        d = os.pread(fd, size - len(out), offset + len(out))
        if not d:
            raise EOFError('file ends at byte %d, block needs %d' % (offset + len(out), offset + size))
        out = out + d if out else d
    return out


def _cat(buf, with_vel):
    X = np.concatenate([b[0] for b in buf])
    out = [np.ascontiguousarray(X[:, i]) for i in range(3)]
    if with_vel:
        V = np.concatenate([b[1] for b in buf])
        out += [np.ascontiguousarray(V[:, i]) for i in range(3)]
    return out


# ---------------------------------------------------------------- profile fits
def fit_profiles(r, rho, n, rv, r_lo):
    """NFW and cored-NFW fits of one halo; r (bin centres), rho, n per bin; returns
    (rs_nfw, rhos_nfw, chi2_nfw, rs_c, rc_c, rhos_c, chi2_c) (nan when not enough bins)."""
    from scipy.optimize import least_squares
    m = (n >= 10) & (r >= r_lo) & (r <= rv) & (rho > 0)
    out = [np.nan] * 7
    if m.sum() < 5:
        return out
    x, y, wt = r[m], np.log(rho[m]), np.sqrt(n[m])

    def nfw(p):
        rs, lrs = np.exp(p[0]), p[1]
        q = x / rs
        return (lrs - np.log(q) - 2 * np.log1p(q) - y) * wt

    def cored(p):
        rs, rc, lrs = np.exp(p[0]), np.exp(p[1]), p[2]
        q = x / rs
        return (lrs - np.log(q + rc / rs) - 2 * np.log1p(q) - y) * wt

    y0 = y[np.argmin(np.abs(x - 0.2 * rv))]
    lo, hi = np.log(0.005 * rv), np.log(2.0 * rv)
    try:
        a = least_squares(nfw, [np.log(0.2 * rv), y0 + np.log(2.0 * 1.44)], bounds=([lo, -np.inf], [hi, np.inf]))
        dof = max(1, m.sum() - 2)
        out[0:3] = [np.exp(a.x[0]), np.exp(a.x[1]), 2 * a.cost / dof]
        b = least_squares(cored, [a.x[0], np.log(0.02 * rv), a.x[1]],
                          bounds=([lo, np.log(1e-4 * rv), -np.inf], [hi, np.log(1.0 * rv), np.inf]))
        dof = max(1, m.sum() - 3)
        out[3:7] = [np.exp(b.x[0]), np.exp(b.x[1]), np.exp(b.x[2]), 2 * b.cost / dof]
    except (ValueError, RuntimeError):
        pass
    return out


# ---------------------------------------------------------------- one snapshot
def model_of(conf_env):
    """(sigma0, w) of the run from run.conf variables (DM_MODEL=sidm), else None."""
    if conf_env.get('DM_MODEL', 'cdm') != 'sidm':
        return None
    return float(conf_env.get('SIDM_SIGMA', 0) or 0), float(conf_env.get('SIDM_W', 0) or 0)


def twin_stem(stem):
    """CDM twin of an SIDM run name (.../default2048_sidm1 -> .../default2048), else None."""
    m = re.match(r'^(.*\d)_sidm[0-9a-z]+$', stem)
    return m.group(1) if m else None


# Columns used here: name, name in the halo tables (compress_halo_outputs.py: Rockstar's names), name in readers.py
# (.trees). Mind the masses: readers.py calls Mvir (bound; Rvir is computed from it) mbnd_vir, and Mvir_all (with
# unbound particles) mvir. Here mvir is Mvir, the mass of all cuts, bins and matches; mvir_all and m200b are saved.
BASIC = [('ID', 'id', 'ID'), ('pid', 'pid', 'pid'), ('mvir', 'Mvir', 'mbnd_vir'), ('mvir_all', 'Mvir_all', 'mvir'),
         ('m200b', 'M200b', 'm200b'), ('rvir', 'Rvir', 'rvir'), ('rs', 'rs', 'rs'), ('x', 'x', 'x'), ('y', 'y', 'y'),
         ('z', 'z', 'z'), ('vx', 'vx', 'vx'), ('vy', 'vy', 'vy'), ('vz', 'vz', 'vz')]
EXTENDED = [('vmax', 'vmax', 'vmax'), ('rs_klypin', 'Rs_Klypin', 'rs_klypin')]


def load_halos(hr):
    """Halos of the snapshot of HaloReader ``hr`` and the kind of file read: (record array, columns of BASIC
    and EXTENDED, 'trees', 'parquet' or 'fits'); (None, None) without any. The tables hold the rows of the .trees
    file in the same order, masses, radii and velocities in single precision."""
    base = hr.halo_path + hr.halocat_stem
    if os.path.isfile(base + '.trees'):
        t = hr.read_this()
        return _record({k: t[c] for k, _, c in BASIC + EXTENDED}), 'trees'
    try:
        files, kind = [hr.parquet_file(k) for k in ('basic', 'extended')], 'parquet'
    except FileNotFoundError:
        d, b = os.path.split(base)
        for sub in ('compressed', ''):
            files, kind = [os.path.join(d, sub, '%s_%s.fits.gz' % (b, k)) for k in ('basic', 'extended')], 'fits'
            if all(os.path.isfile(f) for f in files):
                break
        else:
            return None, None
    cols = {}
    for f, names in zip(files, (BASIC, EXTENDED)):
        if kind == 'parquet':
            import pyarrow.parquet as pq
            t = pq.read_table(f, columns=[c for _, c, _ in names])
            cols.update({k: t[c].to_numpy() for k, c, _ in names})
        else:
            import fitsio
            t = fitsio.read(f, ext=1, columns=[c for _, c, _ in names])
            cols.update({k: t[c] for k, c, _ in names})
    if len({v.size for v in cols.values()}) != 1:
        raise RuntimeError('%s: tables basic and extended differ in length' % base)
    return _record(cols), kind


def _record(cols):
    """Record array of the columns ``cols`` (dict): ID and pid int64, the others float64."""
    return np.rec.fromarrays([np.asarray(v, np.int64 if k in ('ID', 'pid') else np.float64)
                              for k, v in cols.items()], names=list(cols))


def do_snap(snap, a, L):
    from readers import HaloReader
    t0 = time.time()
    hr = HaloReader(sim_stem=a.stem, real=a.real, snap=snap, verbose=False)
    base = hr.halo_path + hr.halocat_stem
    odir = os.path.join(os.path.dirname(base), 'dprof')
    os.makedirs(odir, exist_ok=True)
    out = os.path.join(odir, 'out_%d_dprof.npz' % snap)
    if os.path.isfile(out) and not a.overwrite:
        return '%d: profiles exist; %s' % (snap, do_twin(snap, a, out))
    halos, kind = load_halos(hr)
    if halos is None:
        return '%d: skipped (no .trees, no halo tables)' % snap
    pkc = hr.pkc
    hdr = pkc.files[0].header
    Lbox, mp, z = float(hr.Lbox), float(hr.mpart), float(hr.redshift)
    asc = 1.0 / (1.0 + z)
    cos = dict(Om=float(hr.Om), Ode=float(hr.Olam), h=float(hr.hubble), w0=float(pkc.cosmology.get('w0', -1.0)),
               wa=float(pkc.cosmology.get('wa', 0.0)))
    import json
    info = json.loads(hdr['info']) if isinstance(hdr.get('info'), str) else hdr.get('info', {})
    eps = float(info.get('box', {}).get('softening_kpch', 0.0)) / 1000.0     # comoving Mpc/h
    npv = halos['mvir'] / mp
    sel = npv >= a.nmin
    if not a.subhalos:
        sel &= halos['pid'] == -1
    H = halos[sel]
    nh = H.size
    if nh == 0:
        np.savez(out + '.tmp.npz', snap=snap, nhalo=0)
        os.replace(out + '.tmp.npz', out)
        return '%d: no halos with >= %d particles' % (snap, a.nmin)
    cx = np.ascontiguousarray(np.mod(H['x'], Lbox), np.float64)
    cy = np.ascontiguousarray(np.mod(H['y'], Lbox), np.float64)
    cz = np.ascontiguousarray(np.mod(H['z'], Lbox), np.float64)
    rv = np.ascontiguousarray(H['rvir'] / 1000.0, np.float64)        # kpc/h -> Mpc/h comoving
    c0 = np.stack([cx, cy, cz], 1).copy()
    nc = int(max(1, min(256, Lbox / max(0.5, 2.5 * np.percentile(rv, 99.9)))))
    nread = 0
    # ---- shrinking-sphere centres
    rad = 0.3
    for it in range(a.recentre):
        r = np.ascontiguousarray(np.maximum(rad * rv, 3.0 * eps), np.float64)
        sx, sy, sz = np.zeros(nh), np.zeros(nh), np.zeros(nh)
        cnt = np.zeros(nh, np.int64)
        for x, y, zz in stream(pkc, a.threads, a.chunk, False):
            if L.centre_sums(x.size, x, y, zz, nh, cx, cy, cz, r, Lbox, nc, a.threads, sx, sy, sz, cnt):
                raise MemoryError('centre_sums')
            nread += x.size
        ok = cnt >= 20
        cx = np.ascontiguousarray(np.where(ok, np.mod(cx + sx / np.maximum(cnt, 1), Lbox), cx))
        cy = np.ascontiguousarray(np.where(ok, np.mod(cy + sy / np.maximum(cnt, 1), Lbox), cy))
        cz = np.ascontiguousarray(np.where(ok, np.mod(cz + sz / np.maximum(cnt, 1), Lbox), cz))
        rad *= 0.5
    d = np.stack([cx, cy, cz], 1) - c0
    d -= Lbox * np.round(d / Lbox)
    offset = np.sqrt((d ** 2).sum(1))
    # ---- profile pass
    e = np.concatenate([[0.0], np.logspace(np.log10(a.rmin), np.log10(a.rmax), a.nbins)])
    nb = e.size - 1
    s = np.array(SHAPE_RADII, np.float64)
    hub = 100.0 * e_of_a(asc, cos) * asc                # km/s per comoving Mpc/h
    acc = np.zeros(nh * nb * 4)
    I6 = np.zeros(nh * s.size * 6)
    ni = np.zeros(nh * s.size, np.int64)
    hv = [np.ascontiguousarray(H[k], np.float64) for k in ('vx', 'vy', 'vz')]
    for x, y, zz, vx, vy, vz in stream(pkc, a.threads, a.chunk, True):
        rc = L.profile_sums(x.size, x, y, zz, vx, vy, vz, nh, cx, cy, cz, hv[0], hv[1], hv[2], rv, nb, e, s.size, s,
                            hub, Lbox, nc, a.threads, acc, I6, ni)
        if rc:
            raise MemoryError('profile_sums rc %d' % rc)
        nread += x.size
    acc = acc.reshape(nh, nb, 4)
    N = acc[:, :, 0]
    with np.errstate(invalid='ignore', divide='ignore'):
        vr_m = acc[:, :, 1] / N
        sig_r = np.sqrt(np.maximum(acc[:, :, 2] / N - vr_m ** 2, 0))
        sig_t = np.sqrt(acc[:, :, 3] / (2 * N))
        beta = 1.0 - sig_t ** 2 / sig_r ** 2
        redge = e[None, :] * rv[:, None]                     # (nh, nb+1) comoving Mpc/h
        vol = 4.0 / 3.0 * np.pi * (redge[:, 1:] ** 3 - redge[:, :-1] ** 3)
        rho = N * mp / vol
        Mcum = np.cumsum(N, 1) * mp                         # M(< outer edge of bin k)
        Vc = np.sqrt(G_NEWTON * Mcum / (asc * redge[:, 1:]))
        # Power et al. (2003) convergence radius at the outer bin edges
        Ncum = np.cumsum(N, 1)
        rho_mean_phys = Mcum / (4.0 / 3.0 * np.pi * (asc * redge[:, 1:]) ** 3)   # h^2 Msun / Mpc^3 physical
        rho_c = RHO_CRIT * e_of_a(asc, cos) ** 2
        kappa = np.sqrt(200.0) / 8.0 * Ncum / np.log(np.maximum(Ncum, 2)) / np.sqrt(rho_mean_phys / rho_c)
        good = kappa >= 1.0
        r_conv = np.where(good.any(1), redge[np.arange(nh), 1 + np.argmax(good, 1)], np.nan)
        # shapes
        I6 = I6.reshape(nh, s.size, 6)
        ni = ni.reshape(nh, s.size)
        T = np.zeros((nh, s.size, 3, 3))
        for q, (i, j) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))):
            T[:, :, i, j] = T[:, :, j, i] = I6[:, :, q] / np.maximum(ni, 1)[:, :]
        lam = np.linalg.eigvalsh(T)                         # ascending
        b_to_a = np.where(ni >= 50, np.sqrt(lam[..., 1] / lam[..., 2]), np.nan)
        c_to_a = np.where(ni >= 50, np.sqrt(lam[..., 0] / lam[..., 2]), np.nan)
    rmid = np.sqrt(np.maximum(redge[:, :-1], 1e-3 * redge[:, 1:]) * redge[:, 1:])
    # ---- fits
    fits = np.full((nh, 7), np.nan)
    for h in np.nonzero(npv[sel] >= a.nfit)[0]:
        lo = max(r_conv[h] if np.isfinite(r_conv[h]) else 0.0, 2.8 * eps)
        fits[h] = fit_profiles(rmid[h], rho[h], N[h], rv[h], lo)
    # ---- SIDM: r1
    model = model_of(os.environ)
    r1 = np.full(nh, np.nan)
    t_age = age_gyr(asc, cos)
    if model is not None:
        s0, w = model
        sig1 = np.sqrt((sig_r ** 2 + 2.0 * sig_t ** 2) / 3.0)
        with np.errstate(invalid='ignore'):
            rho_cgs = rho * cos['h'] ** 2 / asc ** 3 * MSUN_MPC3_TO_G_CM3
            rate = rho_cgs * mean_sigma_v(sig1, s0, w) * 4.0 / np.sqrt(np.pi) * sig1 * KM_S_TO_CM_S
            ok = (rate * t_age * GYR_S >= 1.0) & (N >= 10)
        for h in range(nh):
            k = np.nonzero(ok[h])[0]
            if k.size:
                r1[h] = redge[h, k[-1] + 1]
    # ---- stacks per host mass bin
    mb = np.array([float(v) for v in a.mbins.split(',')])
    host = H['pid'] == -1
    rho_m = cos['Om'] * RHO_CRIT
    st_med = np.full((mb.size - 1, nb), np.nan)
    st_lo, st_hi, st_beta = st_med.copy(), st_med.copy(), st_med.copy()
    st_n = np.zeros(mb.size - 1, np.int64)
    for k in range(mb.size - 1):
        m = host & (H['mvir'] >= mb[k]) & (H['mvir'] < mb[k + 1])
        st_n[k] = m.sum()
        if st_n[k] >= 3:
            with np.errstate(invalid='ignore'):
                st_lo[k], st_med[k], st_hi[k] = np.nanpercentile(rho[m] / rho_m, [16, 50, 84], axis=0)
                st_beta[k] = np.nanmedian(beta[m], 0)
    f32 = lambda v: np.asarray(v, np.float32)
    np.savez(out + '.tmp.npz', snap=snap, z=z, a=asc, Lbox=Lbox, mpart=mp, softening=eps, t_age_gyr=t_age,
             model=np.array(model if model is not None else (np.nan, np.nan)), nmin=a.nmin, nhalo=nh,
             edges_rvir=e, shape_radii_rvir=s, id=H['ID'], pid=H['pid'], mvir=H['mvir'], rvir=rv, vmax=H['vmax'],
             mvir_all=H['mvir_all'], m200b=H['m200b'],
             rs_rockstar=H['rs'] / 1000.0, rs_klypin=H['rs_klypin'] / 1000.0,
             centre=np.stack([cx, cy, cz], 1), centre_offset=offset, n=f32(N), rho=f32(rho), mcum=f32(Mcum),
             vc=f32(Vc), sigma_r=f32(sig_r), sigma_t=f32(sig_t), beta=f32(beta), vr_mean=f32(vr_m),
             b_to_a=f32(b_to_a), c_to_a=f32(c_to_a), r_conv=r_conv, r1=r1,
             fit_nfw_rs=fits[:, 0], fit_nfw_rhos=fits[:, 1], fit_nfw_chi2=fits[:, 2], fit_cored_rs=fits[:, 3],
             fit_cored_rc=fits[:, 4], fit_cored_rhos=fits[:, 5], fit_cored_chi2=fits[:, 6],
             stack_mbins=mb, stack_n=st_n, stack_rho_med=st_med, stack_rho_p16=st_lo, stack_rho_p84=st_hi,
             stack_beta_med=st_beta, rho_mean=rho_m)
    os.replace(out + '.tmp.npz', out)
    msg = '%d: %d halos from %s (>= %d particles), %d particles read in %d passes, %.0f s' % (
        snap, nh, kind, a.nmin, nread, a.recentre + 1, time.time() - t0)
    return msg + '; ' + do_twin(snap, a, out)


def do_twin(snap, a, out):
    """Match the halos of an SIDM run with those of its CDM twin and write the profile ratios."""
    ts = twin_stem(a.stem)
    if ts is None:
        return 'no twin (not an SIDM run name)'
    # <halo root>/<stem>/r<R>/dprof/out_<snap>_dprof.npz -> <halo root>/<twin stem>/r<R>/dprof/...
    root = os.path.dirname(out)
    for _ in range(2 + a.stem.count('/') + 1):
        root = os.path.dirname(root)
    tw = os.path.join(a.twin_dir or os.path.join(root, ts, 'r%d' % a.real, 'dprof'), 'out_%d_dprof.npz' % snap)
    if not os.path.isfile(tw):
        return 'twin %s: no profiles yet' % ts
    from scipy.spatial import cKDTree
    S, C = np.load(out), np.load(tw)
    if int(S['nhalo']) == 0 or int(C['nhalo']) == 0:
        return 'twin: no halos'
    Lbox = float(S['Lbox'])
    hs, hc = S['pid'] == -1, C['pid'] == -1
    xs, xc = np.mod(S['centre'], Lbox), np.mod(C['centre'], Lbox)
    ts_, tc_ = cKDTree(xs, boxsize=Lbox), cKDTree(xc, boxsize=Lbox)
    ds, js = tc_.query(xs)             # nearest CDM halo of each SIDM halo
    dc, jc = ts_.query(xc)             # nearest SIDM halo of each CDM halo
    i = np.arange(xs.shape[0])
    ok = hs & hc[js] & (jc[js] == i) & (ds < 0.5 * S['rvir']) & (np.abs(np.log10(S['mvir'] / C['mvir'][js])) < 0.3)
    I, J = i[ok], js[ok]
    with np.errstate(invalid='ignore', divide='ignore'):
        rr = S['rho'][I] / C['rho'][J]
        mr = S['mcum'][I] / C['mcum'][J]
    tmp = os.path.join(os.path.dirname(out), 'out_%d_dprof_twin.tmp.npz' % snap)
    np.savez(tmp, snap=snap, twin_stem=ts, idx_sidm=I, idx_cdm=J, id_sidm=S['id'][I], id_cdm=C['id'][J],
             mvir_sidm=S['mvir'][I], mvir_cdm=C['mvir'][J], vmax_ratio=S['vmax'][I] / C['vmax'][J],
             rho_ratio=rr.astype(np.float32), mcum_ratio=mr.astype(np.float32), edges_rvir=S['edges_rvir'],
             r_conv_cdm=C['r_conv'][J], r_conv_sidm=S['r_conv'][I], rc_sidm=S['fit_cored_rc'][I],
             rc_cdm=C['fit_cored_rc'][J], separation=ds[ok])
    os.replace(tmp, os.path.join(os.path.dirname(out), 'out_%d_dprof_twin.npz' % snap))
    return 'twin %s: %d of %d SIDM hosts matched' % (ts, I.size, int(hs.sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stem')
    ap.add_argument('--real', type=int, default=1)
    ap.add_argument('--snaps', required=True, help='snapshot numbers, e.g. 12,40,99 or 90-99')
    ap.add_argument('--nmin', type=float, default=1000, help='halos with at least this many particles (Mvir)')
    ap.add_argument('--subhalos', action='store_true', help='also subhalos (default: host halos only)')
    ap.add_argument('--rmin', type=float, default=0.005, help='inner log bin edge / Rvir')
    ap.add_argument('--rmax', type=float, default=2.0, help='outer bin edge / Rvir')
    ap.add_argument('--nbins', type=int, default=32, help='log bins between rmin and rmax (plus the inner sphere)')
    ap.add_argument('--recentre', type=int, default=2, help='shrinking-sphere steps (each reads the snapshot once)')
    ap.add_argument('--nfit', type=float, default=3000, help='NFW and cored-NFW fits for halos with this many particles')
    ap.add_argument('--mbins', default='1e11,1e12,1e13,1e14,1e16', help='host mass bin edges (Mvir, Msun/h) of the stacks')
    ap.add_argument('--threads', type=int, default=int(os.environ.get('OMP_NUM_THREADS_DPROF', 8)))
    ap.add_argument('--chunk', type=int, default=1 << 25, help='particles per C call')
    ap.add_argument('--twin-dir', default=None, help='dprof directory of the CDM twin (default: from the run name)')
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args()
    snaps = []
    for part in a.snaps.split(','):
        p, _, q = part.partition('-')
        snaps += list(range(int(p), int(q or p) + 1))
    L = lib()
    rc = 0
    for s in snaps:
        try:
            print('dprof ' + do_snap(s, a, L), flush=True)
        except Exception as ex:  # noqa: BLE001  one snapshot failing does not stop the others; rc says so
            print('dprof %d: FAILED %s: %s' % (s, type(ex).__name__, ex), flush=True)
            rc = 1
    sys.exit(rc)


if __name__ == '__main__':
    main()
