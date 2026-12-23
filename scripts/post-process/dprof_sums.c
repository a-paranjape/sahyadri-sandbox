/* dprof_sums.c: per-halo sums for halo_density_profile.py (stage dprof: individual halo density profiles).
 *
 * Both functions take one chunk of particles and add to per-halo sums, so a snapshot is processed block by block
 * (sums over particles are additive). Particles are put in a cell grid (counting sort); each halo visits only the
 * cells its largest radius overlaps. Halos are split over threads (each halo's sums are written by one thread only).
 * Periodic box of side L; positions in [0, L) (any value is wrapped); comoving Mpc/h; velocities km/s (peculiar).
 *
 * centre_sums: for every halo, the sum of the offsets (particle - centre, nearest image) and the count of the
 *   particles within r[h] of the centre (hx, hy, hz): one step of a shrinking-sphere centre.
 * profile_sums: radial profile around the centres, in nb bins whose edges are e[0..nb] x rv[h] (e[0] = 0 makes the
 *   first bin the inner sphere). Per bin k (out[(h*nb + k)*NQ + q]):
 *     q = 0  N               particles
 *     q = 1  sum v_r         v = particle velocity - halo velocity (hv*), plus the Hubble flow hub * r (km/s, r in Mpc/h)
 *     q = 2  sum v_r^2
 *     q = 3  sum v_t^2       |v|^2 - v_r^2 (two tangential components together)
 *   and, for the ns spheres of radius s[j] x rv[h], the second moments of the positions (I[(h*ns + j)*6 + 0..5]:
 *   xx, yy, zz, xy, xz, yz, offsets in Mpc/h) and counts (ni[h*ns + j]) for the shape tensor.
 * Build: cc -O3 -fopenmp -shared -fPIC -o dprof_sums.so dprof_sums.c
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define NQ 4
#define MAXB 128
#define MAXS 8

static inline int cell_of(double v, double inv, int nc)
{
  int c = (int)floor(v * inv);
  c %= nc;
  if (c < 0) c += nc;
  return c;
}

static inline double wrap(double d, double L)
{
  if (d > 0.5 * L) d -= L;
  else if (d < -0.5 * L) d += L;
  return d;
}

typedef struct {
  long int ncell;
  long int *start;
  float *x, *y, *z, *vx, *vy, *vz;
} grid_t;

static void grid_free(grid_t *g)
{
  free(g->start); free(g->x); free(g->y); free(g->z); free(g->vx); free(g->vy); free(g->vz);
  memset(g, 0, sizeof(*g));
}

/* counting sort of the chunk into nc^3 cells; velocities only if vx != NULL. Returns 0 on success. */
static int grid_build(grid_t *g, long int np, const float *x, const float *y, const float *z, const float *vx,
                      const float *vy, const float *vz, double L, int nc)
{
  long int i;
  double inv = nc / L;
  memset(g, 0, sizeof(*g));
  g->ncell = (long int)nc * nc * nc;
  g->start = calloc(g->ncell + 1, sizeof(long int));
  int *cell = malloc(np * sizeof(int));
  long int *fill = NULL;
  g->x = malloc(np * sizeof(float)); g->y = malloc(np * sizeof(float)); g->z = malloc(np * sizeof(float));
  if (vx) { g->vx = malloc(np * sizeof(float)); g->vy = malloc(np * sizeof(float)); g->vz = malloc(np * sizeof(float)); }
  if (!g->start || !cell || !g->x || !g->y || !g->z || (vx && (!g->vx || !g->vy || !g->vz))) goto fail;
  for (i = 0; i < np; i++) {
    int c = (cell_of(x[i], inv, nc) * nc + cell_of(y[i], inv, nc)) * nc + cell_of(z[i], inv, nc);
    cell[i] = c;
    g->start[c + 1]++;
  }
  for (i = 0; i < g->ncell; i++) g->start[i + 1] += g->start[i];
  fill = malloc(g->ncell * sizeof(long int));
  if (!fill) goto fail;
  memcpy(fill, g->start, g->ncell * sizeof(long int));
  for (i = 0; i < np; i++) {
    long int k = fill[cell[i]]++;
    g->x[k] = x[i]; g->y[k] = y[i]; g->z[k] = z[i];
    if (vx) { g->vx[k] = vx[i]; g->vy[k] = vy[i]; g->vz[k] = vz[i]; }
  }
  free(fill);
  free(cell);
  return 0;
fail:
  free(fill);
  free(cell);
  grid_free(g);
  return 1;
}

/* cell range of a sphere of radius R around c along one axis */
static inline void cell_range(double c, double R, double inv, int nc, int *lo, int *nn)
{
  int a = (int)floor((c - R) * inv), b = (int)floor((c + R) * inv);
  *nn = b - a + 1;
  if (*nn > nc) *nn = nc;
  *lo = a;
}

int centre_sums(long int np, const float *x, const float *y, const float *z, long int nh, const double *hx,
                const double *hy, const double *hz, const double *r, double L, int nc, int nthreads, double *sx,
                double *sy, double *sz, long int *cnt)
{
  grid_t g;
  double inv = nc / L;
  if (grid_build(&g, np, x, y, z, NULL, NULL, NULL, L, nc)) return 1;
#ifdef _OPENMP
  if (nthreads > 0) omp_set_num_threads(nthreads);
#endif
#pragma omp parallel for schedule(dynamic, 64)
  for (long int h = 0; h < nh; h++) {
    double R = r[h];
    if (!(R > 0)) continue;
    double R2 = R * R, ax = 0, ay = 0, az = 0, cx = hx[h], cy = hy[h], cz = hz[h];
    long int m = 0;
    int lo[3], nn[3];
    cell_range(cx, R, inv, nc, &lo[0], &nn[0]);
    cell_range(cy, R, inv, nc, &lo[1], &nn[1]);
    cell_range(cz, R, inv, nc, &lo[2], &nn[2]);
    for (int ia = 0; ia < nn[0]; ia++) {
      int gx = ((lo[0] + ia) % nc + nc) % nc;
      for (int ib = 0; ib < nn[1]; ib++) {
        int gy = ((lo[1] + ib) % nc + nc) % nc;
        for (int ic = 0; ic < nn[2]; ic++) {
          int gz = ((lo[2] + ic) % nc + nc) % nc;
          long int c = ((long int)gx * nc + gy) * nc + gz;
          for (long int k = g.start[c]; k < g.start[c + 1]; k++) {
            double dx = wrap(g.x[k] - cx, L), dy = wrap(g.y[k] - cy, L), dz = wrap(g.z[k] - cz, L);
            if (dx * dx + dy * dy + dz * dz <= R2) { ax += dx; ay += dy; az += dz; m++; }
          }
        }
      }
    }
    sx[h] += ax; sy[h] += ay; sz[h] += az; cnt[h] += m;
  }
  grid_free(&g);
  return 0;
}

/* returns 0 on success, 1 (memory) or 2 (nb or ns out of range) */
int profile_sums(long int np, const float *x, const float *y, const float *z, const float *vx, const float *vy,
                 const float *vz, long int nh, const double *hx, const double *hy, const double *hz, const double *hvx,
                 const double *hvy, const double *hvz, const double *rv, int nb, const double *e, int ns,
                 const double *s, double hub, double L, int nc, int nthreads, double *out, double *I, long int *ni)
{
  if (nb < 1 || nb > MAXB || ns < 0 || ns > MAXS) return 2;
  grid_t g;
  double inv = nc / L;
  if (grid_build(&g, np, x, y, z, vx, vy, vz, L, nc)) return 1;
  double emax = e[nb], smax = 0;
  for (int j = 0; j < ns; j++) if (s[j] > smax) smax = s[j];
  if (smax > emax) emax = smax;
#ifdef _OPENMP
  if (nthreads > 0) omp_set_num_threads(nthreads);
#endif
#pragma omp parallel for schedule(dynamic, 64)
  for (long int h = 0; h < nh; h++) {
    double rvh = rv[h];
    if (!(rvh > 0)) continue;
    double R = emax * rvh, R2 = R * R;
    double E2[MAXB + 1], S2[MAXS], acc[MAXB * NQ], ii[MAXS * 6];
    long int nn_s[MAXS];
    for (int k = 0; k <= nb; k++) E2[k] = e[k] * rvh * e[k] * rvh;
    for (int j = 0; j < ns; j++) { S2[j] = s[j] * rvh * s[j] * rvh; nn_s[j] = 0; }
    memset(acc, 0, sizeof(double) * nb * NQ);
    memset(ii, 0, sizeof(double) * ns * 6);
    double cx = hx[h], cy = hy[h], cz = hz[h], ux = hvx[h], uy = hvy[h], uz = hvz[h];
    int lo[3], nn[3];
    cell_range(cx, R, inv, nc, &lo[0], &nn[0]);
    cell_range(cy, R, inv, nc, &lo[1], &nn[1]);
    cell_range(cz, R, inv, nc, &lo[2], &nn[2]);
    for (int ia = 0; ia < nn[0]; ia++) {
      int gx = ((lo[0] + ia) % nc + nc) % nc;
      for (int ib = 0; ib < nn[1]; ib++) {
        int gy = ((lo[1] + ib) % nc + nc) % nc;
        for (int ic = 0; ic < nn[2]; ic++) {
          int gz = ((lo[2] + ic) % nc + nc) % nc;
          long int c = ((long int)gx * nc + gy) * nc + gz;
          for (long int k = g.start[c]; k < g.start[c + 1]; k++) {
            double dx = wrap(g.x[k] - cx, L), dy = wrap(g.y[k] - cy, L), dz = wrap(g.z[k] - cz, L);
            double d2 = dx * dx + dy * dy + dz * dz;
            if (d2 > R2) continue;
            for (int j = 0; j < ns; j++)
              if (d2 <= S2[j]) {
                double *q = ii + j * 6;
                q[0] += dx * dx; q[1] += dy * dy; q[2] += dz * dz; q[3] += dx * dy; q[4] += dx * dz; q[5] += dy * dz;
                nn_s[j]++;
              }
            if (d2 < E2[0] || d2 >= E2[nb]) continue;
            int b = 0;   /* bins are few: binary search */
            int lo_b = 0, hi_b = nb;
            while (hi_b - lo_b > 1) { int mid = (lo_b + hi_b) / 2; if (d2 >= E2[mid]) lo_b = mid; else hi_b = mid; }
            b = lo_b;
            double r = sqrt(d2);
            double wx = g.vx[k] - ux, wy = g.vy[k] - uy, wz = g.vz[k] - uz;
            double vr = r > 0 ? (wx * dx + wy * dy + wz * dz) / r : 0.0;
            double v2 = wx * wx + wy * wy + wz * wz;
            vr += hub * r;
            v2 += (hub * r) * (hub * r) + 2.0 * hub * (wx * dx + wy * dy + wz * dz);   /* |w + hub r_vec|^2 */
            double *a = acc + b * NQ;
            a[0] += 1.0; a[1] += vr; a[2] += vr * vr; a[3] += v2 - vr * vr;
          }
        }
      }
    }
    for (int k = 0; k < nb * NQ; k++) out[h * nb * NQ + k] += acc[k];
    for (int j = 0; j < ns; j++) {
      for (int q = 0; q < 6; q++) I[(h * ns + j) * 6 + q] += ii[j * 6 + q];
      ni[h * ns + j] += nn_s[j];
    }
  }
  grid_free(&g);
  return 0;
}
