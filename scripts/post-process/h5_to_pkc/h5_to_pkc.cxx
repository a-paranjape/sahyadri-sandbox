// h5_to_pkc: one snapshot of the old Sahyadri compressed HDF5 format (Nbody_Compression.py: comp_snapshot_<NNN>_
// subsample<p>_{ids,positions,velocities}.h5, Gadget-4 runs) -> snapcomp .pkc files, streaming, with the ID-hash
// subsamples of the pkdgrav3 runs. Uses the snapcomp library of pkdgrav3 (io/snapcomp).
//
// usage: h5_to_pkc --dir <r1/compressed> --snap N --out <prefix> [--keep 1,3,5] --a A --z Z --om OM --ol OL --h H
//                  [--ob OB] [--info file] [--dx kpc/h] [--threads T] [--planes W]
// writes <prefix>.s<PP>.0.pkc for the subsamples in --keep (default all); files appear under these names only after
// all checks have passed (written as *.part).
//
// Conversions
//   ids        Gadget-4 (NGENIC) id = 1 + (ix N + iy) N + iz  ->  pkdgrav3 lattice index (iz N + iy) N + ix, so a
//              lattice site is in the same subsample in every run and snapshot (splitmix64 of the ID, seed 0)
//   positions  stored as k steps of L/(255 Ngrid) -> floor on the usual pkc grid (choose_grid with --dx), in integers
//   velocities stored as Gadget v/sqrt(a) in steps of vmax/2047 -> the same integers with step sqrt(a) vmax/2047:
//              peculiar km/s, exact
// Checks (exit 1 on failure): counts of every file, every ID in range and exactly once over the whole snapshot (also
// for particles that are not written), and the output read back: particle counts, subsample of every ID, and an order-
// independent 64-bit checksum of (id, x, v) of all particles against the input.
// Memory: about 4 GB + 55 B x particles in W planes of the Ngrid cells (W = 8 of 400: 9-13 GB for 2048^3).
#include "snapcomp.h"

#include <hdf5.h>
#include <zlib.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace snapcomp;
using std::string;
using std::vector;

static const vector<int> SOURCES = {1, 3, 5, 9, 10, 12, 15, 20, 25};
static void check(bool ok, const string& what) {
    if (!ok) throw std::runtime_error(what);
}
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// run f(i) for i in [0, n) on T threads (dynamic); the first exception is rethrown
static void parallel(int T, size_t n, const std::function<void(size_t, int)>& f) {
    std::atomic<size_t> next{0};
    std::exception_ptr err;
    std::mutex m;
    vector<std::thread> th;
    for (int t = 0; t < T; ++t)
        th.emplace_back([&, t] {
            try {
                for (size_t i; (i = next.fetch_add(1)) < n;) f(i, t);
            }
            catch (...) {
                std::lock_guard<std::mutex> l(m);
                if (!err) err = std::current_exception();
                next = n;
            }
        });
    for (auto& x : th) x.join();
    if (err) std::rethrow_exception(err);
}

/// A chunked, gzip-only dataset (n) or (n, 3), read directly from the file (pread + inflate, any number of threads).
struct Dataset {
    string path;
    hid_t file = -1, d = -1;
    int fd = -1;
    hsize_t dims[2] = {0, 1}, chunk[2] = {0, 1};
    int rank = 0;
    size_t esize = 0;
    struct Where {
        haddr_t addr = HADDR_UNDEF;
        hsize_t size = 0;
    };
    vector<Where> where; // address of every chunk, [row chunk * columns + column]
    Dataset(const string& p, const char* name, size_t element) : path(p), esize(element) {
        file = H5Fopen(p.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
        check(file >= 0, "cannot open " + p);
        d = H5Dopen(file, name, H5P_DEFAULT);
        check(d >= 0, p + ": no dataset " + name);
        hid_t s = H5Dget_space(d), c = H5Dget_create_plist(d), t = H5Dget_type(d);
        rank = H5Sget_simple_extent_ndims(s);
        check(rank == 1 || rank == 2, p + ": unexpected rank");
        H5Sget_simple_extent_dims(s, dims, nullptr);
        check(H5Tget_size(t) == esize, p + ": unexpected element size");
        check(H5Pget_layout(c) == H5D_CHUNKED && H5Pget_chunk(c, 2, chunk) == rank, p + ": not chunked");
        unsigned flags, cd[8];
        size_t ncd = 8;
        check(H5Pget_nfilters(c) == 1 && H5Pget_filter2(c, 0, &flags, &ncd, cd, 0, nullptr, nullptr) == H5Z_FILTER_DEFLATE, p + ": not gzip-only");
        check(rank == 1 || (dims[1] == 3 && chunk[1] == 1), p + ": unexpected shape or chunks");
        H5Tclose(t), H5Pclose(c), H5Sclose(s);
        // all chunk addresses in one pass (H5Dget_chunk_info_by_coord of HDF5 1.10 scans the whole list for every chunk)
        where.resize((dims[0] + chunk[0] - 1) / chunk[0] * size_t(columns()));
        auto cb = [](const hsize_t* off, unsigned mask, haddr_t addr, hsize_t size, void* self) -> int {
            auto* q = static_cast<Dataset*>(self);
            const size_t i = size_t(off[0] / q->chunk[0]) * size_t(q->columns()) + (q->rank == 2 ? size_t(off[1]) : 0);
            if (mask || i >= q->where.size()) return H5_ITER_ERROR;
            q->where[i].addr = addr, q->where[i].size = size;
            return H5_ITER_CONT;
        };
        check(H5Dchunk_iter(d, H5P_DEFAULT, cb, this) >= 0, p + ": cannot list the chunks");
        fd = open(p.c_str(), O_RDONLY);
        check(fd >= 0, "cannot open " + p);
    }
    ~Dataset() {
        if (d >= 0) H5Dclose(d);
        if (file >= 0) H5Fclose(file);
        if (fd >= 0) close(fd);
    }
    Dataset(const Dataset&) = delete;
    int columns() const { return rank == 2 ? 3 : 1; }
    template <typename T> T attribute(const char* name, hid_t type) const {
        hid_t a = H5Aopen(file, name, H5P_DEFAULT);
        check(a >= 0, path + ": no attribute " + name);
        T v{};
        check(H5Aread(a, type, &v) >= 0, path + ": cannot read attribute " + name);
        H5Aclose(a);
        return v;
    }
};

/// Rows [r0, r1) of a dataset; column c at out + c * (r1 - r0) * esize.
struct Piece {
    const Dataset* ds;
    hsize_t r0, r1;
    uint8_t* out;
    struct Chunk {
        haddr_t addr;
        hsize_t size;
        hsize_t row;
        int col;
    };
    vector<Chunk> chunks;
};

static void pread_all(int fd, uint8_t* p, size_t n, off_t off, const string& path) {
    while (n) {
        ssize_t k = pread(fd, p, n, off);
        check(k > 0, path + ": short read");
        p += k, n -= size_t(k), off += k;
    }
}

static void read_pieces(vector<Piece>& pieces, int T, size_t& bytes_read) {
    // jobs of neighbouring chunks of about 4 MB, read with one pread
    struct Job {
        Piece* p;
        size_t c0, c1;
    };
    vector<Job> jobs;
    for (auto& p : pieces) {
        if (p.r1 <= p.r0) continue;
        const Dataset& ds = *p.ds;
        check(p.r1 <= ds.dims[0], ds.path + ": shorter than expected");
        for (hsize_t c = p.r0 / ds.chunk[0]; c * ds.chunk[0] < p.r1; ++c)
            for (int col = 0; col < ds.columns(); ++col) {
                const auto& q = ds.where[c * size_t(ds.columns()) + size_t(col)];
                check(q.addr != HADDR_UNDEF && q.size > 0, ds.path + ": missing chunk");
                const Piece::Chunk k{q.addr, q.size, c * ds.chunk[0], col};
                p.chunks.push_back(k);
                bytes_read += k.size;
            }
        std::sort(p.chunks.begin(), p.chunks.end(), [](const Piece::Chunk& a, const Piece::Chunk& b) { return a.addr < b.addr; });
        for (size_t a = 0; a < p.chunks.size();) {
            size_t b = a + 1;
            while (b < p.chunks.size() && p.chunks[b].addr + p.chunks[b].size - p.chunks[a].addr < (4u << 20)) ++b;
            jobs.push_back({&p, a, b});
            a = b;
        }
    }
    vector<vector<uint8_t>> in(T), un(T);
    parallel(T, jobs.size(), [&](size_t i, int t) {
        const Piece& p = *jobs[i].p;
        const Dataset& ds = *p.ds;
        const auto &first = p.chunks[jobs[i].c0], &last = p.chunks[jobs[i].c1 - 1];
        in[t].resize(last.addr + last.size - first.addr);
        pread_all(ds.fd, in[t].data(), in[t].size(), off_t(first.addr), ds.path);
        un[t].resize(ds.chunk[0] * ds.esize);
        for (size_t c = jobs[i].c0; c < jobs[i].c1; ++c) {
            const auto& k = p.chunks[c];
            uLongf n = un[t].size();
            check(uncompress(un[t].data(), &n, in[t].data() + (k.addr - first.addr), k.size) == Z_OK && n == un[t].size(), ds.path + ": corrupt chunk");
            hsize_t a = std::max(k.row, p.r0), b = std::min(k.row + ds.chunk[0], p.r1);
            std::memcpy(p.out + (size_t(k.col) * (p.r1 - p.r0) + (a - p.r0)) * ds.esize, un[t].data() + (a - k.row) * ds.esize, (b - a) * ds.esize);
        }
    });
}

/// Particle ready for the encoder: position and velocity as integers, pkdgrav3 lattice ID.
struct Rec {
    uint32_t x[3];
    int16_t v[3];
    uint16_t pad;
    uint64_t id;
};
static inline uint64_t mix(uint64_t id, const uint64_t* x, const int64_t* v) {
    uint64_t a = splitmix64(id, 11);
    a = splitmix64(a ^ (x[0] | x[1] << 21 | x[2] << 42), 12);
    return splitmix64(a ^ (uint64_t(v[0] + 32768) | uint64_t(v[1] + 32768) << 16 | uint64_t(v[2] + 32768) << 32), 13);
}

static vector<double> numbers(const string& s) {
    vector<double> v;
    std::stringstream ss(s);
    for (string t; std::getline(ss, t, ',');) v.push_back(std::stod(t));
    return v;
}

static int run(int argc, char** argv) {
    string dir, out, info, keep_s = "1,3,5,9,10,12,15,20,25";
    int snap = -1, T = int(std::thread::hardware_concurrency()), W = 8;
    double a = 0, z = -99, om = 0, ol = 0, hh = 0, ob = 0, dx_kpc = 1.95;
    for (int i = 1; i < argc; i += 2) {
        string k = argv[i];
        check(i + 1 < argc, "missing value for " + k);
        string v = argv[i + 1];
        if (k == "--dir") dir = v;
        else if (k == "--out") out = v;
        else if (k == "--snap") snap = std::stoi(v);
        else if (k == "--keep") keep_s = v;
        else if (k == "--a") a = std::stod(v);
        else if (k == "--z") z = std::stod(v);
        else if (k == "--om") om = std::stod(v);
        else if (k == "--ol") ol = std::stod(v);
        else if (k == "--h") hh = std::stod(v);
        else if (k == "--ob") ob = std::stod(v);
        else if (k == "--dx") dx_kpc = std::stod(v);
        else if (k == "--threads") T = std::max(1, std::stoi(v));
        else if (k == "--planes") W = std::max(1, std::stoi(v));
        else if (k == "--info") {
            std::ifstream f(v);
            check(bool(f), "cannot read " + v);
            std::stringstream ss;
            ss << f.rdbuf();
            info = ss.str();
        }
        else throw std::runtime_error("unknown option " + k);
    }
    check(!dir.empty() && !out.empty() && snap >= 0 && a > 0 && om > 0 && hh > 0 && z > -1, "need --dir --snap --out --a --z --om --ol --h");
    check(std::fabs(a * (1 + z) - 1) < 1e-6, "a and z do not agree");
    const double t0 = now();

    // ---- input files, headers, cell counts
    const size_t S = SOURCES.size();
    vector<std::unique_ptr<Dataset>> ids, pos, vel;
    vector<uint64_t> n(S);
    uint64_t Ntot = 0;
    int Ng = 0;
    double L = 0, vmax = 0;
    vector<vector<uint32_t>> counts(S);
    vector<vector<uint64_t>> plane(S);
    for (size_t s = 0; s < S; ++s) {
        char b[256];
        std::snprintf(b, sizeof b, "/subsample%d/comp_snapshot_%03d_subsample%d_", SOURCES[s], snap, SOURCES[s]);
        const string root = dir + b;
        ids.emplace_back(new Dataset(root + "ids.h5", "compressed_ids", 8));
        pos.emplace_back(new Dataset(root + "positions.h5", "compressed_positions", 1));
        vel.emplace_back(new Dataset(root + "velocities.h5", "compressed_velocities", 1));
        for (auto* d : {ids[s].get(), pos[s].get(), vel[s].get()}) {
            const uint64_t nd = d->attribute<uint64_t>("Ndata", H5T_NATIVE_UINT64);
            const int ng = d->attribute<int>("Ngrid", H5T_NATIVE_INT);
            const double l = d->attribute<double>("L", H5T_NATIVE_DOUBLE), vm = d->attribute<double>("vmax", H5T_NATIVE_DOUBLE);
            if (!Ng) Ng = ng, L = l, vmax = vm;
            if (d == ids[s].get()) n[s] = nd;
            check(ng == Ng && l == L && vm == vmax && nd == n[s], d->path + ": attributes differ between files");
            check(d->attribute<int>("subsamp_percent", H5T_NATIVE_INT) == SOURCES[s], d->path + ": wrong subsample");
        }
        check(ids[s]->dims[0] == n[s] && pos[s]->dims[0] == n[s] && n[s] % 2 == 0 && vel[s]->dims[0] == n[s] / 2 * 3, root + ": sizes do not match Ndata");
        check(ids[s]->rank == 1 && pos[s]->rank == 2 && vel[s]->rank == 2, root + ": unexpected shapes");
        Ntot += n[s];
        // cell counts: 12 bit, pairs in 3 bytes, with an overflow list
        const size_t nc = size_t(Ng) * Ng * Ng;
        hid_t f = pos[s]->file, d = H5Dopen(f, "full_counts", H5P_DEFAULT);
        check(d >= 0, root + ": no full_counts");
        vector<uint8_t> pk(nc / 2 * 3);
        check(nc % 2 == 0 && size_t(H5Dget_storage_size(d)) > 0, root + ": bad full_counts");
        hid_t sp = H5Dget_space(d);
        check(size_t(H5Sget_simple_extent_npoints(sp)) == pk.size(), root + ": full_counts size");
        check(H5Dread(d, H5T_NATIVE_UINT8, H5S_ALL, H5S_ALL, H5P_DEFAULT, pk.data()) >= 0, root + ": cannot read full_counts");
        H5Sclose(sp), H5Dclose(d);
        auto& c = counts[s];
        c.resize(nc);
        for (size_t i = 0; i < nc / 2; ++i) {
            c[2 * i] = pk[3 * i] | (pk[3 * i + 1] & 15u) << 8;
            c[2 * i + 1] = pk[3 * i + 1] >> 4 | uint32_t(pk[3 * i + 2]) << 4;
        }
        vector<vector<int64_t>> ov(2);
        for (int q = 0; q < 2; ++q) {
            d = H5Dopen(f, q ? "full_counts_overflow_values" : "full_counts_overflow_indices", H5P_DEFAULT);
            check(d >= 0, root + ": no overflow list");
            sp = H5Dget_space(d);
            ov[q].resize(size_t(H5Sget_simple_extent_npoints(sp)));
            if (!ov[q].empty()) check(H5Dread(d, H5T_NATIVE_INT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, ov[q].data()) >= 0, root + ": overflow list");
            H5Sclose(sp), H5Dclose(d);
        }
        check(ov[0].size() == ov[1].size(), root + ": overflow list");
        for (size_t i = 0; i < ov[0].size(); ++i) {
            check(ov[0][i] >= 0 && size_t(ov[0][i]) < nc, root + ": overflow index");
            c[size_t(ov[0][i])] = uint32_t(ov[1][i]);
        }
        plane[s].assign(size_t(Ng) + 1, 0);
        for (int cz = 0; cz < Ng; ++cz) {
            uint64_t m = 0;
            for (size_t i = size_t(cz) * Ng * Ng; i < size_t(cz + 1) * Ng * Ng; ++i) m += c[i];
            plane[s][cz + 1] = plane[s][cz] + m;
        }
        check(plane[s][Ng] == n[s], root + ": cell counts do not add up to Ndata");
    }
    const uint64_t N = uint64_t(std::llround(std::cbrt(double(Ntot))));
    check(N * N * N == Ntot, "the nine subsamples do not hold N^3 particles");

    // ---- output headers
    vector<double> keep = numbers(keep_s);
    Header h;
    h.n_total = Ntot;
    h.lattice_n = N;
    choose_grid(L, dx_kpc / 1000.0, Ntot, h.ncell, h.sub);
    h.vel_step = vmax / 2047 * std::sqrt(a);
    h.vel_to_kms = h.vel_step; // the encoder gets integers
    h.box_size = L;
    h.redshift = z;
    h.time = a;
    h.omega_m = om, h.omega_l = ol, h.h = hh;
    h.has_cosmology = true;
    h.omega_b = ob;
    h.n_subsamples = uint32_t(S);
    for (size_t k = 0; k < S; ++k) h.percents[k] = SOURCES[k];
    h.step = uint64_t(snap);
    h.info = info;
    check(info.size() < 3700, "info text too long");
    const SubsampleTable table(h.percents, int(S), h.subsample_seed);
    vector<string> paths(S);
    vector<std::unique_ptr<FileWriter>> w(S);
    for (size_t k = 0; k < S; ++k) {
        if (std::find(keep.begin(), keep.end(), double(SOURCES[k])) == keep.end()) continue;
        Header hk = h;
        hk.subsample = uint32_t(k);
        char b[32];
        std::snprintf(b, sizeof b, ".s%02d.0.pkc", SOURCES[k]);
        paths[k] = out + b;
        check(access(paths[k].c_str(), F_OK) != 0, paths[k] + " exists");
        w[k].reset(new FileWriter(paths[k] + ".part", hk));
    }
    const uint64_t Q0 = 255ull * Ng, Q = h.q();
    check(Q < (1u << 21), "position grid too fine for the checksum");
    std::printf("snapshot %d: %llu^3 particles, L=%g, a=%.6f; pkc grid %u x %u (%.4f kpc/h), velocity step %.4f km/s; %d threads, %d planes\n", snap,
                (unsigned long long)N, L, a, h.ncell, h.sub, L * 1e3 / double(Q), h.vel_step, T, W);
    std::fflush(stdout);

    // ---- slabs of W planes of cells
    vector<std::atomic<uint64_t>> seen((Ntot + 63) / 64);
    std::atomic<uint64_t> bad_range{0}, dup{0};
    vector<uint64_t> n_in(S, 0), sum_in(S, 0);
    double t_read = 0, t_sort = 0, t_enc = 0;
    size_t bytes = 0;
    constexpr int TC = 8; // tiles of TC x TC x W cells
    const int nt = (Ng + TC - 1) / TC;
    const size_t tiles = size_t(nt) * nt, B = h.block_size;
    vector<std::unique_ptr<BlockEncoder>> enc;
    for (int t = 0; t < T; ++t) enc.emplace_back(new BlockEncoder(h));
    std::unique_ptr<Rec[]> rec;
    size_t rec_cap = 0;
    for (int z0 = 0; z0 < Ng; z0 += W) {
        const int z1 = std::min(Ng, z0 + W);
        double t1 = now();
        vector<vector<uint64_t>> bi(S);
        vector<vector<uint8_t>> bp(S), bv(S);
        vector<uint64_t> v0(S), first(S + 1, 0);
        vector<Piece> pc;
        for (size_t s = 0; s < S; ++s) {
            const uint64_t p0 = plane[s][z0], p1 = plane[s][z1], m = p1 - p0;
            v0[s] = p0 / 2 * 2; // velocities come in pairs
            const uint64_t r0 = p0 / 2 * 3, r1 = (p1 + 1) / 2 * 3;
            bi[s].resize(m), bp[s].resize(3 * m), bv[s].resize(3 * (m ? r1 - r0 : 0));
            first[s + 1] = first[s] + m;
            if (!m) continue;
            pc.push_back({ids[s].get(), p0, p1, reinterpret_cast<uint8_t*>(bi[s].data()), {}});
            pc.push_back({pos[s].get(), p0, p1, bp[s].data(), {}});
            pc.push_back({vel[s].get(), r0, r1, bv[s].data(), {}});
        }
        read_pieces(pc, T, bytes);
        t_read += now() - t1;
        t1 = now();
        // rows of cells (source, cz, cy) and the first particle of each
        const size_t rows = S * size_t(z1 - z0) * Ng;
        vector<uint64_t> row(rows + 1, 0);
        parallel(T, rows, [&](size_t r, int) {
            const size_t s = r / (size_t(z1 - z0) * Ng), q = r % (size_t(z1 - z0) * Ng);
            const uint32_t* c = counts[s].data() + (size_t(z0) * Ng + q) * Ng;
            uint64_t m = 0;
            for (int i = 0; i < Ng; ++i) m += c[i];
            row[r + 1] = m;
        });
        for (size_t r = 0; r < rows; ++r) row[r + 1] += row[r];
        const size_t nslab = first[S];
        check(row[rows] == nslab, "cell counts of the slab");
        // pass 1: ID checks, output subsample and tile of every particle; pass 2: records in (subsample, tile) order
        vector<uint32_t> key(nslab);
        const size_t nk = S * tiles;
        vector<vector<uint64_t>> hist(T, vector<uint64_t>(nk, 0));
        vector<vector<uint64_t>> ck(T, vector<uint64_t>(S, 0));
        vector<size_t> part(size_t(T) + 1);
        for (int t = 0; t <= T; ++t) part[t] = size_t(std::lower_bound(row.begin(), row.end(), uint64_t(double(nslab) * t / T)) - row.begin());
        part[T] = rows;
        auto newid = [N](uint64_t g) {
            g -= 1;
            return ((g % N) * N + g / N % N) * N + g / (N * N);
        };
        parallel(T, size_t(T), [&](size_t t, int) {
            for (size_t r = part[t]; r < part[t + 1]; ++r) {
                const size_t s = r / (size_t(z1 - z0) * Ng), q = r % (size_t(z1 - z0) * Ng);
                const int cy = int(q % Ng), ty = cy / TC;
                const uint32_t* c = counts[s].data() + (size_t(z0) * Ng + q) * Ng;
                size_t i = row[r];
                for (int cx = 0; cx < Ng; ++cx) {
                    const int tx = ty & 1 ? nt - 1 - cx / TC : cx / TC; // serpentine order of the tiles
                    for (uint32_t j = 0; j < c[cx]; ++j, ++i) {
                        const uint64_t g = bi[s][i - first[s]];
                        key[i] = UINT32_MAX;
                        if (g < 1 || g > Ntot) {
                            ++bad_range;
                            continue;
                        }
                        const uint64_t id = newid(g), bit = 1ull << (id & 63);
                        if (seen[id >> 6].fetch_or(bit, std::memory_order_relaxed) & bit) ++dup;
                        const size_t k = size_t(table(id));
                        if (!w[k]) continue;
                        key[i] = uint32_t(k * tiles + size_t(ty) * nt + size_t(tx));
                        ++hist[t][key[i]];
                    }
                }
            }
        });
        check(bad_range == 0 && dup == 0, "IDs out of range: " + std::to_string(bad_range) + ", repeated: " + std::to_string(dup));
        vector<uint64_t> start(S + 1, 0);
        uint64_t m = 0;
        for (size_t k = 0; k < nk; ++k) {
            if (k % tiles == 0) start[k / tiles] = m;
            for (int t = 0; t < T; ++t) {
                const uint64_t c = hist[t][k];
                hist[t][k] = m;
                m += c;
            }
        }
        start[S] = m;
        if (m > rec_cap) rec.reset(), rec.reset(new Rec[rec_cap = m + m / 8]);
        parallel(T, size_t(T), [&](size_t t, int) {
            for (size_t r = part[t]; r < part[t + 1]; ++r) {
                const size_t s = r / (size_t(z1 - z0) * Ng), q = r % (size_t(z1 - z0) * Ng);
                const uint64_t cy = q % Ng, cz = uint64_t(z0) + q / Ng, ms = first[s + 1] - first[s];
                const uint32_t* c = counts[s].data() + (size_t(z0) * Ng + q) * Ng;
                const uint8_t* p = bp[s].data();
                const size_t vr = bv[s].size() / 3;
                size_t i = row[r];
                for (uint64_t cx = 0; cx < uint64_t(Ng); ++cx)
                    for (uint32_t j = 0; j < c[cx]; ++j, ++i) {
                        if (key[i] == UINT32_MAX) continue;
                        const size_t l = i - first[s];
                        Rec o;
                        o.pad = 0;
                        o.id = newid(bi[s][l]);
                        const uint64_t cell[3] = {cx, cy, cz};
                        uint64_t X[3];
                        int64_t V[3];
                        const size_t g = plane[s][z0] + l - v0[s], u = g / 2 * 3;
                        for (int d = 0; d < 3; ++d) {
                            const uint64_t k0 = (255 * cell[d] + p[size_t(d) * ms + l]) % Q0;
                            X[d] = k0 * Q / Q0;
                            const uint8_t* b = bv[s].data() + size_t(d) * vr + u;
                            const int code = g & 1 ? b[1] >> 4 | int(b[2]) << 4 : b[0] | (b[1] & 15) << 8;
                            V[d] = code - 2047;
                            o.x[d] = uint32_t(X[d]), o.v[d] = int16_t(V[d]);
                        }
                        ck[t][key[i] / tiles] += mix(o.id, X, V);
                        rec[hist[t][key[i]]++] = o;
                    }
            }
        });
        for (size_t k = 0; k < S; ++k) {
            n_in[k] += start[k + 1] - start[k];
            for (int t = 0; t < T; ++t) sum_in[k] += ck[t][k];
        }
        t_sort += now() - t1;
        t1 = now();
        struct Blk {
            size_t k, lo, hi;
        };
        vector<Blk> blk;
        for (size_t k = 0; k < S; ++k) {
            const size_t c = start[k + 1] - start[k], nb = (c + B - 1) / B;
            for (size_t b = 0; b < nb; ++b) blk.push_back({k, start[k] + c * b / nb, start[k] + c * (b + 1) / nb});
        }
        parallel(T, blk.size(), [&](size_t i, int t) {
            const size_t c = blk[i].hi - blk[i].lo;
            vector<double> x(3 * c);
            vector<float> v(3 * c);
            vector<uint64_t> id(c);
            for (size_t j = 0; j < c; ++j) {
                const Rec& o = rec[blk[i].lo + j];
                for (int d = 0; d < 3; ++d) x[3 * j + d] = (o.x[d] + 0.5) / double(Q) - 0.5, v[3 * j + d] = o.v[d];
                id[j] = o.id;
            }
            auto& e = enc[t]->encode(c, x.data(), v.data(), id.data());
            w[blk[i].k]->append(e.data(), e.size(), uint32_t(c), uint32_t(t));
        });
        t_enc += now() - t1;
        if (z0 / W % 10 == 0) std::printf("  planes %d-%d: %zu particles, %.0f s\n", z0, z1 - 1, nslab, now() - t0), std::fflush(stdout);
    }
    rec.reset();
    uint64_t ones = 0;
    for (auto& x : seen) ones += uint64_t(__builtin_popcountll(x.load()));
    check(ones == Ntot, "only " + std::to_string(ones) + " different IDs");
    size_t total = 0, written = 0;
    for (size_t k = 0; k < S; ++k)
        if (w[k]) w[k]->close(), total += w[k]->bytes_written(), written += n_in[k];

    // ---- read everything back
    double t1 = now();
    for (size_t k = 0; k < S; ++k) {
        if (!w[k]) continue;
        FileReader r(paths[k] + ".part");
        check(r.header().n_particles == n_in[k], paths[k] + ": particle count");
        std::atomic<uint64_t> sum{0}, wrong{0};
        parallel(T, r.n_blocks(), [&](size_t i, int) {
            Block b;
            r.read_block(i, b);
            uint64_t s = 0;
            for (size_t j = 0; j < b.size(); ++j) {
                const uint64_t X[3] = {uint64_t(b.X[3 * j]), uint64_t(b.X[3 * j + 1]), uint64_t(b.X[3 * j + 2])};
                s += mix(b.id[j], X, &b.V[3 * j]);
                if (table(b.id[j]) != int(k)) ++wrong;
            }
            sum += s;
        });
        check(sum == sum_in[k] && wrong == 0, paths[k] + ": read-back differs from the input");
    }
    const double t_ver = now() - t1;
    for (size_t k = 0; k < S; ++k)
        if (w[k]) check(std::rename((paths[k] + ".part").c_str(), paths[k].c_str()) == 0, "cannot rename " + paths[k]);
    std::printf("H5TOPKC OK snap %d: all %llu IDs once; wrote %zu particles, %.2f GB, %.3f B/particle; read %.1f GB; "
                "time %.0f s (read+inflate %.0f, sort %.0f, encode+write %.0f, read-back %.0f)\n",
                snap, (unsigned long long)ones, written, double(total) / 1e9, double(total) / double(written), double(bytes) / 1e9, now() - t0, t_read, t_sort, t_enc,
                t_ver);
    return 0;
}

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    }
    catch (const std::exception& e) {
        std::fprintf(stderr, "h5_to_pkc: ERROR %s\n", e.what());
        return 1;
    }
}
