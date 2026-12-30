// Native geometry kernels for the FoldJet structure core (C ABI, called through ctypes).
//
//   cell list        : the semantics of biotite.structure.CellList (cell size, cell index by
//                      truncation, query order, periodic box by moved-inside + 26 repeats),
//                      in float32 (biotite) and float64 (sklearn KDTree) flavours
//   radius / kNN     : sklearn.neighbors.KDTree.query_radius / query equivalents (float64)
//   sasa             : Shrake-Rupley, the arithmetic of biotite.structure.sasa in float32
//   hbond            : the geometric criteria of biotite.structure.hbond (distance, angle, box)
//   copy coordinates : token-wise copy by atom name (RFD4 copy_generated_coordinates_to_input)
//
// Own code written from the documented behaviour of the libraries above; no code is copied.
// Build flags matter for equality with the float32 reference: -ffp-contract=off (no FMA).
// Threads are std::thread (no OpenMP runtime needed); every entry takes a thread count.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

using i64 = int64_t;
using u8 = uint8_t;

template <class F>
void parallel_for(i64 n, int nt, F f) {
  // f(begin, end, thread_id) over contiguous chunks
  if (nt < 1) nt = 1;
  if (nt > 64) nt = 64;
  if (nt == 1 || n < 2 * nt) {
    f((i64)0, n, 0);
    return;
  }
  std::vector<std::thread> th;
  i64 chunk = (n + nt - 1) / nt;
  for (int t = 0; t < nt; ++t) {
    i64 b = t * chunk, e = std::min<i64>(n, b + chunk);
    if (b >= e) break;
    th.emplace_back([=, &f] { f(b, e, t); });
  }
  for (auto& x : th) x.join();
}

// ------------------------------------------------------------------------------------------
// box helpers (float32 box rows are the box vectors)
// ------------------------------------------------------------------------------------------
struct Box {
  double m[9];    // rows = box vectors
  double inv[9];  // inverse of m
  bool ok = false;
  bool orthogonal = false;
  void set(const float* b) {
    for (int i = 0; i < 9; ++i) m[i] = b[i];
    invert();
    check_orth();
  }
  void invert() {
    const double* a = m;
    double det = a[0] * (a[4] * a[8] - a[5] * a[7]) - a[1] * (a[3] * a[8] - a[5] * a[6]) +
                 a[2] * (a[3] * a[7] - a[4] * a[6]);
    ok = std::fabs(det) > 0;
    if (!ok) return;
    double d = 1.0 / det;
    inv[0] = (a[4] * a[8] - a[5] * a[7]) * d;
    inv[1] = (a[2] * a[7] - a[1] * a[8]) * d;
    inv[2] = (a[1] * a[5] - a[2] * a[4]) * d;
    inv[3] = (a[5] * a[6] - a[3] * a[8]) * d;
    inv[4] = (a[0] * a[8] - a[2] * a[6]) * d;
    inv[5] = (a[2] * a[3] - a[0] * a[5]) * d;
    inv[6] = (a[3] * a[7] - a[4] * a[6]) * d;
    inv[7] = (a[1] * a[6] - a[0] * a[7]) * d;
    inv[8] = (a[0] * a[4] - a[1] * a[3]) * d;
  }
  void check_orth() {
    auto dot = [&](int i, int j) { return m[3 * i] * m[3 * j] + m[3 * i + 1] * m[3 * j + 1] + m[3 * i + 2] * m[3 * j + 2]; };
    orthogonal = std::fabs(dot(0, 1)) < 1e-6 && std::fabs(dot(0, 2)) < 1e-6 && std::fabs(dot(1, 2)) < 1e-6;
  }
  void to_frac(const double* c, double* f) const {
    for (int j = 0; j < 3; ++j) f[j] = c[0] * inv[j] + c[1] * inv[3 + j] + c[2] * inv[6 + j];
  }
  void from_frac(const double* f, double* c) const {
    for (int j = 0; j < 3; ++j) c[j] = f[0] * m[j] + f[1] * m[3 + j] + f[2] * m[6 + j];
  }
  void move_inside(const float* in, float* out) const {
    double c[3] = {in[0], in[1], in[2]}, f[3], r[3];
    to_frac(c, f);
    for (int j = 0; j < 3; ++j) f[j] -= std::floor(f[j]);
    from_frac(f, r);
    for (int j = 0; j < 3; ++j) out[j] = (float)r[j];
  }
  // minimum-image displacement of a difference vector (biotite displacement semantics),
  // in float32 like the reference so that pairs on a cutoff decide the same way
  void min_image(const float* d, float* out) const {
    float invf[9], mf[9];
    for (int i = 0; i < 9; ++i) invf[i] = (float)inv[i], mf[i] = (float)m[i];
    float f[3];
    for (int j = 0; j < 3; ++j) {
      f[j] = std::fma(d[2], invf[6 + j], std::fma(d[1], invf[3 + j], d[0] * invf[j]));  // sgemm accumulates with fma
      float r = std::fmod(f[j], 1.0f);  // python-style modulo: the result takes the sign of the divisor
      if (r != 0 && r < 0) r += 1.0f;
      f[j] = r;
    }
    auto to_coord = [&](const float* fr, float* o) {
      for (int j = 0; j < 3; ++j) o[j] = std::fma(fr[2], mf[6 + j], std::fma(fr[1], mf[3 + j], fr[0] * mf[j]));
    };
    if (orthogonal) {
      for (int j = 0; j < 3; ++j)
        if (f[j] > 0.5f) f[j] -= 1.0f;
      to_coord(f, out);
      return;
    }
    float base[3];
    to_coord(f, base);
    float best = std::numeric_limits<float>::infinity();
    float bv[3] = {0, 0, 0};
    for (int i = -1; i <= 0; ++i)
      for (int j = -1; j <= 0; ++j)
        for (int k = -1; k <= 0; ++k) {
          float v[3];
          for (int a = 0; a < 3; ++a) v[a] = base[a] + (float)(i * mf[a] + j * mf[3 + a] + k * mf[6 + a]);
          float s = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
          if (s < best) {
            best = s;
            bv[0] = v[0], bv[1] = v[1], bv[2] = v[2];
          }
        }
    for (int a = 0; a < 3; ++a) out[a] = bv[a];
  }
};

// ------------------------------------------------------------------------------------------
// cell list
// ------------------------------------------------------------------------------------------
template <class T>
struct CellList {
  std::vector<T> c;          // n_total * 3 (periodic: moved inside + 26 box copies appended)
  i64 n_total = 0, orig_len = 0;
  T cs = 1;
  T mn[3] = {0, 0, 0}, mx[3] = {0, 0, 0};
  i64 nc[3] = {1, 1, 1};
  std::vector<int32_t> start;  // ncells + 1
  std::vector<int32_t> items;
  int max_cell_len = 0;
  bool periodic = false;
  Box box;

  inline void cell_of(T x, T y, T z, int* i, int* j, int* k) const {
    i[0] = (int)((x - mn[0]) / cs);
    j[0] = (int)((y - mn[1]) / cs);
    k[0] = (int)((z - mn[2]) / cs);
  }
  inline i64 flat(i64 i, i64 j, i64 k) const { return (i * nc[1] + j) * nc[2] + k; }
};

template <class T>
CellList<T>* cl_build(const T* coord, i64 n, T cell_size, const u8* sel, i64 orig_len, const float* box9, int* err) {
  *err = 0;
  if (!(cell_size > 0) || n <= 0) {
    *err = 1;
    return nullptr;
  }
  auto* cl = new CellList<T>();
  cl->orig_len = orig_len > 0 ? orig_len : n;
  cl->cs = cell_size;
  if (box9) {
    cl->periodic = true;
    cl->box.set(box9);
    if (!cl->box.ok) {
      delete cl;
      *err = 3;
      return nullptr;
    }
    i64 n0 = n;
    cl->c.resize((size_t)n0 * 27 * 3);
    for (i64 a = 0; a < n0; ++a) {
      float in[3] = {(float)coord[3 * a], (float)coord[3 * a + 1], (float)coord[3 * a + 2]}, o[3];
      cl->box.move_inside(in, o);
      for (int j = 0; j < 3; ++j) cl->c[3 * a + j] = (T)o[j];
    }
    i64 blk = 1;
    for (int i = -1; i <= 1; ++i)
      for (int j = -1; j <= 1; ++j)
        for (int k = -1; k <= 1; ++k) {
          if (!i && !j && !k) continue;
          T t[3];
          for (int a = 0; a < 3; ++a) t[a] = (T)(i * cl->box.m[a] + j * cl->box.m[3 + a] + k * cl->box.m[6 + a]);
          for (i64 a = 0; a < n0; ++a)
            for (int q = 0; q < 3; ++q) cl->c[3 * (blk * n0 + a) + q] = cl->c[3 * a + q] + t[q];
          ++blk;
        }
    cl->n_total = n0 * 27;
    cl->orig_len = n0;
  } else {
    cl->c.assign(coord, coord + 3 * n);
    cl->n_total = n;
  }
  const T inf = std::numeric_limits<T>::infinity();
  T mn[3] = {inf, inf, inf}, mx[3] = {-inf, -inf, -inf};
  for (i64 a = 0; a < cl->n_total; ++a)
    for (int j = 0; j < 3; ++j) {
      T v = cl->c[3 * a + j];
      if (v != v) continue;  // nanmin / nanmax
      mn[j] = std::min(mn[j], v);
      mx[j] = std::max(mx[j], v);
    }
  for (int j = 0; j < 3; ++j) {
    cl->mn[j] = mn[j];
    cl->mx[j] = mx[j];
    double cnt = (double)(((mx[j] - mn[j]) / cell_size) + (T)1);
    if (!(cnt < 2e9)) {
      delete cl;
      *err = 2;
      return nullptr;
    }
    cl->nc[j] = (i64)cnt;
  }
  double total = (double)cl->nc[0] * cl->nc[1] * cl->nc[2];
  if (total > 4.0e8) {
    delete cl;
    *err = 2;
    return nullptr;
  }
  i64 ncell = cl->nc[0] * cl->nc[1] * cl->nc[2];
  cl->start.assign((size_t)ncell + 1, 0);
  std::vector<int32_t> cell_of_atom((size_t)cl->n_total, -1);
  for (i64 a = 0; a < cl->n_total; ++a) {
    if (sel && !sel[a % cl->orig_len]) continue;
    int i, j, k;
    cl->cell_of(cl->c[3 * a], cl->c[3 * a + 1], cl->c[3 * a + 2], &i, &j, &k);
    if (i < 0 || j < 0 || k < 0 || i >= cl->nc[0] || j >= cl->nc[1] || k >= cl->nc[2]) continue;
    cell_of_atom[a] = (int32_t)cl->flat(i, j, k);
    cl->start[cell_of_atom[a] + 1]++;
  }
  for (i64 q = 0; q < ncell; ++q) {
    cl->max_cell_len = std::max<int>(cl->max_cell_len, cl->start[q + 1]);
    cl->start[q + 1] += cl->start[q];
  }
  cl->items.resize((size_t)cl->start[ncell]);
  std::vector<int32_t> fill(cl->start.begin(), cl->start.end() - 1);
  for (i64 a = 0; a < cl->n_total; ++a)
    if (cell_of_atom[a] >= 0) cl->items[fill[cell_of_atom[a]]++] = (int32_t)a;
  return cl;
}

// visit all atoms near q (biotite order); mode 0: within radius (<=, in T), 1: whole cell block
template <class T, class F>
inline void cl_visit(const CellList<T>& cl, const T* q, T radius, int cell_r, int mode, F f) {
  T qq[3] = {q[0], q[1], q[2]};
  if (!(std::isfinite((double)qq[0]) && std::isfinite((double)qq[1]) && std::isfinite((double)qq[2]))) return;
  if (cl.periodic) {
    float in[3] = {(float)qq[0], (float)qq[1], (float)qq[2]}, o[3];
    cl.box.move_inside(in, o);
    qq[0] = (T)o[0], qq[1] = (T)o[1], qq[2] = (T)o[2];
  }
  int i, j, k;
  cl.cell_of(qq[0], qq[1], qq[2], &i, &j, &k);
  T r2 = radius * radius;
  for (i64 ai = (i64)i - cell_r; ai <= (i64)i + cell_r; ++ai) {
    if (ai < 0 || ai >= cl.nc[0]) continue;
    for (i64 aj = (i64)j - cell_r; aj <= (i64)j + cell_r; ++aj) {
      if (aj < 0 || aj >= cl.nc[1]) continue;
      for (i64 ak = (i64)k - cell_r; ak <= (i64)k + cell_r; ++ak) {
        if (ak < 0 || ak >= cl.nc[2]) continue;
        i64 cell = cl.flat(ai, aj, ak);
        for (int32_t p = cl.start[cell]; p < cl.start[cell + 1]; ++p) {
          int32_t idx = cl.items[p];
          if (mode == 1) {
            f(idx);
          } else {
            T dx = cl.c[3 * (size_t)idx] - qq[0];
            T dy = cl.c[3 * (size_t)idx + 1] - qq[1];
            T dz = cl.c[3 * (size_t)idx + 2] - qq[2];
            // biotite: squared_distance(x1,..,x2,..) with d = x2 - x1 (sign irrelevant)
            T s = dx * dx + dy * dy + dz * dz;
            if (s <= r2) f(idx);
          }
        }
      }
    }
  }
}

template <class T>
void cl_count(const CellList<T>* cl, const T* q, i64 m, const T* radius, T radius0, const int32_t* cell_r, int mode,
              i64* counts, int nt) {
  parallel_for(m, nt, [&](i64 b, i64 e, int) {
    for (i64 p = b; p < e; ++p) {
      i64 cnt = 0;
      cl_visit<T>(*cl, q + 3 * p, radius ? radius[p] : radius0, cell_r[p], mode, [&](int32_t) { ++cnt; });
      counts[p] = cnt;
    }
  });
}

// padded output (width columns, -1 filled by the caller) and CSR output share one fill loop
template <class T>
void cl_fill(const CellList<T>* cl, const T* q, i64 m, const T* radius, T radius0, const int32_t* cell_r, int mode,
             const i64* offsets, int32_t* out, i64 width, int nt) {
  const i64 ol = cl->periodic ? cl->orig_len : 0;
  parallel_for(m, nt, [&](i64 b, i64 e, int) {
    for (i64 p = b; p < e; ++p) {
      i64 pos = offsets ? offsets[p] : p * width;
      cl_visit<T>(*cl, q + 3 * p, radius ? radius[p] : radius0, cell_r[p], mode,
                  [&](int32_t idx) { out[pos++] = ol ? (int32_t)(idx % ol) : idx; });
    }
  });
}

template <class T>
void cl_mask(const CellList<T>* cl, const T* q, i64 m, const T* radius, T radius0, const int32_t* cell_r, int mode,
             u8* out, i64 width, int nt) {
  const i64 ol = cl->periodic ? cl->orig_len : 0;
  parallel_for(m, nt, [&](i64 b, i64 e, int) {
    for (i64 p = b; p < e; ++p) {
      u8* row = out + p * width;
      cl_visit<T>(*cl, q + 3 * p, radius ? radius[p] : radius0, cell_r[p], mode,
                  [&](int32_t idx) { row[ol ? idx % ol : idx] = 1; });
    }
  });
}

}  // namespace

#define FJG_EXPORT extern "C" __attribute__((visibility("default")))

FJG_EXPORT void* fjg_cl_new_f32(const float* coord, i64 n, float cell_size, const u8* sel, i64 orig_len,
                                const float* box9, int* err) {
  return cl_build<float>(coord, n, cell_size, sel, orig_len, box9, err);
}
FJG_EXPORT void* fjg_cl_new_f64(const double* coord, i64 n, double cell_size, const u8* sel, i64 orig_len, int* err) {
  return cl_build<double>(coord, n, cell_size, sel, orig_len, nullptr, err);
}
FJG_EXPORT void fjg_cl_free_f32(void* h) { delete (CellList<float>*)h; }
FJG_EXPORT void fjg_cl_free_f64(void* h) { delete (CellList<double>*)h; }
FJG_EXPORT void fjg_cl_info_f32(void* h, i64* out) {
  auto* c = (CellList<float>*)h;
  out[0] = c->nc[0], out[1] = c->nc[1], out[2] = c->nc[2], out[3] = c->max_cell_len, out[4] = c->orig_len;
}
FJG_EXPORT void fjg_cl_info_f64(void* h, i64* out) {
  auto* c = (CellList<double>*)h;
  out[0] = c->nc[0], out[1] = c->nc[1], out[2] = c->nc[2], out[3] = c->max_cell_len, out[4] = c->orig_len;
}

// radius == nullptr: radius0 for all; cell_r is per query (mode 0 gets ceil(radius/cs) from the caller)
FJG_EXPORT void fjg_cl_count_f32(void* h, const float* q, i64 m, const float* radius, float radius0,
                                 const int32_t* cell_r, int mode, i64* counts, int nt) {
  cl_count<float>((CellList<float>*)h, q, m, radius, radius0, cell_r, mode, counts, nt);
}
FJG_EXPORT void fjg_cl_fill_f32(void* h, const float* q, i64 m, const float* radius, float radius0,
                                const int32_t* cell_r, int mode, const i64* offsets, int32_t* out, i64 width, int nt) {
  cl_fill<float>((CellList<float>*)h, q, m, radius, radius0, cell_r, mode, offsets, out, width, nt);
}
FJG_EXPORT void fjg_cl_mask_f32(void* h, const float* q, i64 m, const float* radius, float radius0,
                                const int32_t* cell_r, int mode, u8* out, i64 width, int nt) {
  cl_mask<float>((CellList<float>*)h, q, m, radius, radius0, cell_r, mode, out, width, nt);
}
FJG_EXPORT void fjg_cl_count_f64(void* h, const double* q, i64 m, const double* radius, double radius0,
                                 const int32_t* cell_r, int mode, i64* counts, int nt) {
  cl_count<double>((CellList<double>*)h, q, m, radius, radius0, cell_r, mode, counts, nt);
}
FJG_EXPORT void fjg_cl_fill_f64(void* h, const double* q, i64 m, const double* radius, double radius0,
                                const int32_t* cell_r, int mode, const i64* offsets, int32_t* out, i64 width, int nt) {
  cl_fill<double>((CellList<double>*)h, q, m, radius, radius0, cell_r, mode, offsets, out, width, nt);
}

// ------------------------------------------------------------------------------------------
// kNN (float64, KDTree.query equivalent: ascending distance, ties by index)
// ------------------------------------------------------------------------------------------
FJG_EXPORT int fjg_knn_f64(const double* pts, i64 n, const double* q, i64 m, int k, double cell_size, i64* out_idx,
                           double* out_dist, int nt) {
  if (n <= 0 || k <= 0 || k > n) return 1;
  int err = 0;
  auto* cl = cl_build<double>(pts, n, cell_size, nullptr, n, nullptr, &err);
  if (!cl) return 2;
  const double cs = cell_size;
  std::atomic<int> bad{0};
  parallel_for(m, nt, [&](i64 b, i64 e, int) {
    std::vector<std::pair<double, i64>> best;
    for (i64 p = b; p < e; ++p) {
      const double* qq = q + 3 * p;
      if (!std::isfinite(qq[0]) || !std::isfinite(qq[1]) || !std::isfinite(qq[2])) {
        bad = 1;
        continue;
      }
      best.clear();
      int ci, cj, ck;
      cl->cell_of(qq[0], qq[1], qq[2], &ci, &cj, &ck);
      // rings up to the grid extent
      i64 rmax = std::max({(i64)std::llabs(ci), (i64)std::llabs(cj), (i64)std::llabs(ck), cl->nc[0], cl->nc[1], cl->nc[2]}) + 2;
      rmax += std::max({(i64)std::llabs(ci - cl->nc[0]), (i64)std::llabs(cj - cl->nc[1]), (i64)std::llabs(ck - cl->nc[2])});
      for (i64 r = 0; r <= rmax; ++r) {
        for (i64 ai = ci - r; ai <= ci + r; ++ai) {
          if (ai < 0 || ai >= cl->nc[0]) continue;
          for (i64 aj = cj - r; aj <= cj + r; ++aj) {
            if (aj < 0 || aj >= cl->nc[1]) continue;
            bool edge_ij = (ai == ci - r || ai == ci + r || aj == cj - r || aj == cj + r);
            for (i64 ak = ck - r; ak <= ck + r; ++ak) {
              if (ak < 0 || ak >= cl->nc[2]) continue;
              if (!edge_ij && !(ak == ck - r || ak == ck + r)) continue;
              i64 cell = cl->flat(ai, aj, ak);
              for (int32_t s = cl->start[cell]; s < cl->start[cell + 1]; ++s) {
                int32_t idx = cl->items[s];
                double dx = cl->c[3 * (size_t)idx] - qq[0], dy = cl->c[3 * (size_t)idx + 1] - qq[1],
                       dz = cl->c[3 * (size_t)idx + 2] - qq[2];
                best.emplace_back(dx * dx + dy * dy + dz * dz, idx);
              }
            }
          }
        }
        if ((i64)best.size() >= k) {
          std::nth_element(best.begin(), best.begin() + (k - 1), best.end());
          double kth = std::sqrt(best[k - 1].first);
          if (kth <= (double)r * cs) break;
        }
      }
      std::sort(best.begin(), best.end());
      for (int a = 0; a < k; ++a) {
        out_idx[p * k + a] = best[a].second;
        out_dist[p * k + a] = std::sqrt(best[a].first);
      }
    }
  });
  delete cl;
  return bad ? 3 : 0;
}

// ------------------------------------------------------------------------------------------
// SASA (Shrake-Rupley, float32 arithmetic as biotite)
// ------------------------------------------------------------------------------------------
// radii include the probe; sasa_f / occl_f are the filters; out is NaN where not computed.
FJG_EXPORT int fjg_sasa(const float* coord, const float* radii, const u8* sasa_f, const u8* occl_f, i64 n,
                        const float* sphere, i64 np, int point_number, float* out, int nt) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  for (i64 i = 0; i < n; ++i) out[i] = nan;
  std::vector<i64> occ;
  float maxr = 0;
  float mn[3] = {INFINITY, INFINITY, INFINITY};
  for (i64 i = 0; i < n; ++i) {
    if (!occl_f[i]) continue;
    if (!std::isfinite(coord[3 * i]) || !std::isfinite(coord[3 * i + 1]) || !std::isfinite(coord[3 * i + 2])) continue;
    occ.push_back(i);
    maxr = std::max(maxr, radii[i]);
    for (int j = 0; j < 3; ++j) mn[j] = std::min(mn[j], coord[3 * i + j]);
  }
  if (occ.empty() || np == 0) return 1;
  const float cs = maxr * 2;
  i64 nc[3] = {1, 1, 1};
  float mx[3] = {-INFINITY, -INFINITY, -INFINITY};
  for (i64 i : occ)
    for (int j = 0; j < 3; ++j) mx[j] = std::max(mx[j], coord[3 * i + j]);
  for (int j = 0; j < 3; ++j) nc[j] = (i64)(((mx[j] - mn[j]) / cs) + 1.0f);
  if ((double)nc[0] * nc[1] * nc[2] > 4.0e8) return 2;
  i64 ncell = nc[0] * nc[1] * nc[2];
  std::vector<int32_t> start((size_t)ncell + 1, 0), items(occ.size());
  std::vector<int32_t> cell_of(occ.size());
  auto cidx = [&](const float* c, int* ijk) {
    for (int j = 0; j < 3; ++j) ijk[j] = (int)((c[j] - mn[j]) / cs);
  };
  for (size_t a = 0; a < occ.size(); ++a) {
    int ijk[3];
    cidx(coord + 3 * occ[a], ijk);
    cell_of[a] = (int32_t)((ijk[0] * nc[1] + ijk[1]) * nc[2] + ijk[2]);
    start[cell_of[a] + 1]++;
  }
  for (i64 q = 0; q < ncell; ++q) start[q + 1] += start[q];
  {
    std::vector<int32_t> fill(start.begin(), start.end() - 1);
    for (size_t a = 0; a < occ.size(); ++a) items[fill[cell_of[a]]++] = (int32_t)occ[a];
  }
  const float area_per_point = (float)(4.0 * M_PI / point_number);
  parallel_for(n, nt, [&](i64 b, i64 e, int) {
    std::vector<float> ox, oy, oz, orr;
    for (i64 i = b; i < e; ++i) {
      if (!sasa_f[i]) continue;
      const float ax = coord[3 * i], ay = coord[3 * i + 1], az = coord[3 * i + 2];
      if (!std::isfinite(ax) || !std::isfinite(ay) || !std::isfinite(az)) continue;
      const float radius = radii[i], radius_sq = radius * radius;
      ox.clear(), oy.clear(), oz.clear(), orr.clear();
      int ijk[3];
      float a3[3] = {ax, ay, az};
      cidx(a3, ijk);
      for (i64 ci = ijk[0] - 1; ci <= ijk[0] + 1; ++ci) {
        if (ci < 0 || ci >= nc[0]) continue;
        for (i64 cj = ijk[1] - 1; cj <= ijk[1] + 1; ++cj) {
          if (cj < 0 || cj >= nc[1]) continue;
          for (i64 ck = ijk[2] - 1; ck <= ijk[2] + 1; ++ck) {
            if (ck < 0 || ck >= nc[2]) continue;
            i64 cell = (ci * nc[1] + cj) * nc[2] + ck;
            for (int32_t p = start[cell]; p < start[cell + 1]; ++p) {
              int32_t j = items[p];
              float x = coord[3 * (size_t)j], y = coord[3 * (size_t)j + 1], z = coord[3 * (size_t)j + 2];
              float adj_r = radii[j];
              float dx = x - ax, dy = y - ay, dz = z - az;
              float d2 = dx * dx + dy * dy + dz * dz;
              if (d2 != 0 && d2 < (adj_r + radius) * (adj_r + radius)) {
                ox.push_back(x), oy.push_back(y), oz.push_back(z), orr.push_back(adj_r * adj_r);
              }
            }
          }
        }
      }
      const size_t nrel = ox.size();
      int n_acc = point_number;
      size_t last = 0;
      for (i64 s = 0; s < np; ++s) {
        float px = sphere[3 * s] * radius + ax, py = sphere[3 * s + 1] * radius + ay, pz = sphere[3 * s + 2] * radius + az;
        auto blocked = [&](size_t k) {
          float dx = ox[k] - px, dy = oy[k] - py, dz = oz[k] - pz;
          return dx * dx + dy * dy + dz * dz < orr[k];
        };
        if (nrel == 0) continue;
        if (blocked(last)) {
          --n_acc;
          continue;
        }
        for (size_t k = 0; k < nrel; ++k) {
          if (k != last && blocked(k)) {
            --n_acc;
            last = k;
            break;
          }
        }
      }
      out[i] = area_per_point * (float)n_acc * radius_sq;
    }
  });
  return 0;
}

// ------------------------------------------------------------------------------------------
// hbond: candidate generation by cell list + biotite's geometric criteria
// ------------------------------------------------------------------------------------------
namespace {
struct HbResult {
  std::vector<i64> trip;  // 3 * T
  std::vector<u8> mask;   // M * T
  i64 T = 0, M = 0;
};
}  // namespace

// coord: [M][N][3] float32; box: [M][9] float32 or null.
// donor_h[nh] / donor_of_h[nh] are atom indices (ascending donor_h); acceptors ascending.
FJG_EXPORT void* fjg_hbond(const float* coord, i64 M, i64 N, const float* box, const i64* donor_h, const i64* donor_of_h,
                           i64 nh, const i64* acceptors, i64 na, float cutoff_dist, double cutoff_angle_rad, int nt,
                           i64* n_out) {
  auto* res = new HbResult();
  res->M = M;
  *n_out = 0;
  if (nh == 0 || na == 0 || M == 0) return res;
  // cell list of the donor hydrogens per model
  std::vector<CellList<float>*> cls(M, nullptr);
  std::vector<Box> boxes(M);
  std::vector<float> hc((size_t)nh * 3);
  for (i64 mi = 0; mi < M; ++mi) {
    for (i64 h = 0; h < nh; ++h)
      for (int j = 0; j < 3; ++j) hc[3 * h + j] = coord[(mi * N + donor_h[h]) * 3 + j];
    int err = 0;
    cls[mi] = cl_build<float>(hc.data(), nh, cutoff_dist, nullptr, nh, box ? box + 9 * mi : nullptr, &err);
    if (box) boxes[mi].set(box + 9 * mi);
    if (!cls[mi]) {
      for (auto* c : cls) delete c;
      return nullptr;
    }
  }
  std::vector<std::vector<i64>> trip_part(nt > 0 ? nt : 1);
  std::vector<std::vector<u8>> mask_part(nt > 0 ? nt : 1);
  std::vector<i64> bounds;
  const int T = nt > 0 ? nt : 1;
  std::vector<i64> chunk_begin(T + 1, 0);
  i64 chunk = (na + T - 1) / T;
  for (int t = 0; t <= T; ++t) chunk_begin[t] = std::min<i64>(na, t * chunk);
  std::vector<std::vector<i64>> part_t(T);
  std::vector<std::vector<u8>> part_m(T);
  std::vector<std::thread> th;
  const float ang_cut = (float)cutoff_angle_rad;
  (void)ang_cut;
  for (int t = 0; t < T; ++t) {
    th.emplace_back([&, t] {
      std::vector<int32_t> cand;
      std::vector<u8> ok((size_t)M);
      for (i64 ai = chunk_begin[t]; ai < chunk_begin[t + 1]; ++ai) {
        i64 acc = acceptors[ai];
        cand.clear();
        for (i64 mi = 0; mi < M; ++mi) {
          const float* q = coord + (mi * N + acc) * 3;
          cl_visit<float>(*cls[mi], q, 0.0f, 1, 1, [&](int32_t idx) { cand.push_back(idx); });
        }
        if (M > 1 || box) {
          // periodic copies map several ids to the same atom: make them unique
          std::sort(cand.begin(), cand.end());
          cand.erase(std::unique(cand.begin(), cand.end()), cand.end());
        } else {
          std::sort(cand.begin(), cand.end());
        }
        for (int32_t h : cand) {
          i64 hid = box ? (h % nh) : h;
          i64 don = donor_of_h[hid];
          if (don == acc) continue;
          bool any = false;
          for (i64 mi = 0; mi < M; ++mi) {
            const float* D = coord + (mi * N + don) * 3;
            const float* H = coord + (mi * N + donor_h[hid]) * 3;
            const float* A = coord + (mi * N + acc) * 3;
            float v1[3], v2[3], dd[3];
            float dv1[3] = {H[0] - D[0], H[1] - D[1], H[2] - D[2]};
            float dv2[3] = {H[0] - A[0], H[1] - A[1], H[2] - A[2]};
            float dv3[3] = {A[0] - H[0], A[1] - H[1], A[2] - H[2]};
            if (box) {
              boxes[mi].min_image(dv1, v1);
              boxes[mi].min_image(dv2, v2);
              boxes[mi].min_image(dv3, dd);
            } else {
              for (int j = 0; j < 3; ++j) v1[j] = dv1[j], v2[j] = dv2[j], dd[j] = dv3[j];
            }
            float n1 = std::sqrt(v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2]);
            float n2 = std::sqrt(v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2]);
            for (int j = 0; j < 3; ++j) v1[j] /= n1, v2[j] /= n2;
            float dot = v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2];
            float theta = std::acos(dot);
            float dist = std::sqrt(dd[0] * dd[0] + dd[1] * dd[1] + dd[2] * dd[2]);
            ok[mi] = ((double)theta > cutoff_angle_rad) && (dist <= cutoff_dist);
            any |= ok[mi];
          }
          if (any) {
            part_t[t].push_back(don);
            part_t[t].push_back(donor_h[hid]);
            part_t[t].push_back(acc);
            for (i64 mi = 0; mi < M; ++mi) part_m[t].push_back(ok[mi]);
          }
        }
      }
    });
  }
  for (auto& x : th) x.join();
  for (auto* c : cls) delete c;
  i64 total = 0;
  for (int t = 0; t < T; ++t) total += (i64)part_t[t].size() / 3;
  res->T = total;
  res->trip.reserve((size_t)total * 3);
  for (int t = 0; t < T; ++t) res->trip.insert(res->trip.end(), part_t[t].begin(), part_t[t].end());
  // mask is stored [M][T]
  res->mask.assign((size_t)M * total, 0);
  i64 col = 0;
  for (int t = 0; t < T; ++t) {
    i64 cnt = (i64)part_t[t].size() / 3;
    for (i64 c = 0; c < cnt; ++c)
      for (i64 mi = 0; mi < M; ++mi) res->mask[(size_t)mi * total + col + c] = part_m[t][(size_t)c * M + mi];
    col += cnt;
  }
  *n_out = total;
  return res;
}
FJG_EXPORT void fjg_hbond_get(void* h, i64* trip, u8* mask) {
  auto* r = (HbResult*)h;
  if (r->T) {
    std::memcpy(trip, r->trip.data(), sizeof(i64) * r->trip.size());
    std::memcpy(mask, r->mask.data(), r->mask.size());
  }
}
FJG_EXPORT void fjg_hbond_free(void* h) { delete (HbResult*)h; }

// ------------------------------------------------------------------------------------------
// token-wise coordinate copy by atom name (RFD4 copy_generated_coordinates_to_input)
// ------------------------------------------------------------------------------------------
// Inputs are interned ids (equal string <-> equal id across generated and input arrays).
// For every input token (ids in ascending order as np.unique gives) it classifies and copies:
//   case 1: single-atom atomized token: positional copy
//   case 2: same residue name and same atom-name set: copy by name
//   case 3: otherwise: copy matching names, flag extra input atoms (name absent in generated),
//           report the generated atoms with no input atom (missing)
// case_out: per input token (ascending id): 1/2/3, or negative on a contract violation
//   -1 token missing in generated, -2 case-1 generated token not single atom,
//   -3 duplicate-name count mismatch (numpy would raise on the masked assignment)
// missing_out receives pairs (input token rank, generated atom index); returns their count
// (capacity missing_cap; when exceeded the count is still returned).
FJG_EXPORT i64 fjg_copy_coords(const i64* gen_tok, const int32_t* gen_res, const int32_t* gen_name, const float* gen_coord,
                               i64 ng, const i64* in_tok, const int32_t* in_res, const int32_t* in_name,
                               const u8* in_atomize, float* in_coord, i64 ni, i64* n_tokens_out, int32_t* case_out,
                               u8* extra_out, i64* missing_out, i64 missing_cap) {
  // ranges per token via stable sort of atom indices by token id
  auto order_of = [](const i64* tok, i64 n) {
    std::vector<i64> o((size_t)n);
    std::iota(o.begin(), o.end(), 0);
    std::stable_sort(o.begin(), o.end(), [&](i64 a, i64 b) { return tok[a] < tok[b]; });
    return o;
  };
  std::vector<i64> go = order_of(gen_tok, ng), io = order_of(in_tok, ni);
  std::unordered_map<i64, std::pair<i64, i64>> grange;  // token -> [begin,end) in go
  for (i64 a = 0; a < ng;) {
    i64 b = a;
    while (b < ng && gen_tok[go[b]] == gen_tok[go[a]]) ++b;
    grange[gen_tok[go[a]]] = {a, b};
    a = b;
  }
  i64 rank = 0, nmiss = 0;
  std::memset(extra_out, 0, (size_t)ni);
  for (i64 a = 0; a < ni; ++rank) {
    i64 b = a;
    while (b < ni && in_tok[io[b]] == in_tok[io[a]]) ++b;
    const i64 tid = in_tok[io[a]];
    auto it = grange.find(tid);
    if (it == grange.end()) {
      case_out[rank] = -1;
      a = b;
      continue;
    }
    const i64 gb = it->second.first, ge = it->second.second;
    const i64 nin = b - a, ngen = ge - gb;
    const int32_t in_res0 = in_res[io[a]], gen_res0 = gen_res[go[gb]];
    // name -> list of generated atoms (in order) for this token
    // small tokens: linear scans are faster than hashing
    auto count_in_gen = [&](int32_t nm) {
      i64 c = 0;
      for (i64 q = gb; q < ge; ++q) c += gen_name[go[q]] == nm;
      return c;
    };
    auto count_in_in = [&](int32_t nm) {
      i64 c = 0;
      for (i64 q = a; q < b; ++q) c += in_name[io[q]] == nm;
      return c;
    };
    if (nin == 1 && in_atomize[io[a]]) {
      if (ngen != 1) {
        case_out[rank] = -2;
        a = b;
        continue;
      }
      for (int j = 0; j < 3; ++j) in_coord[3 * io[a] + j] = gen_coord[3 * go[gb] + j];
      case_out[rank] = 1;
      a = b;
      continue;
    }
    bool same_set = false;
    if (gen_res0 == in_res0) {
      same_set = true;
      for (i64 q = a; q < b && same_set; ++q) same_set = count_in_gen(in_name[io[q]]) > 0;
      for (i64 q = gb; q < ge && same_set; ++q) same_set = count_in_in(gen_name[go[q]]) > 0;
    }
    int status = same_set ? 2 : 3;
    // copy by name: the k-th input atom of a name receives the k-th generated atom of that name
    for (i64 q = a; q < b; ++q) {
      const int32_t nm = in_name[io[q]];
      i64 cg = count_in_gen(nm);
      if (cg == 0) continue;
      i64 ci = count_in_in(nm);
      if (ci != cg && cg != 1) {
        status = -3;
        break;
      }
      i64 kth = 0;
      for (i64 r = a; r < q; ++r) kth += in_name[io[r]] == nm;
      i64 pick = cg == 1 ? 0 : kth;
      i64 seen = 0;
      for (i64 r = gb; r < ge; ++r)
        if (gen_name[go[r]] == nm) {
          if (seen++ == pick) {
            for (int j = 0; j < 3; ++j) in_coord[3 * io[q] + j] = gen_coord[3 * go[r] + j];
            break;
          }
        }
    }
    if (status == 3) {
      for (i64 q = a; q < b; ++q)
        if (count_in_gen(in_name[io[q]]) == 0) extra_out[io[q]] = 1;
      // missing: generated atoms whose name has no input atom (np.setdiff1d: unique names)
      std::vector<int32_t> seen_names;
      for (i64 r = gb; r < ge; ++r) {
        int32_t nm = gen_name[go[r]];
        if (count_in_in(nm) == 0 && std::find(seen_names.begin(), seen_names.end(), nm) == seen_names.end()) {
          seen_names.push_back(nm);
          if (nmiss < missing_cap) {
            missing_out[2 * nmiss] = rank;
            missing_out[2 * nmiss + 1] = go[r];
          }
          ++nmiss;
        }
      }
    }
    case_out[rank] = status;
    a = b;
  }
  *n_tokens_out = rank;
  return nmiss;
}

// ------------------------------------------------------------------------------------------
// connected components of a bond list (biotite get_molecule_indices): labels are numbered in
// order of each molecule's lowest atom index
// ------------------------------------------------------------------------------------------
FJG_EXPORT i64 fjg_components(i64 n, const i64* bonds, i64 stride, i64 m, int32_t* label) {
  std::vector<int32_t> parent((size_t)n);
  std::iota(parent.begin(), parent.end(), 0);
  auto find = [&](int32_t x) {
    while (parent[x] != x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  };
  for (i64 b = 0; b < m; ++b) {
    i64 i = bonds[b * stride], j = bonds[b * stride + 1];
    if (i < 0 || j < 0 || i >= n || j >= n) return -1;
    int32_t a = find((int32_t)i), c = find((int32_t)j);
    if (a != c) {
      if (a < c) parent[c] = a; else parent[a] = c;  // the smaller index is the root
    }
  }
  std::vector<int32_t> id((size_t)n, -1);
  i64 count = 0;
  for (i64 i = 0; i < n; ++i) {
    int32_t r = find((int32_t)i);
    if (id[r] < 0) id[r] = (int32_t)count++;
    label[i] = id[r];
  }
  return count;
}
