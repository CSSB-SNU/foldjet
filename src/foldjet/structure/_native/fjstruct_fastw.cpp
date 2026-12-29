// foldjet/structure/_native/fjstruct_fastw.cpp
//
// Multi-threaded writers that read numpy buffers directly (UCS4 'U' arrays, int32, float32,
// float64, bool): the CIF atom_site loop rows and PDB ATOM/HETATM lines.  Rows are formatted
// independently, so the bytes never depend on the thread count.
//
//   fj_wr_format(cols, ncols, n, nt, &status) -> handle   (rows formatted into per-part buffers)
//   fj_wr_size(h), fj_wr_copy(h, out)                     (parallel join into a numpy buffer)
//   fj_wr_free(h)
//   fj_fast_write_pdb(...)                                (fixed-width lines straight into the output)
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

#include "fjstruct_pool.h"

namespace {

using fjpool::parallel;

struct WCol {
  int32_t kind;      // 0 string, 1 int32, 2 float32, 4 float64, 3 constant, 5 serial (row+1), 6 entity-from-chain,
                     // 7 ATOM/HETATM from bool
  int32_t decimals;
  int32_t width;     // string width in UCS4 units
  int32_t toklen;    // constant / null token length
  const void* data;
  const char* tok;   // constant text (kind 3) or the null token (kind 0)
};
static_assert(sizeof(WCol) == 32);

constexpr int kFail = 1;  // non-ASCII or over-long value: caller takes the general path

inline char* put_int(char* o, int64_t v) {
  char tmp[24];
  int n = 0;
  bool neg = v < 0;
  uint64_t u = neg ? static_cast<uint64_t>(-v) : static_cast<uint64_t>(v);
  do {
    tmp[n++] = static_cast<char>('0' + u % 10);
    u /= 10;
  } while (u);
  if (neg) *o++ = '-';
  while (n) *o++ = tmp[--n];
  return o;
}

const double kPow10[] = {1, 10, 100, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8};

// "%.{d}f" of a double (same rule as the older writer: near-ties go through snprintf).
inline char* put_fixed(char* o, double v, int d) {
  if (!(std::fabs(v) < 1e9) || d > 8) return o + snprintf(o, 40, "%.*f", d, v);
  double scaled = std::fabs(v) * kPow10[d];
  double fl = std::floor(scaled);
  double frac = scaled - fl;
  if (std::fabs(frac - 0.5) < 1e-6) return o + snprintf(o, 40, "%.*f", d, v);
  uint64_t q = static_cast<uint64_t>(fl) + (frac > 0.5 ? 1 : 0);
  bool neg = std::signbit(v);
  uint64_t ip = q / static_cast<uint64_t>(kPow10[d]);
  uint64_t fp = q % static_cast<uint64_t>(kPow10[d]);
  if (neg) *o++ = '-';
  o = put_int(o, static_cast<int64_t>(ip));
  if (d) {
    *o++ = '.';
    for (int i = d - 1; i >= 0; --i) {
      o[i] = static_cast<char>('0' + fp % 10);
      fp /= 10;
    }
    o += d;
  }
  return o;
}

// UCS4 -> ASCII bytes (NUL padded input); false on a code unit >= 128
inline bool narrow(const uint32_t* s, int w, char* out, int& n) {
  uint32_t orb = 0;
  int i = 0;
  for (; i < w; ++i) {
    uint32_t c = s[i];
    if (!c) break;
    orb |= c;
    out[i] = static_cast<char>(c);
  }
  n = i;
  return orb < 128;
}

inline bool starts_ci(const char* t, int n, const char* pre, int pl) {
  if (n < pl) return false;
  for (int i = 0; i < pl; ++i)
    if (static_cast<char>(tolower(static_cast<unsigned char>(t[i]))) != pre[i]) return false;
  return true;
}

// the CIF value token of text t (see foldjet.structure.io.cif_token); returns new write pointer
inline char* put_token(char* o, const char* t, int n) {
  bool needs = false;
  if (t[0] == '_' || t[0] == '#' || t[0] == '$' || t[0] == '\'' || t[0] == '"' || t[0] == '[' || t[0] == ']' ||
      t[0] == ';')
    needs = true;
  else if (n == 1 && (t[0] == '.' || t[0] == '?'))
    needs = true;
  else {
    for (int i = 0; i < n; ++i)
      if (t[i] == ' ' || t[i] == '\t' || t[i] == '\r' || t[i] == '\n') {
        needs = true;
        break;
      }
    if (!needs && n >= 5 &&
        (starts_ci(t, n, "data_", 5) || starts_ci(t, n, "loop_", 5) || starts_ci(t, n, "save_", 5) ||
         starts_ci(t, n, "stop_", 5) || starts_ci(t, n, "global_", 7)))
      needs = true;
  }
  if (!needs) {
    memcpy(o, t, n);
    return o + n;
  }
  if (!memchr(t, '\'', n)) {
    *o++ = '\'';
    memcpy(o, t, n);
    o += n;
    *o++ = '\'';
    return o;
  }
  if (!memchr(t, '"', n)) {
    *o++ = '"';
    memcpy(o, t, n);
    o += n;
    *o++ = '"';
    return o;
  }
  *o++ = '\n';
  *o++ = ';';
  memcpy(o, t, n);
  o += n;
  *o++ = '\n';
  *o++ = ';';
  return o;
}

struct Writer {
  std::vector<std::vector<char>> parts;
  std::vector<size_t> offset;  // exclusive prefix of part sizes
  size_t total = 0;
};

}  // namespace

extern "C" {

void* fj_wr_format(const WCol* cols, int ncols, size_t n, int nt, int* status) {
  *status = 0;
  auto w = std::make_unique<Writer>();
  // entity ids by first appearance of the chain string, computed once
  std::vector<int32_t> entity;
  for (int c = 0; c < ncols; ++c) {
    if (cols[c].kind != 6) continue;
    entity.resize(n);
    const uint32_t* ch = static_cast<const uint32_t*>(cols[c].data);
    int cw = cols[c].width;
    std::unordered_map<std::string, int32_t> ids;
    const uint32_t* prev = nullptr;
    int32_t prev_id = 0;
    for (size_t i = 0; i < n; ++i) {
      const uint32_t* cur = ch + i * cw;
      if (prev && memcmp(prev, cur, cw * 4) == 0) {
        entity[i] = prev_id;
        continue;
      }
      std::string key(reinterpret_cast<const char*>(cur), cw * 4);
      auto it = ids.find(key);
      if (it == ids.end()) it = ids.emplace(key, static_cast<int32_t>(ids.size()) + 1).first;
      prev = cur;
      prev_id = entity[i] = it->second;
    }
    break;
  }
  const size_t rows_per_part = 4096;
  size_t parts = std::max<size_t>(1, (n + rows_per_part - 1) / rows_per_part);
  w->parts.resize(parts);
  std::atomic<size_t> next{0};
  std::atomic<int> failed{0};
  parallel(std::max(1, std::min<int>(nt, static_cast<int>(parts))), [&](int) {
    std::vector<std::string> cache(ncols);
    std::vector<const uint32_t*> prevp(ncols, nullptr);
    for (;;) {
      size_t p = next.fetch_add(1);
      if (p >= parts || failed.load()) return;
      size_t a = p * rows_per_part, e = std::min(n, a + rows_per_part);
      std::vector<char>& out = w->parts[p];
      size_t cap = (e - a) * 256 + 1024;
      out.resize(cap);
      char* base = out.data();
      char* o = base;
      std::fill(prevp.begin(), prevp.end(), nullptr);
      for (size_t i = a; i < e; ++i) {
        if (static_cast<size_t>(o - base) + 64 * ncols + 2048 > out.size()) {
          size_t used = o - base;
          out.resize(out.size() * 2);
          base = out.data();
          o = base + used;
        }
        for (int c = 0; c < ncols; ++c) {
          const WCol& col = cols[c];
          if (c) *o++ = ' ';
          switch (col.kind) {
            case 0: {
              const uint32_t* s = static_cast<const uint32_t*>(col.data) + i * col.width;
              if (prevp[c] && memcmp(prevp[c], s, col.width * 4) == 0) {
                memcpy(o, cache[c].data(), cache[c].size());
                o += cache[c].size();
                break;
              }
              char tmp[1024];
              int len;
              if (col.width > 256 || !narrow(s, col.width, tmp, len)) {
                failed.store(1);
                return;
              }
              char* start = o;
              if (len == 0) {
                memcpy(o, col.tok, col.toklen);
                o += col.toklen;
              } else {
                if (static_cast<size_t>(o - base) + 2 * len + 16 > out.size()) {
                  size_t used = o - base, st = start - base;
                  out.resize(out.size() + 4 * len + 4096);
                  base = out.data();
                  o = base + used;
                  start = base + st;
                }
                o = put_token(o, tmp, len);
              }
              cache[c].assign(start, o - start);
              prevp[c] = s;
              break;
            }
            case 1: o = put_int(o, static_cast<const int32_t*>(col.data)[i]); break;
            case 2: o = put_fixed(o, static_cast<const float*>(col.data)[i], col.decimals); break;
            case 4: o = put_fixed(o, static_cast<const double*>(col.data)[i], col.decimals); break;
            case 3:
              memcpy(o, col.tok, col.toklen);
              o += col.toklen;
              break;
            case 5: o = put_int(o, static_cast<int64_t>(i) + 1); break;
            case 6: o = put_int(o, entity[i]); break;
            case 7:
              if (static_cast<const uint8_t*>(col.data)[i]) {
                memcpy(o, "HETATM", 6);
                o += 6;
              } else {
                memcpy(o, "ATOM", 4);
                o += 4;
              }
              break;
          }
        }
        *o++ = '\n';
      }
      out.resize(o - base);
    }
  });
  if (failed.load()) {
    *status = kFail;
    return nullptr;
  }
  w->offset.assign(parts + 1, 0);
  for (size_t p = 0; p < parts; ++p) w->offset[p + 1] = w->offset[p] + w->parts[p].size();
  w->total = w->offset[parts];
  return w.release();
}

size_t fj_wr_size(void* h) { return static_cast<Writer*>(h)->total; }

void fj_wr_copy(void* h, char* out, int nt) {
  auto* w = static_cast<Writer*>(h);
  size_t parts = w->parts.size();
  std::atomic<size_t> next{0};
  parallel(std::max(1, std::min<int>(nt, static_cast<int>(parts))), [&](int) {
    for (;;) {
      size_t p = next.fetch_add(1);
      if (p >= parts) return;
      memcpy(out + w->offset[p], w->parts[p].data(), w->parts[p].size());
    }
  });
}

void fj_wr_free(void* h) { delete static_cast<Writer*>(h); }

// PDB lines.  Strings are UCS4 [n, w*].  Returns 0, 1 (non-ASCII / over-long), 2 (a chain id
// longer than one character).  out holds n * 81 bytes (80 columns + newline per atom).
namespace {
inline void put_right(char* dst, int width, const char* s, int l) {
  if (l >= width) memcpy(dst, s, width);
  else memcpy(dst + (width - l), s, l);
}
}  // namespace

int fj_fast_write_pdb(size_t n, const float* xyz, const double* occ, const double* bfac, const int32_t* resid,
                      const uint32_t* name, int wn, const uint32_t* resn, int wr, const uint32_t* chain, int wc,
                      const uint32_t* ins, int wi, const uint32_t* elem, int we, const uint8_t* hetero, char* out,
                      int nt) {
  if (wn > 200 || wr > 200 || wc > 200 || wi > 200 || we > 200) return 1;
  size_t parts = std::max<size_t>(1, std::min<size_t>(nt, n / 2048 + 1));
  std::atomic<int> status{0};
  parallel(static_cast<int>(parts), [&](int t) {
    size_t a = n * t / parts, e = n * (t + 1) / parts;
    char nm[256], rn[256], ch[256], ic[256], el[256], num[48];
    int ln, lr, lc, li, le;
    for (size_t i = a; i < e; ++i) {
      if (!narrow(name + i * wn, wn, nm, ln) || !narrow(resn + i * wr, wr, rn, lr) ||
          !narrow(chain + i * wc, wc, ch, lc) || !narrow(ins + i * wi, wi, ic, li) ||
          !narrow(elem + i * we, we, el, le)) {
        status.store(1);
        return;
      }
      if (lc > 1) {
        status.store(2);
        return;
      }
      char* line = out + i * 81;
      memset(line, ' ', 80);
      line[80] = '\n';
      memcpy(line, hetero[i] ? "HETATM" : "ATOM  ", 6);
      char* q = put_int(num, (1 + static_cast<int64_t>(i)) % 100000);
      put_right(line + 6, 5, num, static_cast<int>(q - num));
      size_t start = (ln >= 4 || le >= 2) ? 12 : 13;
      memcpy(line + start, nm, std::min(ln, 4));
      int w = std::min(lr, 3);
      memcpy(line + 17 + (3 - w), rn, w);
      if (lc) line[21] = ch[0];
      int64_t rs = ((static_cast<int64_t>(resid[i]) % 10000) + 10000) % 10000;
      q = put_int(num, rs);
      put_right(line + 22, 4, num, static_cast<int>(q - num));
      if (li) line[26] = ic[0];
      for (int c = 0; c < 3; ++c) {
        q = put_fixed(num, xyz[3 * i + c], 3);
        put_right(line + 30 + 8 * c, 8, num, static_cast<int>(q - num));
      }
      q = put_fixed(num, occ[i], 2);
      put_right(line + 54, 6, num, static_cast<int>(q - num));
      q = put_fixed(num, bfac[i], 2);
      put_right(line + 60, 6, num, static_cast<int>(q - num));
      for (int k = 0; k < le; ++k) el[k] = static_cast<char>(toupper(static_cast<unsigned char>(el[k])));
      w = std::min(le, 2);
      memcpy(line + 76 + (2 - w), el, w);
    }
  });
  return status.load();
}

}  // extern "C"

// ------------------------------------------------------------------------------------------
// Loop rows of foldjet.data.featurise.cif.write from "\0"-joined column blobs (one Python
// str.join + encode per column is the only Python work).  Same layout as fj_cif_loop_rows:
// every value quoted by the writer's _quote rule, padded to its column's longest quoted value
// + 1, rows end with '\n'.  Rows have one fixed length, so threads write straight into place.
namespace {
inline bool word_char8(unsigned char c) {
  return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '.' || c == '?' || c == '-';
}
// 0 = no quote, 1 = '"', 2 = '\''
inline int quote8(const unsigned char* s, size_t n) {
  if (n == 0) return 1;
  bool plain = true;
  for (size_t i = 0; i < n; ++i)
    if (!word_char8(s[i])) {
      plain = false;
      break;
    }
  if (plain) return 0;
  auto starts = [&](const char* p, size_t m) {
    if (n < m) return false;
    for (size_t i = 0; i < m; ++i) {
      unsigned c = s[i];
      if (c >= 'A' && c <= 'Z') c += 32;
      if (c != static_cast<unsigned char>(p[i])) return false;
    }
    return true;
  };
  if (starts("data_", 5) || starts("loop_", 5) || starts("save_", 5) || starts("stop_", 5) || starts("global_", 7)) return 1;
  unsigned f = s[0];
  if (f == '_' || f == '#' || f == '$' || f == '[' || f == ']' || f == ';') return 1;
  for (size_t i = 0; i < n; ++i) {
    unsigned c = s[i];
    if (c == '"') return 2;
    if (c == '\'' || c == ' ' || c == '\t') return 1;
  }
  return 0;
}
struct ColInfo {
  const unsigned char* blob = nullptr;
  size_t len = 0;
  std::vector<uint32_t> off;  // nrows + 1 (end sentinel = len + 1)
  std::vector<uint8_t> q;
  size_t width = 0;
  bool ok = true;
};
struct Loop {
  std::vector<ColInfo> cols;
  size_t nrows = 0, rowlen = 0;
};
}  // namespace

extern "C" {
void* fj_cl_prepare(const char* const* blobs, const size_t* lens, int ncols, size_t nrows, int nt, int* status) {
  auto L = std::make_unique<Loop>();
  L->cols.resize(ncols);
  L->nrows = nrows;
  std::atomic<int> next{0};
  parallel(std::max(1, std::min(nt, ncols)), [&](int) {
    for (;;) {
      int c = next.fetch_add(1);
      if (c >= ncols) return;
      ColInfo& ci = L->cols[c];
      ci.blob = reinterpret_cast<const unsigned char*>(blobs[c]);
      ci.len = lens[c];
      if (ci.len >= (size_t(1) << 31)) {
        ci.ok = false;
        continue;
      }
      ci.off.assign(nrows + 1, 0);
      ci.q.assign(nrows, 0);
      uint8_t orb = 0;
      for (size_t i = 0; i < ci.len; ++i) orb |= ci.blob[i];
      if (orb & 0x80) {
        ci.ok = false;
        continue;
      }
      size_t pos = 0, r = 0, mx = 0;
      for (;;) {
        if (r >= nrows) {
          ci.ok = false;
          break;
        }
        const void* z = memchr(ci.blob + pos, 0, ci.len - pos);
        size_t e = z ? static_cast<const unsigned char*>(z) - ci.blob : ci.len;
        if (memchr(ci.blob + pos, '\n', e - pos)) {
          ci.ok = false;
          break;
        }
        ci.off[r] = static_cast<uint32_t>(pos);
        int q = quote8(ci.blob + pos, e - pos);
        ci.q[r] = static_cast<uint8_t>(q);
        size_t l = e - pos + (q ? 2 : 0);
        if (l > mx) mx = l;
        ++r;
        if (!z) break;
        pos = e + 1;
      }
      if (ci.ok && r != nrows) ci.ok = false;
      ci.off[nrows] = static_cast<uint32_t>(ci.len + 1);
      ci.width = mx + 1;
    }
  });
  *status = 0;
  size_t rl = 1;
  for (auto& c : L->cols) {
    if (!c.ok) *status = 1;
    rl += c.width;
  }
  if (*status) return nullptr;
  L->rowlen = rl;
  return L.release();
}
size_t fj_cl_size(void* h) {
  auto* L = static_cast<Loop*>(h);
  return L->nrows * L->rowlen;
}
void fj_cl_fill(void* h, char* out, int nt) {
  auto* L = static_cast<Loop*>(h);
  size_t n = L->nrows;
  size_t parts = std::max<size_t>(1, std::min<size_t>(nt, n / 2048 + 1));
  parallel(static_cast<int>(parts), [&](int t) {
    size_t a = n * t / parts, e = n * (t + 1) / parts;
    for (size_t r = a; r < e; ++r) {
      char* o = out + r * L->rowlen;
      for (auto& c : L->cols) {
        size_t st = c.off[r], en = c.off[r + 1] - 1;
        char* s0 = o;
        int q = c.q[r];
        if (q) *o++ = q == 1 ? '"' : '\'';
        memcpy(o, c.blob + st, en - st);
        o += en - st;
        if (q) *o++ = q == 1 ? '"' : '\'';
        size_t used = o - s0;
        if (used < c.width) memset(o, ' ', c.width - used);
        o = s0 + c.width;
      }
      *o = '\n';
    }
  });
}
void fj_cl_free(void* h) { delete static_cast<Loop*>(h); }
}  // extern "C"

// ------------------------------------------------------------------------------------------
// File output: threads pwrite their share straight from the buffers (no join, no Python write).
namespace {
bool pwrite_all(int fd, const char* p, size_t n, size_t off) {
  while (n) {
    ssize_t w = pwrite(fd, p, n, static_cast<off_t>(off));
    if (w < 0) return false;
    p += w;
    n -= static_cast<size_t>(w);
    off += static_cast<size_t>(w);
  }
  return true;
}
}  // namespace

extern "C" {
// pieces: prefix, the formatted parts of `h` (may be null), suffix.  Returns 0 or errno.
int fj_wr_save(void* h, const char* path, const char* pre, size_t plen, const char* suf, size_t slen, int nt) {
  auto* w = static_cast<Writer*>(h);
  int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0666);
  if (fd < 0) return errno ? errno : 1;
  size_t total = plen + w->total + slen;
  if (ftruncate(fd, static_cast<off_t>(total)) != 0) {
    int e = errno;
    close(fd);
    return e ? e : 1;
  }
  std::atomic<int> bad{0};
  size_t parts = w->parts.size();
  std::atomic<size_t> next{0};
  parallel(std::max(1, std::min<int>(nt, static_cast<int>(parts + 1))), [&](int) {
    for (;;) {
      size_t p = next.fetch_add(1);
      if (p > parts) return;
      bool ok = true;
      if (p == parts) {
        ok = pwrite_all(fd, pre, plen, 0) && pwrite_all(fd, suf, slen, plen + w->total);
      } else {
        ok = pwrite_all(fd, w->parts[p].data(), w->parts[p].size(), plen + w->offset[p]);
      }
      if (!ok) bad.store(1);
    }
  });
  close(fd);
  return bad.load();
}

// the concatenation of `n` buffers into a file
int fj_file_write(const char* path, const char* const* bufs, const size_t* lens, int n, int nt) {
  int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0666);
  if (fd < 0) return errno ? errno : 1;
  const size_t piece = 4u << 20;
  std::vector<size_t> start(n + 1, 0);
  for (int i = 0; i < n; ++i) start[i + 1] = start[i] + lens[i];
  if (ftruncate(fd, static_cast<off_t>(start[n])) != 0) {
    int e = errno;
    close(fd);
    return e ? e : 1;
  }
  std::vector<std::pair<int, size_t>> jobs;  // (buffer, offset within it)
  for (int i = 0; i < n; ++i)
    for (size_t o = 0; o < lens[i]; o += piece) jobs.emplace_back(i, o);
  std::atomic<size_t> next{0};
  std::atomic<int> bad{0};
  parallel(std::max(1, std::min<int>(nt, static_cast<int>(jobs.size()))), [&](int) {
    for (;;) {
      size_t j = next.fetch_add(1);
      if (j >= jobs.size()) return;
      int i = jobs[j].first;
      size_t o = jobs[j].second, len = std::min(piece, lens[i] - o);
      if (!pwrite_all(fd, bufs[i] + o, len, start[i] + o)) bad.store(1);
    }
  });
  close(fd);
  return bad.load();
}
}  // extern "C"
