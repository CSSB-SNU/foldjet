// foldjet/structure/_native/fjstruct_fast.cpp
//
// One-call, multi-threaded atom-table readers (mmCIF atom_site loop, PDB ATOM/HETATM records).
//
//   scan : mmap the file, locate the loop, split the data region into line-aligned blocks that
//          std::thread workers (a persistent pool) tokenise and convert independently into
//          per-block row arrays; model window and "first altloc" filtering decided here.
//   fill : write the kept rows straight into numpy-owned buffers (UCS4 fixed-width strings,
//          float32 xyz, float64 occupancy / b-factor, int32 ids), again split over threads.
//
// Results never depend on the thread count: blocks are cut at fixed byte positions and
// merged in file order, no hashing or interning is involved.  Anything unusual (text fields,
// rows whose token count differs from the column count, non-numbers, non-ASCII, several data
// blocks before atom_site, ...) returns a status != 0 and the caller takes the general path.
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <climits>
#include <cmath>
#include <strings.h>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "fjstruct_pool.h"

namespace fjfast {

struct Timer {
  bool on = getenv("FOLDJET_IO_TIMING") != nullptr;
  std::chrono::steady_clock::time_point t = std::chrono::steady_clock::now();
  void lap(const char* what) {
    if (!on) return;
    auto n = std::chrono::steady_clock::now();
    fprintf(stderr, "[fjio] %-10s %8.3f ms\n", what, std::chrono::duration<double, std::milli>(n - t).count());
    t = n;
  }
};

using fjpool::parallel;

// ------------------------------------------------------------------ rows
enum { S_ELEM = 0, S_ATOM, S_RESN, S_CHAIN, S_INS, S_ALT, NSTR };

struct Row {
  uint32_t off[NSTR];
  uint8_t len[NSTR];
  uint8_t hetero;
  uint8_t pad_;
  float xyz[3];
  double occ, bfac;
  int32_t resid, model;
};

struct Block {
  std::vector<Row> rows;
  int status = 0;          // 0 ok, 1 fallback
  bool terminated = false;  // loop terminator found in this block (CIF)
  std::vector<uint32_t> endmdl;  // PDB: row count before each ENDMDL
  uint8_t maxlen[NSTR] = {0};
  bool alt_present = false;
  bool nonascii = false;
  int32_t first_model = 0;
  bool model_uniform = true;
};

struct Handle {
  const char* base = nullptr;
  size_t size = 0;
  bool mapped = false;
  std::vector<Block> blocks;
  size_t nblocks_used = 0;
  std::vector<size_t> bstart;  // global row index of each used block's first row
  size_t total = 0;
  size_t w0 = 0, w1 = 0;  // model window (global row indices)
  std::vector<uint32_t> keep;  // global row indices kept after altloc filtering (if filtered)
  bool filtered = false;
  size_t n_out = 0;
  int width[NSTR] = {1, 1, 1, 1, 1, 1};
  ~Handle() {
    if (mapped && base) munmap(const_cast<char*>(base), size);
  }
};

// ------------------------------------------------------------------ number parsing
inline bool parse_double_slow(const char* p, size_t n, double& out) {
  while (n && (*p == ' ' || *p == '\t')) ++p, --n;
  while (n && (p[n - 1] == ' ' || p[n - 1] == '\t')) --n;
  if (n && p[n - 1] == ')') {
    const char* o = static_cast<const char*>(memchr(p, '(', n));
    if (o) n = o - p;
  }
  if (n && *p == '+') ++p, --n;
  if (!n) return false;
  auto r = std::from_chars(p, p + n, out);
  return r.ec == std::errc() && r.ptr == p + n;
}

static const double kP10[] = {1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11,
                              1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18};

// "-12.345": integer mantissa < 2^53 divided by an exact power of ten is correctly rounded
// (Clinger); everything else goes to from_chars.
inline bool parse_double(const char* p, size_t n, double& out) {
  const char* s = p;
  const char* e = p + n;
  bool neg = false;
  if (s < e && (*s == '-' || *s == '+')) neg = (*s++ == '-');
  uint64_t m = 0;
  int nd = 0, frac = 0;
  const char* q = s;
  while (q < e && static_cast<unsigned>(*q - '0') < 10) m = m * 10 + (*q++ - '0'), ++nd;
  if (q < e && *q == '.') {
    ++q;
    while (q < e && static_cast<unsigned>(*q - '0') < 10) m = m * 10 + (*q++ - '0'), ++nd, ++frac;
  }
  if (q == e && nd > 0 && nd <= 15) {
    double v = static_cast<double>(m);
    if (frac) v /= kP10[frac];
    out = neg ? -v : v;
    return true;
  }
  return parse_double_slow(p, n, out);
}

inline bool parse_int(const char* p, size_t n, int32_t& out) {
  const char* s = p;
  const char* e = p + n;
  bool neg = false;
  if (s < e && (*s == '-' || *s == '+')) neg = (*s++ == '-');
  if (s == e || e - s > 9) {
    if (s == e) return false;
    int64_t v;
    while (n && (*p == ' ' || *p == '\t')) ++p, --n;
    while (n && (p[n - 1] == ' ' || p[n - 1] == '\t')) --n;
    if (n && *p == '+') ++p, --n;
    auto r = std::from_chars(p, p + n, v);
    if (r.ec != std::errc() || r.ptr != p + n) return false;
    out = static_cast<int32_t>(v);
    return true;
  }
  int32_t v = 0;
  for (; s < e; ++s) {
    unsigned d = static_cast<unsigned>(*s - '0');
    if (d >= 10) {
      int64_t w;
      while (n && (*p == ' ' || *p == '\t')) ++p, --n;
      while (n && (p[n - 1] == ' ' || p[n - 1] == '\t')) --n;
      if (n && *p == '+') ++p, --n;
      if (!n) return false;
      auto r = std::from_chars(p, p + n, w);
      if (r.ec != std::errc() || r.ptr != p + n) return false;
      out = static_cast<int32_t>(w);
      return true;
    }
    v = v * 10 + static_cast<int32_t>(d);
  }
  out = neg ? -v : v;
  return true;
}

inline bool is_null_text(const char* p, size_t n) { return n == 1 && (*p == '?' || *p == '.'); }

// ------------------------------------------------------------------ CIF block parsing
enum Role : uint8_t { R_NONE = 0, R_GROUP, R_ELEM, R_ATOM, R_RESN, R_CHAIN, R_INS, R_ALT, R_X, R_Y, R_Z, R_OCC, R_B, R_RESID, R_MODEL };

struct CifLayout {
  int ncols = 0;
  uint8_t role[128];
  bool has_occ = false, has_b = false, has_model = false, has_alt = false, has_ins = false;
};

inline bool ieq(const char* a, size_t an, const char* b) {
  size_t bn = strlen(b);
  if (an != bn) return false;
  for (size_t i = 0; i < an; ++i)
    if (tolower(static_cast<unsigned char>(a[i])) != tolower(static_cast<unsigned char>(b[i]))) return false;
  return true;
}

inline bool reserved_word(const char* p, size_t n) {
  if (n < 5) return false;
  char c = static_cast<char>(tolower(static_cast<unsigned char>(p[0])));
  if (c == 'l') return n == 5 && strncasecmp(p, "loop_", 5) == 0;
  if (c == 'd') return strncasecmp(p, "data_", 5) == 0;
  if (c == 's') return strncasecmp(p, "save_", 5) == 0 || (n == 5 && strncasecmp(p, "stop_", 5) == 0);
  if (c == 'g') return n == 7 && strncasecmp(p, "global_", 7) == 0;
  return false;
}

// Parse the lines of [a, e) (line aligned).  Sets blk.terminated when a tag / reserved word
// starts a line.  status 1 on anything the fast path does not take.
void cif_block(const char* base, size_t a, size_t e, const CifLayout& L, Block& blk) {
  const char* p = base + a;
  const char* end = base + e;
  const int nc = L.ncols;
  blk.rows.reserve((e - a) / (static_cast<size_t>(nc) * 2) + 1);
  const char* fb[128];
  uint32_t fl[128];
  while (p < end) {
    const char* nlp = static_cast<const char*>(memchr(p, '\n', end - p));
    const char* le = nlp ? nlp : end;
    const char* next = nlp ? nlp + 1 : end;
    const char* q = p;
    // skip leading blanks
    while (q < le && (*q == ' ' || *q == '\t' || *q == '\r')) ++q;
    if (q == le) {
      p = next;
      continue;
    }
    char c0 = *q;
    if (c0 == '#') {
      p = next;
      continue;
    }
    if (c0 == '_') {
      blk.terminated = true;
      return;
    }
    if (c0 == ';') {
      blk.status = 1;
      return;
    }
    if (c0 == '\'' || c0 == '"') {
    } else if (c0 == 'l' || c0 == 'L' || c0 == 'd' || c0 == 'D' || c0 == 's' || c0 == 'S' || c0 == 'g' || c0 == 'G') {
      const char* t = q;
      while (t < le && *t != ' ' && *t != '\t' && *t != '\r') ++t;
      if (reserved_word(q, t - q)) {
        blk.terminated = true;
        return;
      }
    }
    // split into fields
    int k = 0;
    while (true) {
      while (q < le && (*q == ' ' || *q == '\t' || *q == '\r')) ++q;
      if (q >= le) break;
      if (k >= nc) {
        blk.status = 1;
        return;
      }
      char c = *q;
      if (c == '\'' || c == '"') {
        const char* s = q + 1;
        const char* x = s;
        for (;;) {
          x = static_cast<const char*>(memchr(x, c, le - x));
          if (!x) {
            blk.status = 1;
            return;
          }
          if (x + 1 >= le || x[1] == ' ' || x[1] == '\t' || x[1] == '\r') break;
          ++x;
        }
        fb[k] = s;
        fl[k] = static_cast<uint32_t>(x - s) | 0x80000000u;  // quoted: never a null marker
        q = x + 1;
      } else {
        if (c == '#' || c == ';' || c == '_') {
          blk.status = 1;
          return;
        }
        const char* s = q;
        while (q < le && *q != ' ' && *q != '\t' && *q != '\r') ++q;
        if (reserved_word(s, q - s) || *s == '[' || *s == '{') {
          blk.status = 1;
          return;
        }
        fb[k] = s;
        fl[k] = static_cast<uint32_t>(q - s);
      }
      ++k;
    }
    if (k != nc) {
      blk.status = 1;
      return;
    }
    Row r;
    memset(&r, 0, sizeof r);
    r.occ = 1.0;
    r.bfac = 0.0;
    r.model = 1;
    r.xyz[0] = r.xyz[1] = r.xyz[2] = 0.f;
    bool ok = true;
    for (int j = 0; j < nc; ++j) {
      uint8_t role = L.role[j];
      if (role == R_NONE) continue;
      const char* s = fb[j];
      uint32_t lenf = fl[j];
      uint32_t len = lenf & 0x7fffffffu;
      bool quoted = lenf & 0x80000000u;
      if (role <= R_ALT) {
        if (len > 255) {
          blk.status = 1;
          return;
        }
        if (role == R_GROUP) {
          r.hetero = (len == 6 && memcmp(s, "HETATM", 6) == 0);
          continue;
        }
        int si = role == R_ELEM ? S_ELEM : role == R_ATOM ? S_ATOM : role == R_RESN ? S_RESN : role == R_CHAIN ? S_CHAIN : role == R_INS ? S_INS : S_ALT;
        r.off[si] = static_cast<uint32_t>(s - base);
        r.len[si] = static_cast<uint8_t>(len);
        uint32_t wl = len;
        if (si == S_INS && !quoted && is_null_text(s, len)) wl = 0;
        if (si == S_INS && quoted && false) wl = len;
        if (si != S_ALT && wl > blk.maxlen[si]) blk.maxlen[si] = static_cast<uint8_t>(wl);
        if (si == S_ALT && !(len == 0 || is_null_text(s, len) || (len == 1 && *s == ' '))) blk.alt_present = true;
        continue;
      }
      bool isnull = !quoted && is_null_text(s, len);
      double v;
      switch (role) {
        case R_X:
        case R_Y:
        case R_Z:
          if (isnull) v = NAN;
          else if (!parse_double(s, len, v)) ok = false;
          r.xyz[role - R_X] = static_cast<float>(v);
          break;
        case R_OCC:
          r.occ = (isnull || !parse_double(s, len, v)) ? 1.0 : v;
          break;
        case R_B:
          r.bfac = (isnull || !parse_double(s, len, v)) ? 0.0 : v;
          break;
        case R_RESID:
          if (isnull) r.resid = -1;
          else if (!parse_int(s, len, r.resid)) ok = false;
          break;
        case R_MODEL:
          if (isnull) r.model = 1;
          else if (!parse_int(s, len, r.model)) ok = false;
          break;
        default: break;
      }
    }
    if (!ok) {
      blk.status = 1;
      return;
    }
    if (blk.rows.empty()) blk.first_model = r.model;
    else if (r.model != blk.first_model) blk.model_uniform = false;
    blk.rows.push_back(r);
    p = next;
  }
}

// ------------------------------------------------------------------ PDB block parsing
inline void pdb_span(const char* base, const char* line, size_t ll, size_t a, size_t b, uint32_t& off, uint8_t& len, size_t& l) {
  if (a >= ll) {
    off = static_cast<uint32_t>(line - base);
    len = 0;
    l = 0;
    return;
  }
  if (b > ll) b = ll;
  while (a < b && line[a] == ' ') ++a;
  while (b > a && line[b - 1] == ' ') --b;
  off = static_cast<uint32_t>(line + a - base);
  l = b - a;
  len = static_cast<uint8_t>(l);
}

void pdb_block(const char* base, size_t a, size_t e, Block& blk) {
  const char* p = base + a;
  const char* end = base + e;
  blk.rows.reserve((e - a) / 78 + 1);
  while (p < end) {
    const char* nlp = static_cast<const char*>(memchr(p, '\n', end - p));
    const char* le = nlp ? nlp : end;
    const char* next = nlp ? nlp + 1 : end;
    size_t ll = le - p;
    if (ll && p[ll - 1] == '\r') --ll;
    if (ll >= 6) {
      bool atom = memcmp(p, "ATOM  ", 6) == 0, het = memcmp(p, "HETATM", 6) == 0;
      if (atom || het) {
        Row r;
        memset(&r, 0, sizeof r);
        r.hetero = het;
        size_t l;
        pdb_span(base, p, ll, 12, 16, r.off[S_ATOM], r.len[S_ATOM], l);
        pdb_span(base, p, ll, 16, 17, r.off[S_ALT], r.len[S_ALT], l);
        pdb_span(base, p, ll, 17, 21 > ll ? ll : 20, r.off[S_RESN], r.len[S_RESN], l);
        pdb_span(base, p, ll, 21, 22, r.off[S_CHAIN], r.len[S_CHAIN], l);
        pdb_span(base, p, ll, 26, 27, r.off[S_INS], r.len[S_INS], l);
        pdb_span(base, p, ll, 76, 78, r.off[S_ELEM], r.len[S_ELEM], l);
        for (int s = 0; s < NSTR; ++s) {
          if (s == S_ALT) continue;
          size_t wl = r.len[s];
          if (s == S_INS && is_null_text(base + r.off[s], wl)) wl = 0;
          if (wl > blk.maxlen[s]) blk.maxlen[s] = static_cast<uint8_t>(wl);
        }
        {
          const char* ap = base + r.off[S_ALT];
          size_t al = r.len[S_ALT];
          if (!(al == 0 || is_null_text(ap, al) || (al == 1 && *ap == ' '))) blk.alt_present = true;
        }
        uint32_t o;
        uint8_t lenb;
        double v;
        const char* t;
        pdb_span(base, p, ll, 22, 26, o, lenb, l);
        if (!parse_int(base + o, l, r.resid)) {
          blk.status = 1;
          return;
        }
        for (int c = 0; c < 3; ++c) {
          pdb_span(base, p, ll, 30 + 8 * c, 38 + 8 * c, o, lenb, l);
          t = base + o;
          if (!parse_double(t, l, v)) {
            blk.status = 1;
            return;
          }
          r.xyz[c] = static_cast<float>(v);
        }
        pdb_span(base, p, ll, 54, 60, o, lenb, l);
        r.occ = parse_double(base + o, l, v) ? v : 1.0;
        pdb_span(base, p, ll, 60, 66, o, lenb, l);
        r.bfac = parse_double(base + o, l, v) ? v : 0.0;
        r.model = 1;
        blk.rows.push_back(r);
      } else if (memcmp(p, "ENDMDL", 6) == 0) {
        blk.endmdl.push_back(static_cast<uint32_t>(blk.rows.size()));
      }
    }
    p = next;
  }
}

// ------------------------------------------------------------------ helpers
inline size_t line_boundary(const char* base, size_t n, size_t pos, size_t lo) {
  // first line start >= pos (pos itself when the previous byte is a newline)
  if (pos <= lo) return lo;
  if (pos >= n) return n;
  const void* nl = memchr(base + pos - 1, '\n', n - (pos - 1));
  return nl ? static_cast<size_t>(static_cast<const char*>(nl) - base) + 1 : n;
}

const char* find_pattern(const char* base, size_t n, const char* pat, int nt) {
  size_t pl = strlen(pat);
  size_t head = std::min<size_t>(n, 4u << 20);
  const void* h = memmem(base, head, pat, pl);
  if (h) return static_cast<const char*>(h);
  if (head >= n) return nullptr;
  const size_t slice = 4u << 20;
  size_t nslices = (n - head + slice - 1) / slice;
  std::atomic<size_t> next{0}, best{SIZE_MAX};
  parallel(nt, [&](int) {
    for (;;) {
      size_t s = next.fetch_add(1);
      if (s >= nslices) return;
      size_t a = head + s * slice;
      if (a > best.load()) return;
      size_t e = std::min(n, a + slice + pl - 1);
      const void* r = memmem(base + a, e - a, pat, pl);
      if (r) {
        size_t off = static_cast<const char*>(r) - base;
        size_t cur = best.load();
        while (off < cur && !best.compare_exchange_weak(cur, off)) {
        }
        return;
      }
    }
  });
  size_t b = best.load();
  return b == SIZE_MAX ? nullptr : base + b;
}

// Row locator over the blocks: global row index -> Row.
struct Cursor {
  const Handle* h;
  size_t b = 0;
  explicit Cursor(const Handle* hh) : h(hh) {}
  const Row& at(size_t g) {
    if (!(g >= h->bstart[b] && g < h->bstart[b] + h->blocks[b].rows.size())) {
      b = std::upper_bound(h->bstart.begin(), h->bstart.begin() + h->nblocks_used, g) - h->bstart.begin() - 1;
      while (h->blocks[b].rows.empty()) ++b;  // zero-row blocks share a start with the next
      if (!(g >= h->bstart[b] && g < h->bstart[b] + h->blocks[b].rows.size())) {
        // search forward over empty blocks
        while (g >= h->bstart[b] + h->blocks[b].rows.size()) ++b;
      }
    }
    return h->blocks[b].rows[g - h->bstart[b]];
  }
};

inline bool alt_null(const char* p, size_t n) { return n == 0 || is_null_text(p, n) || (n == 1 && *p == ' '); }
inline bool alnum_text(const char* p, size_t n) {
  if (!n) return false;
  for (size_t i = 0; i < n; ++i)
    if (!isalnum(static_cast<unsigned char>(p[i]))) return false;
  return true;
}
inline bool ins_eq(const char* base, const Row& a, const Row& b) {
  size_t la = a.len[S_INS], lb = b.len[S_INS];
  const char* pa = base + a.off[S_INS];
  const char* pb = base + b.off[S_INS];
  if (is_null_text(pa, la)) la = 0;
  if (is_null_text(pb, lb)) lb = 0;
  return la == lb && memcmp(pa, pb, la) == 0;
}
inline bool str_eq(const char* base, const Row& a, const Row& b, int s) {
  return a.len[s] == b.len[s] && memcmp(base + a.off[s], base + b.off[s], a.len[s]) == 0;
}

// ------------------------------------------------------------------ finalise (model window, altloc, widths)
// Returns 0 ok, 1 fallback.
int finalise(Handle& h, int model, bool altloc_first, bool kind_cif, size_t cut_rows) {
  size_t nb = h.nblocks_used;
  h.bstart.assign(nb + 1, 0);
  for (size_t b = 0; b < nb; ++b) h.bstart[b + 1] = h.bstart[b] + h.blocks[b].rows.size();
  h.total = h.bstart[nb];
  if (kind_cif) {
    bool uniform = true;
    int32_t m0 = 0;
    bool seen = false;
    for (size_t b = 0; b < nb; ++b) {
      if (h.blocks[b].rows.empty()) continue;
      if (!h.blocks[b].model_uniform) uniform = false;
      if (!seen) m0 = h.blocks[b].first_model, seen = true;
      else if (h.blocks[b].first_model != m0) uniform = false;
    }
    h.w0 = 0;
    h.w1 = h.total;
    if (!(uniform && model == 1)) {
      // models in order of first appearance
      std::vector<int32_t> distinct;
      std::vector<size_t> first;
      Cursor cur(&h);
      for (size_t g = 0; g < h.total; ++g) {
        int32_t m = cur.at(g).model;
        if (std::find(distinct.begin(), distinct.end(), m) == distinct.end()) {
          distinct.push_back(m);
          first.push_back(g);
        }
      }
      long count = static_cast<long>(distinct.size());
      long wanted = model < 0 ? count + model + 1 : model;
      if (wanted < 1 || wanted > count) return 1;
      h.w0 = first[wanted - 1];
      h.w1 = wanted < count ? first[wanted] : h.total;
    }
  } else {
    h.w0 = 0;
    h.w1 = cut_rows;
  }
  // widths over the window (before any altloc filtering)
  if (h.w0 == 0 && h.w1 == h.total) {
    for (size_t b = 0; b < nb; ++b)
      for (int s = 0; s < NSTR; ++s) h.width[s] = std::max<int>(h.width[s], h.blocks[b].maxlen[s]);
  } else {
    Cursor cur(&h);
    for (size_t g = h.w0; g < h.w1; ++g) {
      const Row& r = cur.at(g);
      for (int s = 0; s < NSTR; ++s) {
        if (s == S_ALT) continue;
        int l = r.len[s];
        if (s == S_INS && is_null_text(h.base + r.off[s], l)) l = 0;
        h.width[s] = std::max(h.width[s], l);
      }
    }
  }
  h.n_out = h.w1 - h.w0;
  bool alt_any = false;
  for (size_t b = 0; b < nb; ++b) alt_any = alt_any || h.blocks[b].alt_present;
  if (altloc_first && alt_any && h.n_out) {
    std::vector<uint8_t> keepm(h.n_out, 1);
    Cursor cur(&h);
    const char* base = h.base;
    size_t s = h.w0;
    Cursor cur2(&h);
    while (s < h.w1) {
      const Row& r0 = cur.at(s);
      size_t e = s + 1;
      while (e < h.w1) {
        const Row& r = cur2.at(e);
        if (!(str_eq(base, r, r0, S_CHAIN) && r.resid == r0.resid && ins_eq(base, r, r0) && str_eq(base, r, r0, S_RESN))) break;
        ++e;
      }
      const Row* first = nullptr;
      Cursor c3(&h);
      for (size_t i = s; i < e; ++i) {
        const Row& r = c3.at(i);
        if (alnum_text(base + r.off[S_ALT], r.len[S_ALT])) {
          first = &r;
          break;
        }
      }
      Cursor c4(&h);
      for (size_t i = s; i < e; ++i) {
        const Row& r = c4.at(i);
        bool isnull = alt_null(base + r.off[S_ALT], r.len[S_ALT]);
        keepm[i - h.w0] = isnull || (first && str_eq(base, r, *first, S_ALT));
      }
      s = e;
    }
    size_t kept = 0;
    for (size_t i = 0; i < h.n_out; ++i) kept += keepm[i];
    if (kept != h.n_out) {
      h.keep.reserve(kept);
      for (size_t i = 0; i < h.n_out; ++i)
        if (keepm[i]) h.keep.push_back(static_cast<uint32_t>(h.w0 + i));
      h.filtered = true;
      h.n_out = kept;
    }
  }
  return 0;
}

}  // namespace fjfast

// =====================================================================================
//                                       C ABI
// =====================================================================================
using namespace fjfast;

extern "C" {

// kind 0: mmCIF atom_site, 1: PDB.  path (or bytes+nbytes).  status 0 ok.
void* fj_fast_read(const char* path, const char* bytes, size_t nbytes, int kind, int nt, int model, int author,
                   int altloc_first, int* status) {
  *status = 1;
  Timer tm;
  auto h = std::make_unique<Handle>();
  if (path) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return nullptr;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
      close(fd);
      return nullptr;
    }
    void* m = mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m == MAP_FAILED) return nullptr;
    h->base = static_cast<const char*>(m);
    h->size = st.st_size;
    h->mapped = true;
  } else {
    h->base = bytes;
    h->size = nbytes;
  }
  const char* base = h->base;
  const size_t n = h->size;
  if (n >= (size_t(1) << 32) - 4096) return nullptr;
  if (nt < 1) nt = 1;
  size_t d0 = 0;
  CifLayout L;
  if (kind == 0) {
    const char* hit = find_pattern(base, n, "\n_atom_site.", nt);
    if (!hit) return nullptr;
    size_t H = hit - base;
    // preceded by a "loop_" line
    size_t ls = H;  // H is the '\n' ending the previous line
    size_t lb = ls;
    while (lb > 0 && base[lb - 1] != '\n') --lb;
    const char* lp = base + lb;
    size_t ll = ls - lb;
    while (ll && (lp[ll - 1] == ' ' || lp[ll - 1] == '\r' || lp[ll - 1] == '\t')) --ll;
    if (!(ll == 5 && strncasecmp(lp, "loop_", 5) == 0)) return nullptr;
    // only one data block before it
    {
      int blocks = (n >= 5 && strncasecmp(base, "data_", 5) == 0) ? 1 : 0;
      const char* q = base;
      const char* lim = base + H;
      while (q < lim) {
        const void* r = memmem(q, lim - q, "\ndata_", 6);
        if (!r) break;
        ++blocks;
        q = static_cast<const char*>(r) + 6;
      }
      if (blocks > 1) return nullptr;
    }
    // tag lines
    std::vector<std::string> tags;
    size_t pos = H + 1;
    while (pos < n) {
      if (base[pos] == '#') {  // comment between tags
        const void* nl = memchr(base + pos, '\n', n - pos);
        pos = nl ? static_cast<const char*>(nl) - base + 1 : n;
        continue;
      }
      if (base[pos] != '_') break;
      size_t t = pos;
      while (t < n && base[t] != ' ' && base[t] != '\t' && base[t] != '\r' && base[t] != '\n') ++t;
      if (t - pos < 12 || strncasecmp(base + pos, "_atom_site.", 11) != 0) return nullptr;
      tags.emplace_back(base + pos + 11, t - pos - 11);
      const void* nl = memchr(base + t, '\n', n - t);
      pos = nl ? static_cast<const char*>(nl) - base + 1 : n;
    }
    d0 = pos;
    if (tags.empty() || tags.size() > 128) return nullptr;
    L.ncols = static_cast<int>(tags.size());
    memset(L.role, R_NONE, sizeof L.role);
    auto find = [&](const char* name) {
      for (size_t i = 0; i < tags.size(); ++i)
        if (ieq(tags[i].data(), tags[i].size(), name)) return static_cast<int>(i);
      return -1;
    };
    auto pick = [&](const char* a, const char* b) {
      int i = find(a);
      return i >= 0 ? i : find(b);
    };
    const char *pre_chain = author ? "auth_asym_id" : "label_asym_id", *alt_chain = author ? "label_asym_id" : "auth_asym_id";
    const char *pre_comp = author ? "auth_comp_id" : "label_comp_id", *alt_comp = author ? "label_comp_id" : "auth_comp_id";
    const char *pre_atom = author ? "auth_atom_id" : "label_atom_id", *alt_atom = author ? "label_atom_id" : "auth_atom_id";
    const char *pre_seq = author ? "auth_seq_id" : "label_seq_id", *alt_seq = author ? "label_seq_id" : "auth_seq_id";
    struct Want {
      int idx;
      Role role;
    } want[] = {{pick(pre_chain, alt_chain), R_CHAIN}, {pick(pre_comp, alt_comp), R_RESN},
                {pick(pre_atom, alt_atom), R_ATOM},    {pick(pre_seq, alt_seq), R_RESID},
                {find("group_PDB"), R_GROUP},          {find("type_symbol"), R_ELEM},
                {find("Cartn_x"), R_X},                {find("Cartn_y"), R_Y},
                {find("Cartn_z"), R_Z},                {find("pdbx_PDB_ins_code"), R_INS},
                {find("label_alt_id"), R_ALT},         {find("occupancy"), R_OCC},
                {find("B_iso_or_equiv"), R_B},         {find("pdbx_PDB_model_num"), R_MODEL}};
    for (auto& w : want) {
      if (w.idx < 0) {
        if (w.role == R_INS || w.role == R_ALT || w.role == R_OCC || w.role == R_B || w.role == R_MODEL) continue;
        return nullptr;
      }
      if (L.role[w.idx] != R_NONE) return nullptr;  // two roles on one column
      L.role[w.idx] = w.role;
    }
  }
  tm.lap("locate");
  // ---- blocks
  const size_t region = n - d0;
  size_t B = std::clamp<size_t>(region / (static_cast<size_t>(nt) * 8 + 1), 64u << 10, 1u << 20);
  size_t nblocks = (region + B - 1) / B;
  if (nblocks == 0) nblocks = 1;
  h->blocks.resize(nblocks);
  std::atomic<size_t> next{0};
  std::atomic<size_t> stop{SIZE_MAX};
  int nteff = static_cast<int>(std::min<size_t>(nt, nblocks));
  parallel(nteff, [&](int) {
    for (;;) {
      size_t b = next.fetch_add(1);
      if (b >= nblocks) return;
      size_t s = stop.load();
      if (s != SIZE_MAX && b > s) return;
      size_t a = line_boundary(base, n, d0 + b * B, d0);
      size_t e = (b + 1 == nblocks) ? n : line_boundary(base, n, d0 + (b + 1) * B, d0);
      Block& blk = h->blocks[b];
      if (kind == 0) cif_block(base, a, e, L, blk);
      else pdb_block(base, a, e, blk);
      if (blk.terminated || blk.status) {
        size_t cur = stop.load();
        while (b < cur && !stop.compare_exchange_weak(cur, b)) {
        }
      }
    }
  });
  tm.lap("parse");
  size_t used = nblocks;
  size_t cut_rows = SIZE_MAX;
  if (kind == 0) {
    size_t sb = stop.load();
    if (sb != SIZE_MAX) {
      for (size_t b = 0; b <= sb; ++b)
        if (h->blocks[b].status) return nullptr;
      used = h->blocks[sb].terminated ? sb + 1 : sb + 1;
      if (!h->blocks[sb].terminated) return nullptr;
    }
  } else {
    for (size_t b = 0; b < nblocks; ++b)
      if (h->blocks[b].status) return nullptr;
    // first ENDMDL that follows at least one atom ends the first model
    size_t seen = 0;
    cut_rows = SIZE_MAX;
    for (size_t b = 0; b < nblocks && cut_rows == SIZE_MAX; ++b) {
      for (uint32_t pos : h->blocks[b].endmdl) {
        if (seen + pos > 0) {
          cut_rows = seen + pos;
          used = b + 1;
          break;
        }
      }
      seen += h->blocks[b].rows.size();
    }
  }
  h->nblocks_used = used;
  // block rows past the cut in the last used block are excluded by the window
  size_t total_rows = 0;
  for (size_t b = 0; b < used; ++b) total_rows += h->blocks[b].rows.size();
  if (cut_rows == SIZE_MAX) cut_rows = total_rows;
  if (finalise(*h, model, altloc_first != 0, kind == 0, cut_rows) != 0) return nullptr;
  for (int s = 0; s < NSTR; ++s) h->width[s] = std::max(h->width[s], 1);
  tm.lap("finalise");
  *status = 0;
  return h.release();
}

void fj_fast_info(void* hp, int64_t* info) {
  auto* h = static_cast<Handle*>(hp);
  info[0] = static_cast<int64_t>(h->n_out);
  info[1] = h->width[S_ELEM];
  info[2] = h->width[S_ATOM];
  info[3] = h->width[S_RESN];
  info[4] = h->width[S_CHAIN];
  info[5] = h->width[S_INS];
  info[6] = static_cast<int64_t>(h->total);
}

// outs: coord f32[n,3], elem, atom, resname, chain, ins (UCS4 [n,w]), resid i32, hetero u8,
// occ f64, bfac f64.  Returns 0, or 1 when a non-ASCII byte was met (caller takes the general path).
int fj_fast_fill(void* hp, void** outs, int nt) {
  auto* h = static_cast<Handle*>(hp);
  const size_t n = h->n_out;
  if (n == 0) return 0;
  float* coord = static_cast<float*>(outs[0]);
  uint32_t* sdst[NSTR] = {static_cast<uint32_t*>(outs[1]), static_cast<uint32_t*>(outs[2]), static_cast<uint32_t*>(outs[3]),
                          static_cast<uint32_t*>(outs[4]), static_cast<uint32_t*>(outs[5]), nullptr};
  int32_t* resid = static_cast<int32_t*>(outs[6]);
  uint8_t* hetero = static_cast<uint8_t*>(outs[7]);
  double* occ = static_cast<double*>(outs[8]);
  double* bfac = static_cast<double*>(outs[9]);
  const char* base = h->base;
  Timer tm;
  size_t parts = std::max<size_t>(1, std::min<size_t>(nt, n / 4096 + 1));
  std::atomic<int> bad{0};
  parallel(static_cast<int>(parts), [&](int t) {
    size_t a = n * t / parts, e = n * (t + 1) / parts;
    Cursor cur(h);
    uint8_t orb = 0;
    for (size_t k = a; k < e; ++k) {
      size_t g = h->filtered ? h->keep[k] : h->w0 + k;
      const Row& r = cur.at(g);
      memcpy(coord + 3 * k, r.xyz, 12);
      resid[k] = r.resid;
      hetero[k] = r.hetero;
      occ[k] = r.occ;
      bfac[k] = r.bfac;
      for (int s = 0; s < S_ALT; ++s) {
        uint32_t* d = sdst[s] + k * static_cast<size_t>(h->width[s]);
        const unsigned char* src = reinterpret_cast<const unsigned char*>(base + r.off[s]);
        int l = r.len[s];
        if (s == S_INS && is_null_text(reinterpret_cast<const char*>(src), l)) l = 0;
        int w = h->width[s];
        for (int i = 0; i < l; ++i) {
          orb |= src[i];
          d[i] = src[i];
        }
        for (int i = l; i < w; ++i) d[i] = 0;
      }
    }
    if (orb & 0x80) bad.store(1);
  });
  tm.lap("fill");
  return bad.load();
}

void fj_fast_free(void* hp) { delete static_cast<Handle*>(hp); }

}  // extern "C"
