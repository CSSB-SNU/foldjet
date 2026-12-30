// BoltzGen compatibility helpers (gemmi / biotite replacement): kept apart from fjstruct_io.cpp.
//   fjbg_intern_*   : span interner (first-occurrence ids).  Same job as fj_span_intern, which returns a wrong id for the
//                     string that triggers its table growth (rehash invalidates the slot index); this one does not.
#include <cstdint>
#include <algorithm>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
struct Span {
  uint32_t off;
  uint32_t len;
};
constexpr uint32_t LEN_MASK = (1u << 30) - 1;

struct Intern {
  std::vector<std::string> strings;
};
}  // namespace

extern "C" {

void* fjbg_span_intern(const char* buf, const Span* sp, size_t n, int32_t* ids) {
  auto* st = new Intern();
  std::unordered_map<std::string, int32_t> map;
  map.reserve(1024);
  int32_t last = -1;
  const char* pp = nullptr;
  size_t pl = 0;
  for (size_t i = 0; i < n; ++i) {
    const char* p = buf + sp[i].off;
    size_t l = sp[i].len & LEN_MASK;
    if (last >= 0 && l == pl && (l == 0 || std::memcmp(p, pp, l) == 0)) {
      ids[i] = last;
      continue;
    }
    std::string key(p, l);
    auto it = map.find(key);
    if (it == map.end()) {
      int32_t id = static_cast<int32_t>(st->strings.size());
      st->strings.push_back(key);
      map.emplace(std::move(key), id);
      last = id;
    } else {
      last = it->second;
    }
    pp = p;
    pl = l;
    ids[i] = last;
  }
  return st;
}
size_t fjbg_intern_count(void* h) { return static_cast<Intern*>(h)->strings.size(); }
const char* fjbg_intern_str(void* h, size_t i, size_t* len) {
  auto& s = static_cast<Intern*>(h)->strings[i];
  *len = s.size();
  return s.data();
}
void fjbg_intern_free(void* h) { delete static_cast<Intern*>(h); }

}  // extern "C"

// ------------------------------------------------------------------------------------------------
//   fjbg_atom_site: the rows of gemmi's _atom_site loop, formatted the way gemmi 0.7.5 writes them.
//   coordinates %.9g (double), occupancy / B %g of the float32 value (6 digits); exact decimal ties round away from
//   zero (glibc rounds them to even, gemmi does not).
// ------------------------------------------------------------------------------------------------
#include <charconv>
#include <cmath>
#include <cstdio>

namespace {

// ``%.{digits}g`` with exact ties away from zero.
inline void put_g(std::string& out, double v, int digits) {
  char buf[64];
  static const double P10[28] = {1e0,1e1,1e2,1e3,1e4,1e5,1e6,1e7,1e8,1e9,1e10,1e11,1e12,1e13,1e14,1e15,1e16,1e17,1e18,1e19,1e20,1e21,1e22,1e23,1e24,1e25,1e26,1e27};
  if (v != 0.0 && std::isfinite(v)) {
    int e10 = static_cast<int>(std::floor(std::log10(std::fabs(v))));
    int m = digits - 1 - e10;  // scale so that the digit after the last kept one is the first fractional digit
    if (m >= 0 && m <= 27) {
      double wd = std::fabs(v) * P10[m];
      double fr = wd - std::floor(wd);
      if (fr > 0.4999 && fr < 0.5001) {
        long double w = static_cast<long double>(std::fabs(v));
        long double p = 1.0L;
        for (int i = 0; i < m; ++i) p *= 10.0L;
        w *= p;
        long double fl = std::floor(w);
        if (w - fl == 0.5L) {
        char chk[96];
        std::snprintf(chk, sizeof chk, "%.40e", v);
        // mantissa digits: d.dddd...; position digits (0-based) must be '5' and everything after '0'
        const char* q = chk + (chk[0] == '-' ? 1 : 0);
        std::string mant;
        for (; *q && *q != 'e'; ++q)
          if (*q != '.') mant.push_back(*q);
        bool tie = static_cast<int>(mant.size()) > digits && mant[digits] == '5';
        for (size_t i = digits + 1; tie && i < mant.size(); ++i) tie = mant[i] == '0';
        if (tie) v = std::nextafter(v, v > 0 ? INFINITY : -INFINITY);
        }
      }
    }
  }
  auto r = std::to_chars(buf, buf + sizeof buf, v, std::chars_format::general, digits);
  out.append(buf, r.ptr - buf);
}

inline const char* next_field(const char* p, const char* end, size_t* len) {
  const char* s = p;
  while (p < end && *p != '\x1f') ++p;
  *len = static_cast<size_t>(p - s);
  return s;
}

}  // namespace

extern "C" {

// Blobs hold one field per entry separated by 0x1f.  Per atom: names, elems, alts, charges (n entries each).
// Per residue: groups ("ATOM"/"HETATM"), mids, tails (nres entries each); res_of_atom gives the residue index.
// Returns the number of bytes written, or the required size (> cap) when ``out`` is too small.
size_t fjbg_atom_site(size_t n, size_t nres, const double* x, const double* y, const double* z, const double* occ, const double* b,
                      const int32_t* res_of_atom, const char* names, size_t names_len, const char* elems, size_t elems_len,
                      const char* alts, size_t alts_len, const char* charges, size_t charges_len, const char* groups,
                      size_t groups_len, const char* mids, size_t mids_len, const char* tails, size_t tails_len, int64_t serial0,
                      char* out, size_t cap) {
  // split residue fields
  std::vector<std::pair<const char*, size_t>> g(nres), mid(nres), tail(nres);
  {
    const char *pg = groups, *pm = mids, *pt = tails;
    for (size_t i = 0; i < nres; ++i) {
      size_t l;
      const char* s = next_field(pg, groups + groups_len, &l);
      g[i] = {s, l};
      pg = s + l + 1;
      s = next_field(pm, mids + mids_len, &l);
      mid[i] = {s, l};
      pm = s + l + 1;
      s = next_field(pt, tails + tails_len, &l);
      tail[i] = {s, l};
      pt = s + l + 1;
    }
  }
  std::string res;
  res.reserve(n * 120);
  const char *pn = names, *pe = elems, *pa = alts, *pc = charges;
  char num[32];
  for (size_t i = 0; i < n; ++i) {
    size_t ln, le, la, lc;
    const char* sn = next_field(pn, names + names_len, &ln);
    pn = sn + ln + 1;
    const char* se = next_field(pe, elems + elems_len, &le);
    pe = se + le + 1;
    const char* sa = next_field(pa, alts + alts_len, &la);
    pa = sa + la + 1;
    const char* sc = next_field(pc, charges + charges_len, &lc);
    pc = sc + lc + 1;
    int32_t r = res_of_atom[i];
    res.append(g[r].first, g[r].second);
    res.push_back(' ');
    auto tc = std::to_chars(num, num + sizeof num, serial0 + static_cast<int64_t>(i));
    res.append(num, tc.ptr - num);
    res.push_back(' ');
    res.append(se, le);
    res.push_back(' ');
    res.append(sn, ln);
    res.push_back(' ');
    res.append(sa, la);
    res.push_back(' ');
    res.append(mid[r].first, mid[r].second);
    res.push_back(' ');
    put_g(res, x[i], 9);
    res.push_back(' ');
    put_g(res, y[i], 9);
    res.push_back(' ');
    put_g(res, z[i], 9);
    res.push_back(' ');
    put_g(res, occ[i], 6);
    res.push_back(' ');
    put_g(res, b[i], 6);
    res.push_back(' ');
    res.append(sc, lc);
    res.push_back(' ');
    res.append(tail[r].first, tail[r].second);
    res.push_back('\n');
  }
  if (res.size() <= cap) std::memcpy(out, res.data(), res.size());
  return res.size();
}

}  // extern "C"

// ------------------------------------------------------------------------------------------------
//   fjbg_align: affine-gap alignment of a polymer onto its full sequence (free end gaps of the sequence),
//   the same recurrences and traceback as gemmi.align_sequence_to_polymer for the scoring BoltzGen uses.
//   Writes the match string ('|' match, '.' mismatch, ' ' sequence residue without partner, '-' polymer residue
//   without partner) into out (cap bytes) and returns its length.
// ------------------------------------------------------------------------------------------------
extern "C" size_t fjbg_align(const int32_t* q, int n, const int32_t* t, int m, const int32_t* gapo, int match, int mismatch, int gapo_open,
                             int gape, char* out, size_t cap) {
  const int NEG = -1000000000;
  size_t W = static_cast<size_t>(m) + 1;
  std::vector<int> H((n + 1) * W, NEG), E((n + 1) * W, NEG), F((n + 1) * W, NEG);
  auto at = [&](std::vector<int>& v, int i, int j) -> int& { return v[static_cast<size_t>(i) * W + j]; };
  for (int i = 0; i <= n; ++i) at(H, i, 0) = 0;
  for (int i = 1; i <= n; ++i) {
    for (int j = 0; j <= m; ++j) {
      int best_e = NEG;
      if (at(H, i - 1, j) > NEG) {
        bool freeg = j == 0 || j == m;
        int open_cost = freeg ? 0 : gapo_open + gapo[j];
        int ext_cost = freeg ? 0 : gape;
        best_e = at(H, i - 1, j) + open_cost + ext_cost;
        if (at(E, i - 1, j) > NEG) best_e = std::max(best_e, at(E, i - 1, j) + ext_cost);
      }
      at(E, i, j) = best_e;
      if (j > 0) {
        int bf = NEG;
        if (at(H, i, j - 1) > NEG) bf = at(H, i, j - 1) + gapo_open + gapo[j] + gape;
        if (at(F, i, j - 1) > NEG) bf = std::max(bf, at(F, i, j - 1) + gape);
        at(F, i, j) = bf;
        int s = q[i - 1] == t[j - 1] ? match : mismatch;
        int diag = at(H, i - 1, j - 1) > NEG ? at(H, i - 1, j - 1) + s : NEG;
        at(H, i, j) = std::max(diag, std::max(at(E, i, j), at(F, i, j)));
      } else {
        at(H, i, j) = std::max(at(H, i, j), at(E, i, j));
      }
    }
  }
  std::string cols;
  int i = n, j = m;
  int state = 0;  // 0 H, 1 E, 2 F
  while (i > 0 || j > 0) {
    if (state == 0) {
      if (j > 0 && i > 0 && at(H, i, j) == at(H, i - 1, j - 1) + (q[i - 1] == t[j - 1] ? match : mismatch) && at(H, i - 1, j - 1) > NEG) {
        cols.push_back(q[i - 1] == t[j - 1] ? '|' : '.');
        --i;
        --j;
      } else if (i > 0 && at(H, i, j) == at(E, i, j)) {
        state = 1;
      } else {
        state = 2;
      }
    } else if (state == 1) {
      cols.push_back(' ');
      bool freeg = j == 0 || j == m;
      int ext_cost = freeg ? 0 : gape;
      if (!(at(E, i, j) == at(E, i - 1, j) + ext_cost && at(E, i - 1, j) > NEG)) state = 0;
      --i;
    } else {
      cols.push_back('-');
      if (!(at(F, i, j) == at(F, i, j - 1) + gape && at(F, i, j - 1) > NEG)) state = 0;
      --j;
    }
  }
  size_t len = cols.size();
  if (len <= cap)
    for (size_t k = 0; k < len; ++k) out[k] = cols[len - 1 - k];
  return len;
}

extern "C" const char* fjbg_intern_blob(void* h, size_t* len) {
  // every interned string, each followed by 0x1f (one call instead of one per string)
  static thread_local std::string blob;
  blob.clear();
  for (auto& s : static_cast<Intern*>(h)->strings) {
    blob += s;
    blob.push_back('\x1f');
  }
  *len = blob.size();
  return blob.data();
}
