// foldjet/structure/_native/fjstruct_util.cpp -- small array utilities (own code).
#include <cstddef>
#include <cstdint>
#include <vector>

extern "C" {

// First-occurrence factorisation of 64-bit keys.  ids[i] in [0, count); first[c] = index of
// the first row with id c.  Returns count.  `first` must have room for n entries.
size_t fj_factorize_u64(const uint64_t* keys, size_t n, int32_t* ids, int64_t* first) {
  size_t cap = 1024;
  std::vector<int32_t> slot(cap, -1);
  std::vector<uint64_t> seen;
  auto mix = [](uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return x;
  };
  uint64_t last_key = 0;
  int32_t last_id = -1;
  size_t count = 0;
  for (size_t i = 0; i < n; ++i) {
    uint64_t k = keys[i];
    if (last_id >= 0 && k == last_key) {
      ids[i] = last_id;
      continue;
    }
    size_t s = mix(k) & (cap - 1);
    while (slot[s] >= 0 && seen[slot[s]] != k) s = (s + 1) & (cap - 1);
    if (slot[s] < 0) {
      slot[s] = static_cast<int32_t>(count);
      seen.push_back(k);
      first[count] = static_cast<int64_t>(i);
      ++count;
      if (count * 2 > cap) {
        cap *= 2;
        slot.assign(cap, -1);
        for (size_t c = 0; c < count; ++c) {
          size_t t = mix(seen[c]) & (cap - 1);
          while (slot[t] >= 0) t = (t + 1) & (cap - 1);
          slot[t] = static_cast<int32_t>(c);
        }
        s = mix(k) & (cap - 1);
        while (slot[s] != static_cast<int32_t>(count - 1)) s = (s + 1) & (cap - 1);
      }
    }
    last_key = k;
    last_id = slot[s];
    ids[i] = last_id;
  }
  return count;
}

}  // extern "C"

// ---------------------------------------------------------------------------------------
// Looped-category serialisation (the text biotite's CIFCategory._serialize_looped builds).
// Columns are numpy 'U' arrays (UCS-4, `width[c]` code units per element, NUL padded).
// Each value is escaped as biotite's _escape does, padded (ljust) to the longest escaped
// value of its column + 1, the columns of a row are joined, the row is strip()ped, and the
// rows are joined with '\n'.  ASCII only: returns (size_t)-1 when a value holds a code unit
// above 127 or one that str.strip() treats as space beyond ASCII, so the caller falls back.
#include <cstring>
#include <string>

namespace {
struct Esc {
  char pre[3];
  int npre;
  char post[4];
  int npost;
};

inline bool py_space(unsigned c) { return c == ' ' || (c >= 9 && c <= 13) || (c >= 0x1c && c <= 0x1f); }

// classify one element; fills prefix/suffix; returns false for non-ASCII
inline bool classify(const uint32_t* s, size_t n, Esc& e) {
  bool nl = false, sq = false, dq = false, sp = false, tab = false;
  for (size_t i = 0; i < n; ++i) {
    uint32_t c = s[i];
    if (c > 127) return false;
    if (c == '\n') nl = true;
    else if (c == '\'') sq = true;
    else if (c == '"') dq = true;
    else if (c == ' ') sp = true;
    else if (c == '\t') tab = true;
  }
  e.npre = e.npost = 0;
  if (nl || (sq && dq)) {  // "\n;" + value + "\n;\n"
    e.pre[0] = '\n'; e.pre[1] = ';'; e.npre = 2;
    e.post[0] = '\n'; e.post[1] = ';'; e.post[2] = '\n'; e.npost = 3;
  } else if (n == 0) {
    e.pre[0] = '\''; e.pre[1] = '\''; e.npre = 2;  // value is the two quotes; no body
  } else if (s[0] == '_') {
    e.pre[0] = '\''; e.npre = 1; e.post[0] = '\''; e.npost = 1;
  } else if (sq) {
    e.pre[0] = '"'; e.npre = 1; e.post[0] = '"'; e.npost = 1;
  } else if (dq || sp || tab) {
    e.pre[0] = '\''; e.npre = 1; e.post[0] = '\''; e.npost = 1;
  }
  return true;
}
}  // namespace

extern "C" {

size_t fj_serialize_looped(const uint32_t* const* cols, const int64_t* width, int ncols, size_t nrows, char* out,
                           size_t cap) {
  std::vector<size_t> colw(ncols, 0);
  // pass 1: escaped widths
  for (int c = 0; c < ncols; ++c) {
    size_t w = static_cast<size_t>(width[c]);
    size_t mx = 0;
    for (size_t r = 0; r < nrows; ++r) {
      const uint32_t* s = cols[c] + r * w;
      size_t n = w;
      while (n && s[n - 1] == 0) --n;
      Esc e;
      if (!classify(s, n, e)) return static_cast<size_t>(-1);
      size_t len = (n == 0 && e.npre == 2) ? 2 : n + e.npre + e.npost;
      if (len > mx) mx = len;
    }
    colw[c] = mx + 1;
  }
  size_t total = 0;
  for (int c = 0; c < ncols; ++c) total += colw[c];
  if (nrows * (total + 1) + 16 > cap) return static_cast<size_t>(-2);
  char* o = out;
  std::string row;
  for (size_t r = 0; r < nrows; ++r) {
    row.clear();
    for (int c = 0; c < ncols; ++c) {
      size_t w = static_cast<size_t>(width[c]);
      const uint32_t* s = cols[c] + r * w;
      size_t n = w;
      while (n && s[n - 1] == 0) --n;
      Esc e;
      classify(s, n, e);
      size_t start = row.size();
      if (n == 0 && e.npre == 2) row.append("''");
      else {
        row.append(e.pre, e.npre);
        for (size_t i = 0; i < n; ++i) row.push_back(static_cast<char>(s[i]));
        row.append(e.post, e.npost);
      }
      row.resize(start + colw[c], ' ');
    }
    size_t a = 0, b = row.size();
    while (a < b && py_space(static_cast<unsigned char>(row[a]))) ++a;
    while (b > a && py_space(static_cast<unsigned char>(row[b - 1]))) --b;
    if (r) *o++ = '\n';
    memcpy(o, row.data() + a, b - a);
    o += b - a;
  }
  return static_cast<size_t>(o - out);
}

}  // extern "C"

// ---------------------------------------------------------------------------------------
// Loop rows of foldjet.data.featurise.cif.write: every value is quoted by that module's
// _quote rule, padded to the column's longest quoted value + 1 (UTF-8 bytes), the row ends
// with '\n' (the last column is padded too).  ASCII, newline-free values only: returns
// (size_t)-1 otherwise so the caller keeps the Python writer.
namespace {
inline bool word_char(unsigned char c) {
  return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '.' || c == '?' || c == '-';
}
// 0 = no quote, 1 = '"', 2 = '\''
inline int cif_quote(const uint32_t* s, size_t n) {
  if (n == 0) return 1;
  bool plain = true;
  for (size_t i = 0; i < n; ++i)
    if (!word_char(static_cast<unsigned char>(s[i]))) { plain = false; break; }
  if (plain) return 0;
  auto starts = [&](const char* p, size_t m) {
    if (n < m) return false;
    for (size_t i = 0; i < m; ++i) {
      uint32_t c = s[i];
      if (c >= 'A' && c <= 'Z') c += 32;
      if (c != static_cast<unsigned char>(p[i])) return false;
    }
    return true;
  };
  if (starts("data_", 5) || starts("loop_", 5) || starts("save_", 5) || starts("stop_", 5) || starts("global_", 7)) return 1;
  uint32_t f = s[0];
  if (f == '_' || f == '#' || f == '$' || f == '[' || f == ']' || f == ';') return 1;
  for (size_t i = 0; i < n; ++i) {
    uint32_t c = s[i];
    if (c == '"') return 2;
    if (c == '\'' || c == ' ' || c == '\t') return 1;
  }
  return 0;
}
}  // namespace

extern "C" {
size_t fj_cif_loop_rows(const uint32_t* const* cols, const int64_t* width, int ncols, size_t nrows, char* out,
                        size_t cap) {
  std::vector<size_t> colw(ncols, 0);
  for (int c = 0; c < ncols; ++c) {
    size_t w = static_cast<size_t>(width[c]), mx = 0;
    for (size_t r = 0; r < nrows; ++r) {
      const uint32_t* s = cols[c] + r * w;
      size_t n = w;
      while (n && s[n - 1] == 0) --n;
      for (size_t i = 0; i < n; ++i)
        if (s[i] > 127 || s[i] == '\n') return static_cast<size_t>(-1);
      size_t len = n + (cif_quote(s, n) ? 2 : 0);
      if (len > mx) mx = len;
    }
    colw[c] = mx + 1;
  }
  size_t total = 1;
  for (int c = 0; c < ncols; ++c) total += colw[c];
  if (nrows * total + 16 > cap) return static_cast<size_t>(-2);
  char* o = out;
  for (size_t r = 0; r < nrows; ++r) {
    for (int c = 0; c < ncols; ++c) {
      size_t w = static_cast<size_t>(width[c]);
      const uint32_t* s = cols[c] + r * w;
      size_t n = w;
      while (n && s[n - 1] == 0) --n;
      int q = cif_quote(s, n);
      char qc = q == 1 ? '"' : '\'';
      char* start = o;
      if (q) *o++ = qc;
      for (size_t i = 0; i < n; ++i) *o++ = static_cast<char>(s[i]);
      if (q) *o++ = qc;
      size_t used = static_cast<size_t>(o - start);
      while (used++ < colw[c]) *o++ = ' ';
    }
    *o++ = '\n';
  }
  return static_cast<size_t>(o - out);
}
}  // extern "C"
