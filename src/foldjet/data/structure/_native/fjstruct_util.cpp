// foldjet/structure/_native/fjstruct_util.cpp -- small array utilities (own code).
#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <atomic>
#include <cstring>
#include <string>
#include <vector>

#include "fjstruct_pool.h"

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

// Same text as fj_serialize_looped, formatted by `nt` pool workers: column widths over columns,
// then row ranges into per-part buffers, joined with one memcpy each.  Same return values.
size_t fj_serialize_looped_mt(const uint32_t* const* cols, const int64_t* width, int ncols, size_t nrows, int nt,
                              char* out, size_t cap) {
  std::vector<size_t> colw(ncols, 0);
  std::atomic<int> bad{0};
  {
    std::atomic<int> next{0};
    fjpool::parallel(std::max(1, std::min(nt, ncols)), [&](int) {
      for (;;) {
        int c = next.fetch_add(1);
        if (c >= ncols || bad.load()) return;
        size_t w = static_cast<size_t>(width[c]), mx = 0;
        for (size_t r = 0; r < nrows; ++r) {
          const uint32_t* s = cols[c] + r * w;
          size_t n = w;
          while (n && s[n - 1] == 0) --n;
          Esc e;
          if (!classify(s, n, e)) {
            bad.store(1);
            return;
          }
          size_t len = (n == 0 && e.npre == 2) ? 2 : n + e.npre + e.npost;
          if (len > mx) mx = len;
        }
        colw[c] = mx + 1;
      }
    });
  }
  if (bad.load()) return static_cast<size_t>(-1);
  const size_t per = 2048;
  size_t parts = std::max<size_t>(1, (nrows + per - 1) / per);
  std::vector<std::string> buf(parts);
  {
    std::atomic<size_t> next{0};
    fjpool::parallel(std::max<int>(1, std::min<int>(nt, static_cast<int>(parts))), [&](int) {
      std::string row;
      for (;;) {
        size_t p = next.fetch_add(1);
        if (p >= parts) return;
        std::string& o = buf[p];
        size_t a = p * per, e = std::min(nrows, a + per);
        for (size_t r = a; r < e; ++r) {
          row.clear();
          for (int c = 0; c < ncols; ++c) {
            size_t w = static_cast<size_t>(width[c]);
            const uint32_t* s = cols[c] + r * w;
            size_t n = w;
            while (n && s[n - 1] == 0) --n;
            Esc ee;
            classify(s, n, ee);
            size_t start = row.size();
            if (n == 0 && ee.npre == 2) row.append("''");
            else {
              row.append(ee.pre, ee.npre);
              for (size_t i = 0; i < n; ++i) row.push_back(static_cast<char>(s[i]));
              row.append(ee.post, ee.npost);
            }
            row.resize(start + colw[c], ' ');
          }
          size_t x = 0, y = row.size();
          while (x < y && py_space(static_cast<unsigned char>(row[x]))) ++x;
          while (y > x && py_space(static_cast<unsigned char>(row[y - 1]))) --y;
          if (r) o.push_back('\n');
          o.append(row, x, y - x);
        }
      }
    });
  }
  size_t total = 0;
  std::vector<size_t> off(parts);
  for (size_t p = 0; p < parts; ++p) off[p] = total, total += buf[p].size();
  if (total > cap) return static_cast<size_t>(-2);
  {
    std::atomic<size_t> next{0};
    fjpool::parallel(std::max<int>(1, std::min<int>(nt, static_cast<int>(parts))), [&](int) {
      for (;;) {
        size_t p = next.fetch_add(1);
        if (p >= parts) return;
        memcpy(out + off[p], buf[p].data(), buf[p].size());
      }
    });
  }
  return total;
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

// ---------------------------------------------------------------------------------------
// Flat CIF dictionary parse: the same tokens and state machine as foldjet.data.featurise.cif.parse
// ({"data_": [name], "_cat.item": [values]}).  Only ' ' and '\t' separate tokens ('\r' stays in a
// token), '#' opens a comment only at a token start, quotes open only at a token start and close
// before a blank or the line end, a line starting with ';' opens a text field whose lines are
// right-stripped and joined by '\n' up to the next line starting with ';'.  Non-ASCII input,
// an open quote at a line end, a missing data_ header and an over-long loop row report an error
// (the caller then lets the Python parser raise its own exception).
#include <deque>
#include <string_view>
#include <unordered_map>

namespace {
struct DictResult {
  std::vector<std::string> keys;
  std::vector<std::vector<std::string_view>> vals;
  std::deque<std::string> owned;
  std::string pool;
  std::string kpool;
  std::vector<int64_t> counts;
  std::vector<int64_t> nbytes;  // bytes of each key's values in `pool` (separators included)
};
inline bool sp(char c) { return c == ' ' || c == '\t'; }
inline bool rs(char c) { return c == ' ' || (c >= 9 && c <= 13) || (c >= 0x1c && c <= 0x1f); }
}  // namespace

extern "C" {
void* fj_cifdict_parse(const char* buf, size_t n, int* status) {
  auto* r = new DictResult();
  *status = 0;
  {
    size_t i = 0;
    uint64_t orw = 0;
    for (; i + 8 <= n; i += 8) {
      uint64_t w;
      memcpy(&w, buf + i, 8);
      orw |= w;
    }
    for (; i < n; ++i) orw |= static_cast<unsigned char>(buf[i]);
    if (orw & 0x8080808080808080ull) { *status = 1; return r; }
  }
  std::vector<std::string_view> tokens;
  size_t p = 0;
  while (p <= n) {
    size_t e = p;
    if (p < n) {
      const void* nl = memchr(buf + p, '\n', n - p);
      e = nl ? static_cast<size_t>(static_cast<const char*>(nl) - buf) : n;
    }
    std::string_view line(buf + p, e - p);
    p = e + 1;
    if (line.empty() || line[0] == '#') { if (e >= n) break; continue; }
    if (line[0] == ';') {
      std::string field(line.substr(1));
      while (!field.empty() && rs(field.back())) field.pop_back();
      while (p <= n && p < n + 1) {
        size_t e2 = p;
        while (e2 < n && buf[e2] != '\n') ++e2;
        bool atend = p >= n;
        std::string_view more(buf + p, e2 - p);
        p = e2 + 1;
        size_t m = more.size();
        while (m && rs(more[m - 1])) --m;
        if (m && more[0] == ';') break;
        field.push_back('\n');
        field.append(more.data(), m);
        if (atend || e2 >= n) { if (e2 >= n) { p = n + 1; break; } }
      }
      r->owned.push_back(std::move(field));
      tokens.emplace_back(r->owned.back());
      if (p > n) break;
      continue;
    }
    size_t i = 0, L = line.size();
    while (i < L) {
      while (i < L && sp(line[i])) ++i;
      if (i == L || line[i] == '#') break;
      if (line[i] == '"' || line[i] == '\'') {
        char q = line[i++];
        size_t st = i;
        for (;;) {
          while (i < L && line[i] != q) ++i;
          if (i == L) { *status = 2; return r; }
          if (i + 1 == L || sp(line[i + 1])) break;
          ++i;
        }
        tokens.push_back(line.substr(st, i - st));
        ++i;
      } else {
        size_t st = i++;
        while (i < L && !sp(line[i])) ++i;
        tokens.push_back(line.substr(st, i - st));
      }
    }
    if (e >= n) break;
  }
  if (tokens.empty() || tokens[0].substr(0, 5) != "data_") { *status = 3; return r; }
  std::unordered_map<std::string, size_t> index;
  auto get = [&](std::string_view k, bool reset) -> size_t {
    auto it = index.find(std::string(k));
    if (it == index.end()) {
      r->keys.emplace_back(k);
      r->vals.emplace_back();
      index.emplace(std::string(k), r->keys.size() - 1);
      return r->keys.size() - 1;
    }
    if (reset) r->vals[it->second].clear();
    return it->second;
  };
  size_t d = get("data_", false);
  r->vals[d].push_back(tokens[0].substr(5));
  bool in_loop = false;
  std::vector<size_t> columns;
  size_t loop_index = 0;
  std::string key;
  bool have_key = false;
  for (size_t t = 1; t < tokens.size(); ++t) {
    std::string_view tok = tokens[t];
    if (tok.size() == 5) {
      char b[5];
      for (int i = 0; i < 5; ++i) b[i] = (tok[i] >= 'A' && tok[i] <= 'Z') ? tok[i] + 32 : tok[i];
      if (memcmp(b, "loop_", 5) == 0) { in_loop = true; columns.clear(); loop_index = 0; continue; }
    }
    if (in_loop) {
      size_t column = columns.empty() ? 0 : loop_index % columns.size();
      if (column == 0 && !tok.empty() && tok[0] == '_') {
        if (loop_index > 0) in_loop = false;
        else { columns.push_back(get(tok, true)); continue; }
      } else {
        if (column >= columns.size()) { *status = 4; return r; }
        r->vals[columns[column]].push_back(tok);
        ++loop_index;
        continue;
      }
    }
    if (!have_key || key.empty()) { key.assign(tok); have_key = !key.empty(); if (key.empty()) { /* empty token as key: Python's `not key` stays true */ } }
    else { r->vals[get(key, false)].push_back(tok); key.clear(); have_key = false; }
  }
  for (size_t k = 0; k < r->keys.size(); ++k) {
    if (k) r->kpool.push_back('\0');
    r->kpool += r->keys[k];
    r->counts.push_back(static_cast<int64_t>(r->vals[k].size()));
  }
  size_t total = 0;
  for (auto& col : r->vals)
    for (auto& v : col) total += v.size() + 1;
  r->pool.reserve(total);
  for (auto& col : r->vals) {
    size_t before = r->pool.size();
    bool firstv = true;
    for (auto& v : col) {
      if (!firstv) r->pool.push_back('\0');
      firstv = false;
      r->pool.append(v.data(), v.size());
    }
    r->nbytes.push_back(static_cast<int64_t>(r->pool.size() - before));
    if (&col != &r->vals.back()) r->pool.push_back('\0');
  }
  return r;
}
void fj_cifdict_free(void* h) { delete static_cast<DictResult*>(h); }
const char* fj_cifdict_keys(void* h, size_t* len, size_t* nkeys) {
  auto* r = static_cast<DictResult*>(h);
  *len = r->kpool.size();
  *nkeys = r->keys.size();
  return r->kpool.data();
}
const int64_t* fj_cifdict_nbytes(void* h) { return static_cast<DictResult*>(h)->nbytes.data(); }
const int64_t* fj_cifdict_counts(void* h) { return static_cast<DictResult*>(h)->counts.data(); }
const char* fj_cifdict_values(void* h, size_t* len) {
  auto* r = static_cast<DictResult*>(h);
  *len = r->pool.size();
  return r->pool.data();
}
}  // extern "C"
