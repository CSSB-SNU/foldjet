// foldjet/structure/_native/fjstruct_io.cpp
//
// Own mmCIF / PDB reader and writer for FoldJet's design paths (C ABI, loaded with ctypes).
// Written from scratch for this repository; no third-party parser code is used or ported.
//
// Reader model
//   The caller hands over one contiguous byte buffer (an mmap of the file, or the inflated
//   bytes of a .gz) and a spec naming the categories/items it wants.  One pass tokenises the
//   buffer; only the requested columns are materialised, as (offset, length) spans into the
//   buffer (8 bytes per value).  Converters turn a span column into float64 / int32 / interned
//   string ids without allocating per value.
//
// Grammar handled: data_ blocks (several per file), loop_, _cat.item value pairs, bare words,
//   '...' and "..." tokens (a quote closes only when followed by white space), ; text fields,
//   # comments, ? and . null values (kept as flags), CRLF, tabs, very long lines.
//   save_/global_/stop_ are skipped.  CIF 2.0 brackets are not supported.
#include <strings.h>
#include <algorithm>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

constexpr uint32_t F_QMARK = 1u << 31;  // unquoted ?
constexpr uint32_t F_DOT = 1u << 30;    // unquoted .
constexpr uint32_t LEN_MASK = (1u << 30) - 1;

struct Span {
  uint32_t off;
  uint32_t len;  // low 30 bits length, top two bits null flags
};
static_assert(sizeof(Span) == 8);

enum Kind : uint8_t { K_BARE, K_QUOTED, K_TEXT, K_TAG, K_LOOP, K_DATA, K_OTHER, K_EOF };

inline bool is_ws(char c) { return c == ' ' || c == '\n' || c == '\t' || c == '\r'; }

struct Lexer {
  const char* base;
  const char* p;
  const char* end;

  // Next token.  b/n describe the value text (quotes / text-field delimiters removed).
  Kind next(const char*& b, size_t& n) {
    for (;;) {
      if (p >= end) return K_EOF;
      char c = *p;
      if (c == ' ' || c == '\n' || c == '\t' || c == '\r') {
        ++p;
        continue;
      }
      if (c == '#') {
        const void* e = memchr(p, '\n', end - p);
        p = e ? static_cast<const char*>(e) + 1 : end;
        continue;
      }
      break;
    }
    char c = *p;
    if (c == ';' && (p == base || p[-1] == '\n')) {
      // text field: runs to "\n;"
      const char* s = p + 1;
      const char* q = s;
      for (;;) {
        const void* e = memchr(q, '\n', end - q);
        if (!e) {  // unterminated: take the rest
          b = s;
          n = end - s;
          p = end;
          return K_TEXT;
        }
        const char* nl = static_cast<const char*>(e);
        if (nl + 1 < end && nl[1] == ';') {
          b = s;
          n = nl - s;
          p = nl + 2;
          return K_TEXT;
        }
        q = nl + 1;
        if (q >= end) {
          b = s;
          n = end - s;
          p = end;
          return K_TEXT;
        }
      }
    }
    if (c == '\'' || c == '"') {
      const char* s = p + 1;
      const char* q = s;
      for (;;) {
        const void* e = memchr(q, c, end - q);
        if (!e) {  // unterminated: to end of line
          const void* nl = memchr(s, '\n', end - s);
          const char* le = nl ? static_cast<const char*>(nl) : end;
          b = s;
          n = le - s;
          p = le;
          return K_QUOTED;
        }
        const char* x = static_cast<const char*>(e);
        if (x + 1 >= end || is_ws(x[1])) {
          b = s;
          n = x - s;
          p = x + 1;
          return K_QUOTED;
        }
        q = x + 1;
      }
    }
    const char* s = p;
    while (p < end && !is_ws(*p)) ++p;
    b = s;
    n = p - s;
    if (c == '_') return K_TAG;
    if (n >= 5 && (c == 'l' || c == 'L') && n == 5 && (s[4] == '_') && strncasecmp(s, "loop_", 5) == 0)
      return K_LOOP;
    if (n >= 5 && (c == 'd' || c == 'D') && strncasecmp(s, "data_", 5) == 0) return K_DATA;
    if ((c == 's' || c == 'S') && n >= 5 && strncasecmp(s, "save_", 5) == 0) return K_OTHER;
    if ((c == 'g' || c == 'G') && n == 7 && strncasecmp(s, "global_", 7) == 0) return K_OTHER;
    if ((c == 's' || c == 'S') && n == 5 && strncasecmp(s, "stop_", 5) == 0) return K_OTHER;
    return K_BARE;
  }
};

inline Span make_span(const char* base, Kind k, const char* b, size_t n) {
  Span s;
  s.off = static_cast<uint32_t>(b - base);
  s.len = static_cast<uint32_t>(n) & LEN_MASK;
  if (k == K_BARE && n == 1) {
    if (*b == '?') s.len |= F_QMARK;
    else if (*b == '.') s.len |= F_DOT;
  }
  return s;
}

inline bool ieq(std::string_view a, std::string_view b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i)
    if (tolower(static_cast<unsigned char>(a[i])) != tolower(static_cast<unsigned char>(b[i]))) return false;
  return true;
}

struct Category {
  std::string name;
  std::vector<std::string> items;
  std::vector<std::vector<Span>> cols;
  size_t nrows = 0;
  bool is_loop = false;
};

struct Result {
  std::vector<Category> cats;
  std::string block_name;
  bool wildcard = false;                              // capture every category and item
  std::vector<std::pair<std::string, std::vector<std::string>>> want;  // empty items = all
  std::string error;
  int blocks_seen = 0;

  // index of a category in cats, or -1 when it is not wanted
  int cat_for(std::string_view name, bool create) {
    for (size_t i = 0; i < cats.size(); ++i)
      if (ieq(cats[i].name, name)) return static_cast<int>(i);
    if (!create) return -1;
    cats.push_back(Category{});
    cats.back().name = std::string(name);
    return static_cast<int>(cats.size() - 1);
  }
  // wanted-item filter for a category, null = everything
  const std::vector<std::string>* items_wanted(std::string_view cat, bool& wanted) {
    if (wildcard) {
      wanted = true;
      return nullptr;
    }
    for (auto& w : want)
      if (ieq(w.first, cat)) {
        wanted = true;
        return w.second.empty() ? nullptr : &w.second;
      }
    wanted = false;
    return nullptr;
  }
};

// "_cat.item" -> (cat, item)
inline void split_tag(const char* b, size_t n, std::string_view& cat, std::string_view& item) {
  std::string_view t(b + 1, n - 1);  // drop '_'
  size_t dot = t.find('.');
  if (dot == std::string_view::npos) {
    cat = t;
    item = std::string_view();
  } else {
    cat = t.substr(0, dot);
    item = t.substr(dot + 1);
  }
}

void parse_into(const char* base, size_t n, Result& r, bool first_block_only, size_t start_block_skip) {
  Lexer lx{base, base, base + n};
  const char* b;
  size_t len;
  Kind k = lx.next(b, len);
  size_t block_no = 0;
  bool in_block = false;
  while (k != K_EOF) {
    if (k == K_DATA) {
      if (in_block && first_block_only) break;
      if (block_no >= start_block_skip) {
        in_block = true;
        if (r.block_name.empty()) r.block_name.assign(b + 5, len - 5);
      }
      ++block_no;
      r.blocks_seen = static_cast<int>(block_no);
      k = lx.next(b, len);
      continue;
    }
    if (k == K_LOOP) {
      // tags
      std::vector<std::string> tags;
      std::string cat;
      k = lx.next(b, len);
      while (k == K_TAG) {
        std::string_view c, it;
        split_tag(b, len, c, it);
        if (tags.empty()) cat.assign(c);
        tags.emplace_back(it);
        k = lx.next(b, len);
      }
      bool wanted;
      const std::vector<std::string>* items = r.items_wanted(cat, wanted);
      int ci = -1;
      std::vector<int> colmap(tags.size(), -1);
      if (wanted) {
        ci = r.cat_for(cat, true);
        Category& C = r.cats[ci];
        C.is_loop = true;
        for (size_t j = 0; j < tags.size(); ++j) {
          bool take = items == nullptr;
          if (items)
            for (auto& w : *items)
              if (ieq(w, tags[j])) take = true;
          if (!take) continue;
          int idx = -1;
          for (size_t q = 0; q < C.items.size(); ++q)
            if (ieq(C.items[q], tags[j])) idx = static_cast<int>(q);
          if (idx < 0) {
            C.items.push_back(tags[j]);
            C.cols.emplace_back();
            idx = static_cast<int>(C.items.size() - 1);
          }
          colmap[j] = idx;
        }
      }
      const size_t nt = tags.size();
      if (nt == 0) continue;
      size_t j = 0, rows = 0;
      if (in_block && wanted) {
        Category& C = r.cats[ci];
        // values: k holds the first value token already
        while (k == K_BARE || k == K_QUOTED || k == K_TEXT) {
          int m = colmap[j];
          if (m >= 0) C.cols[m].push_back(make_span(base, k, b, len));
          if (++j == nt) {
            j = 0;
            ++rows;
          }
          k = lx.next(b, len);
        }
        C.nrows += rows;
      } else {
        while (k == K_BARE || k == K_QUOTED || k == K_TEXT) k = lx.next(b, len);
      }
      continue;
    }
    if (k == K_TAG) {
      std::string_view c, it;
      split_tag(b, len, c, it);
      bool wanted;
      const std::vector<std::string>* items = r.items_wanted(c, wanted);
      std::string cname(c), iname(it);
      k = lx.next(b, len);  // the value
      if (k == K_BARE || k == K_QUOTED || k == K_TEXT) {
        if (in_block && wanted) {
          bool take = items == nullptr;
          if (items)
            for (auto& w : *items)
              if (ieq(w, iname)) take = true;
          if (take) {
            int ci = r.cat_for(cname, true);
            Category& C = r.cats[ci];
            int idx = -1;
            for (size_t q = 0; q < C.items.size(); ++q)
              if (ieq(C.items[q], iname)) idx = static_cast<int>(q);
            if (idx < 0) {
              C.items.push_back(iname);
              C.cols.emplace_back();
              idx = static_cast<int>(C.items.size() - 1);
            }
            C.cols[idx].push_back(make_span(base, k, b, len));
            C.nrows = std::max(C.nrows, C.cols[idx].size());
          }
        }
        k = lx.next(b, len);
      }
      continue;
    }
    k = lx.next(b, len);  // stray value / reserved word
  }
}

// ---------------------------------------------------------------- interning
struct Interner {
  std::vector<std::string> strings;
  std::vector<int32_t> slots;
  std::vector<uint64_t> keys;  // per string: packed first 8 bytes
  uint64_t mask = 0;
  Interner() { rehash(1024); }
  void rehash(size_t cap) {
    slots.assign(cap, -1);
    mask = cap - 1;
    for (size_t i = 0; i < strings.size(); ++i) {
      uint64_t h = hash(strings[i].data(), strings[i].size());
      size_t s = h & mask;
      while (slots[s] >= 0) s = (s + 1) & mask;
      slots[s] = static_cast<int32_t>(i);
    }
  }
  static uint64_t hash(const char* p, size_t n) {
    uint64_t h = 1469598103934665603ull ^ n;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
      uint64_t w;
      memcpy(&w, p + i, 8);
      h = (h ^ w) * 1099511628211ull;
      h ^= h >> 29;
    }
    uint64_t w = 0;
    if (i < n) memcpy(&w, p + i, n - i);
    h = (h ^ w) * 1099511628211ull;
    h ^= h >> 32;
    return h;
  }
  int32_t get(const char* p, size_t n) {
    uint64_t h = hash(p, n);
    size_t s = h & mask;
    while (slots[s] >= 0) {
      const std::string& t = strings[slots[s]];
      if (t.size() == n && memcmp(t.data(), p, n) == 0) return slots[s];
      s = (s + 1) & mask;
    }
    strings.emplace_back(p, n);
    const auto id = static_cast<int32_t>(strings.size() - 1);
    slots[s] = id;
    if (strings.size() * 2 > slots.size()) rehash(slots.size() * 2);  // s is stale after this; return the id
    return id;
  }
};

// ---------------------------------------------------------------- number parsing
// Accepts "12.5", "-1e-3", "+3", "12.5(3)" (standard uncertainty dropped), leading blanks.
inline bool parse_double(const char* p, size_t n, double& out) {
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

inline bool parse_int(const char* p, size_t n, int64_t& out) {
  while (n && (*p == ' ' || *p == '\t')) ++p, --n;
  while (n && (p[n - 1] == ' ' || p[n - 1] == '\t')) --n;
  if (n && *p == '+') ++p, --n;
  if (!n) return false;
  auto r = std::from_chars(p, p + n, out);
  return r.ec == std::errc() && r.ptr == p + n;
}

// ---------------------------------------------------------------- PDB reader
struct PdbCols {
  std::vector<Span> group, serial, name, alt, resname, chain, resseq, icode, x, y, z, occ, bfac, elem, charge, model;
};

inline Span trimmed(const char* base, const char* line, size_t linelen, size_t a, size_t b) {
  // columns [a, b) of the line, blanks trimmed
  if (a >= linelen) return Span{static_cast<uint32_t>(line - base), 0};
  if (b > linelen) b = linelen;
  while (a < b && line[a] == ' ') ++a;
  while (b > a && line[b - 1] == ' ') --b;
  return Span{static_cast<uint32_t>(line + a - base), static_cast<uint32_t>(b - a)};
}

}  // namespace

// =====================================================================================
//                                       C ABI
// =====================================================================================
extern "C" {

struct FJResult {
  Result r;
  PdbCols pdb;
  bool is_pdb = false;
  size_t pdb_rows = 0;
};

void* fj_cif_read(const char* buf, size_t n, const char* spec, int block, int first_block_only) {
  // spec: "cat:item,item;cat2:;"  (empty spec = everything).  block = index of the data block.
  auto* h = new FJResult();
  std::string s(spec ? spec : "");
  if (s.empty()) h->r.wildcard = true;
  size_t i = 0;
  while (i < s.size()) {
    size_t semi = s.find(';', i);
    if (semi == std::string::npos) semi = s.size();
    std::string part = s.substr(i, semi - i);
    i = semi + 1;
    if (part.empty()) continue;
    size_t colon = part.find(':');
    std::string cat = part.substr(0, colon);
    std::vector<std::string> items;
    if (colon != std::string::npos) {
      size_t j = colon + 1;
      while (j <= part.size()) {
        size_t c = part.find(',', j);
        if (c == std::string::npos) c = part.size();
        if (c > j) items.push_back(part.substr(j, c - j));
        j = c + 1;
      }
    }
    h->r.want.emplace_back(cat, items);
  }
  parse_into(buf, n, h->r, first_block_only != 0, block < 0 ? 0 : static_cast<size_t>(block));
  return h;
}

void fj_free(void* h) { delete static_cast<FJResult*>(h); }

int fj_res_blocks_seen(void* h) { return static_cast<FJResult*>(h)->r.blocks_seen; }
const char* fj_res_block_name(void* h) { return static_cast<FJResult*>(h)->r.block_name.c_str(); }
int fj_res_ncats(void* h) { return static_cast<int>(static_cast<FJResult*>(h)->r.cats.size()); }
const char* fj_res_cat_name(void* h, int c) { return static_cast<FJResult*>(h)->r.cats[c].name.c_str(); }
int fj_res_cat_find(void* h, const char* name) {
  return static_cast<FJResult*>(h)->r.cat_for(name, false);
}
int fj_res_nitems(void* h, int c) { return static_cast<int>(static_cast<FJResult*>(h)->r.cats[c].items.size()); }
const char* fj_res_item_name(void* h, int c, int i) {
  return static_cast<FJResult*>(h)->r.cats[c].items[i].c_str();
}
size_t fj_res_nrows(void* h, int c) { return static_cast<FJResult*>(h)->r.cats[c].nrows; }
int fj_res_is_loop(void* h, int c) { return static_cast<FJResult*>(h)->r.cats[c].is_loop; }
const void* fj_res_col(void* h, int c, int i, size_t* n) {
  auto& col = static_cast<FJResult*>(h)->r.cats[c].cols[i];
  *n = col.size();
  return col.data();
}

// ------------------------------------------------------------------ converters
// Return the number of values that failed to parse (output left at `bad`).
size_t fj_span_f64(const char* buf, const Span* sp, size_t n, double* out, double null_value, double bad) {
  size_t nbad = 0;
  for (size_t i = 0; i < n; ++i) {
    uint32_t l = sp[i].len;
    if (l & (F_QMARK | F_DOT)) {
      out[i] = null_value;
      continue;
    }
    double v;
    if (parse_double(buf + sp[i].off, l & LEN_MASK, v)) out[i] = v;
    else out[i] = bad, ++nbad;
  }
  return nbad;
}

size_t fj_span_f32(const char* buf, const Span* sp, size_t n, float* out, float null_value, float bad) {
  size_t nbad = 0;
  for (size_t i = 0; i < n; ++i) {
    uint32_t l = sp[i].len;
    if (l & (F_QMARK | F_DOT)) {
      out[i] = null_value;
      continue;
    }
    double v;
    if (parse_double(buf + sp[i].off, l & LEN_MASK, v)) out[i] = static_cast<float>(v);
    else out[i] = bad, ++nbad;
  }
  return nbad;
}

size_t fj_span_i32(const char* buf, const Span* sp, size_t n, int32_t* out, int32_t null_value, int32_t bad) {
  size_t nbad = 0;
  for (size_t i = 0; i < n; ++i) {
    uint32_t l = sp[i].len;
    if (l & (F_QMARK | F_DOT)) {
      out[i] = null_value;
      continue;
    }
    int64_t v;
    if (parse_int(buf + sp[i].off, l & LEN_MASK, v)) out[i] = static_cast<int32_t>(v);
    else out[i] = bad, ++nbad;
  }
  return nbad;
}

// Interned ids in first-occurrence order.  null_kind: bit0 -> report '?' as its own string
// "?", bit1 -> '.' as ".".  (Always the case here: the raw text is kept; callers map.)
void* fj_span_intern(const char* buf, const Span* sp, size_t n, int32_t* ids) {
  auto* it = new Interner();
  const char* pp = nullptr;
  size_t pl = 0;
  int32_t last = -1;
  for (size_t i = 0; i < n; ++i) {
    const char* p = buf + sp[i].off;
    size_t l = sp[i].len & LEN_MASK;
    if (last >= 0 && l == pl && (l == 0 || memcmp(p, pp, l) == 0)) {
      ids[i] = last;
      continue;
    }
    last = it->get(p, l);
    pp = p;
    pl = l;
    ids[i] = last;
  }
  return it;
}
size_t fj_intern_count(void* it) { return static_cast<Interner*>(it)->strings.size(); }
const char* fj_intern_str(void* it, size_t i, size_t* len) {
  auto& s = static_cast<Interner*>(it)->strings[i];
  *len = s.size();
  return s.data();
}
void fj_intern_free(void* it) { delete static_cast<Interner*>(it); }

// One call per column: intern the column's spans, write the ids, and return the distinct strings joined by NUL
// (valid until the next call on this thread).  Returns null when the column is longer than `cap`.
const char* fj_col_strings(void* h, const char* buf, int c, int i, int32_t* ids, size_t cap, size_t* count, size_t* blob_len) {
  static thread_local std::string blob;
  auto& col = static_cast<FJResult*>(h)->r.cats[c].cols[i];
  if (col.size() > cap) return nullptr;
  Interner it;
  const Span* sp = reinterpret_cast<const Span*>(col.data());
  const char* pp = nullptr;
  size_t pl = 0;
  int32_t last = -1;
  for (size_t k = 0; k < col.size(); ++k) {
    const char* p = buf + sp[k].off;
    size_t l = sp[k].len & LEN_MASK;
    if (last >= 0 && l == pl && (l == 0 || memcmp(p, pp, l) == 0)) { ids[k] = last; continue; }
    last = it.get(p, l);
    pp = p; pl = l;
    ids[k] = last;
  }
  blob.clear();
  for (size_t k = 0; k < it.strings.size(); ++k) { if (k) blob.push_back('\0'); blob += it.strings[k]; }
  *count = it.strings.size();
  *blob_len = blob.size();
  return blob.data();
}

// 1 where the span is an unquoted ? (bit 0) or . (bit 1)
void fj_span_nulls(const Span* sp, size_t n, uint8_t* out) {
  for (size_t i = 0; i < n; ++i) out[i] = ((sp[i].len & F_QMARK) ? 1 : 0) | ((sp[i].len & F_DOT) ? 2 : 0);
}

// -------------------------------------------------------------- block index (CCD)
// Offsets of every line starting with "data_".  Returns the count; fills (start, name_len)
// arrays when non-null (capacity cap).  Threads split the buffer at line boundaries.
size_t fj_block_index(const char* buf, size_t n, int nthreads, uint64_t* start, uint32_t* name_len, size_t cap) {
  if (nthreads < 1) nthreads = 1;
  std::vector<std::vector<uint64_t>> found(nthreads);
  auto scan = [&](int t) {
    size_t a = n * t / nthreads, e = n * (t + 1) / nthreads;
    if (t > 0) {  // move to a line start
      const void* nl = memchr(buf + a, '\n', n - a);
      a = nl ? (static_cast<const char*>(nl) - buf) + 1 : n;
    }
    if (t + 1 < nthreads) {
      const void* nl = memchr(buf + e, '\n', n - e);
      e = nl ? (static_cast<const char*>(nl) - buf) + 1 : n;
    }
    size_t p = a;
    while (p < e) {
      if (p + 5 <= n && memcmp(buf + p, "data_", 5) == 0) found[t].push_back(p);
      const void* nl = memchr(buf + p, '\n', e - p);
      if (!nl) break;
      p = static_cast<const char*>(nl) - buf + 1;
    }
  };
  std::vector<std::thread> th;
  for (int t = 1; t < nthreads; ++t) th.emplace_back(scan, t);
  scan(0);
  for (auto& x : th) x.join();
  size_t total = 0;
  for (auto& f : found) total += f.size();
  if (start) {
    size_t k = 0;
    for (auto& f : found)
      for (uint64_t s : f) {
        if (k >= cap) return total;
        start[k] = s;
        size_t q = s + 5;
        while (q < n && !is_ws(buf[q])) ++q;
        name_len[k] = static_cast<uint32_t>(q - s - 5);
        ++k;
      }
  }
  return total;
}

// -------------------------------------------------------------------- PDB reader
// Reads ATOM / HETATM records.  all_models == 0: stop after the first model.
void* fj_pdb_read(const char* buf, size_t n, int all_models) {
  auto* h = new FJResult();
  h->is_pdb = true;
  PdbCols& c = h->pdb;
  size_t est = n / 80 + 16;
  for (auto* v : {&c.group, &c.serial, &c.name, &c.alt, &c.resname, &c.chain, &c.resseq, &c.icode, &c.x, &c.y,
                  &c.z, &c.occ, &c.bfac, &c.elem, &c.charge, &c.model})
    v->reserve(est);
  const char* p = buf;
  const char* end = buf + n;
  int model = 1;
  bool seen_atom_in_model = false;
  while (p < end) {
    const void* nlp = memchr(p, '\n', end - p);
    const char* le = nlp ? static_cast<const char*>(nlp) : end;
    size_t ll = le - p;
    if (ll && p[ll - 1] == '\r') --ll;
    if (ll >= 6) {
      if ((memcmp(p, "ATOM  ", 6) == 0 || memcmp(p, "HETATM", 6) == 0)) {
        bool het = p[0] == 'H';
        c.group.push_back(Span{static_cast<uint32_t>(p - buf), static_cast<uint32_t>(het ? 6 : 4)});
        c.serial.push_back(trimmed(buf, p, ll, 6, 11));
        c.name.push_back(trimmed(buf, p, ll, 12, 16));
        c.alt.push_back(trimmed(buf, p, ll, 16, 17));
        c.resname.push_back(trimmed(buf, p, ll, 17, 21 > ll ? ll : 20));
        c.chain.push_back(trimmed(buf, p, ll, 21, 22));
        c.resseq.push_back(trimmed(buf, p, ll, 22, 26));
        c.icode.push_back(trimmed(buf, p, ll, 26, 27));
        c.x.push_back(trimmed(buf, p, ll, 30, 38));
        c.y.push_back(trimmed(buf, p, ll, 38, 46));
        c.z.push_back(trimmed(buf, p, ll, 46, 54));
        c.occ.push_back(trimmed(buf, p, ll, 54, 60));
        c.bfac.push_back(trimmed(buf, p, ll, 60, 66));
        c.elem.push_back(trimmed(buf, p, ll, 76, 78));
        c.charge.push_back(trimmed(buf, p, ll, 78, 80));
        c.model.push_back(Span{static_cast<uint32_t>(model), 0});
        seen_atom_in_model = true;
      } else if (memcmp(p, "ENDMDL", 6) == 0) {
        if (!all_models && seen_atom_in_model) break;
        if (seen_atom_in_model) ++model;
        seen_atom_in_model = false;
      } else if (memcmp(p, "MODEL ", 6) == 0 && all_models) {
        // model numbers follow file order; keep our own counter
      }
    }
    p = nlp ? le + 1 : end;
  }
  h->pdb_rows = c.x.size();
  return h;
}

size_t fj_pdb_rows(void* h) { return static_cast<FJResult*>(h)->pdb_rows; }
const void* fj_pdb_col(void* h, int which) {
  PdbCols& c = static_cast<FJResult*>(h)->pdb;
  switch (which) {
    case 0: return c.group.data();
    case 1: return c.serial.data();
    case 2: return c.name.data();
    case 3: return c.alt.data();
    case 4: return c.resname.data();
    case 5: return c.chain.data();
    case 6: return c.resseq.data();
    case 7: return c.icode.data();
    case 8: return c.x.data();
    case 9: return c.y.data();
    case 10: return c.z.data();
    case 11: return c.occ.data();
    case 12: return c.bfac.data();
    case 13: return c.elem.data();
    case 14: return c.charge.data();
    case 15: return c.model.data();
  }
  return nullptr;
}

// -------------------------------------------------------------------- altloc filter
// Same rule as biotite.structure.filter_first_altloc: residue = run with equal (chain, res_id,
// ins_code, res_name) ids.  alt_id[i] is an interned id; is_null[id] marks "", ".", "?", " ";
// is_alnum[id] marks ids whose text is alphanumeric.  keep[i] receives 0/1.
void fj_first_altloc(size_t n, const int32_t* chain, const int32_t* resid, const int32_t* ins, const int32_t* resname,
                     const int32_t* alt, const uint8_t* is_null, const uint8_t* is_alnum, uint8_t* keep) {
  size_t s = 0;
  while (s < n) {
    size_t e = s + 1;
    while (e < n && chain[e] == chain[s] && resid[e] == resid[s] && ins[e] == ins[s] && resname[e] == resname[s]) ++e;
    int32_t first = -1;
    for (size_t i = s; i < e; ++i)
      if (is_alnum[alt[i]]) {
        first = alt[i];
        break;
      }
    for (size_t i = s; i < e; ++i) keep[i] = is_null[alt[i]] || (first >= 0 && alt[i] == first);
    s = e;
  }
}

// residue starts: indices where any of the id columns changes
size_t fj_residue_starts(size_t n, const int32_t* chain, const int32_t* resid, const int32_t* ins,
                         const int32_t* resname, int64_t* out) {
  size_t k = 0;
  for (size_t i = 0; i < n; ++i)
    if (i == 0 || chain[i] != chain[i - 1] || resid[i] != resid[i - 1] || ins[i] != ins[i - 1] ||
        resname[i] != resname[i - 1])
      out[k++] = static_cast<int64_t>(i);
  return k;
}

// =================================================================== writers
// Column description for the row formatters.
//   kind 0: strings   ids (int32) index a table of preformatted tokens (offsets + blob)
//   kind 1: int32     decimal
//   kind 2: float32   fixed point, `decimals` places
//   kind 3: constant  token = blob[0:offsets[0]]
struct FJCol {
  int kind;
  int decimals;
  const void* data;
  const uint32_t* offsets;  // table offsets (T + 1)
  const char* blob;
};

static inline char* put_int(char* o, int64_t v) {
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

static const double kPow10[] = {1, 10, 100, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8};

// "%.{d}f" of a float.  Fast path for moderate values; falls back to snprintf near ties.
static inline char* put_fixed(char* o, double v, int d) {
  if (!(std::fabs(v) < 1e9) || d > 8) return o + snprintf(o, 40, "%.*f", d, v);
  double scaled = std::fabs(v) * kPow10[d];
  double fl = std::floor(scaled);
  double frac = scaled - fl;
  // exact tie or too close to one: let printf decide (correct rounding of the binary value)
  if (std::fabs(frac - 0.5) < 1e-6) return o + snprintf(o, 40, "%.*f", d, v);
  uint64_t q = static_cast<uint64_t>(fl) + (frac > 0.5 ? 1 : 0);
  bool neg = std::signbit(v);  // printf keeps the sign of values that round to zero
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

// Writes `n` rows; each row is the columns joined by one space, then '\n'.  Returns bytes
// written, or (size_t)-1 when `cap` is too small.
size_t fj_write_rows(const FJCol* cols, int ncols, size_t n, char* out, size_t cap) {
  char* o = out;
  char* lim = out + cap;
  for (size_t i = 0; i < n; ++i) {
    if (static_cast<size_t>(lim - o) < 64 + static_cast<size_t>(ncols) * 40) return static_cast<size_t>(-1);
    for (int c = 0; c < ncols; ++c) {
      const FJCol& col = cols[c];
      if (c) *o++ = ' ';
      switch (col.kind) {
        case 0: {
          int32_t id = static_cast<const int32_t*>(col.data)[i];
          uint32_t a = col.offsets[id], b = col.offsets[id + 1];
          if (lim - o < static_cast<ptrdiff_t>(b - a) + 64 + (ncols - c) * 40) return static_cast<size_t>(-1);
          memcpy(o, col.blob + a, b - a);
          o += b - a;
          break;
        }
        case 1: o = put_int(o, static_cast<const int32_t*>(col.data)[i]); break;
        case 2: o = put_fixed(o, static_cast<const float*>(col.data)[i], col.decimals); break;
        case 4: o = put_fixed(o, static_cast<const double*>(col.data)[i], col.decimals); break;
        case 3: {
          uint32_t b = col.offsets[1];
          memcpy(o, col.blob, b);
          o += b;
          break;
        }
      }
    }
    *o++ = '\n';
  }
  return static_cast<size_t>(o - out);
}

// PDB ATOM/HETATM lines (80 columns).  Strings are given as tables of already-trimmed text.
//   names/resn/chain/icode/elem: ids into one shared table (offsets/blob)
// Serial and residue numbers wrap modulo 100000 / 10000 like biotite's default (no hybrid-36).
size_t fj_write_pdb(size_t n, const float* xyz, const double* occ, const double* bfac, const int32_t* resid,
                    const int32_t* name_id, const int32_t* resn_id, const int32_t* chain_id, const int32_t* icode_id,
                    const int32_t* elem_id, const uint8_t* hetero, const uint32_t* offsets, const char* blob,
                    int32_t serial0, char* out, size_t cap) {
  if (cap < n * 82 + 16) return static_cast<size_t>(-1);
  char* o = out;
  auto str = [&](int32_t id, size_t& l) {
    l = offsets[id + 1] - offsets[id];
    return blob + offsets[id];
  };
  for (size_t i = 0; i < n; ++i) {
    char line[81];
    memset(line, ' ', 80);
    memcpy(line, hetero[i] ? "HETATM" : "ATOM  ", 6);
    int64_t serial = (serial0 + static_cast<int64_t>(i)) % 100000;
    char t[32];
    int tl = snprintf(t, sizeof t, "%5lld", static_cast<long long>(serial));
    memcpy(line + 6, t, tl > 5 ? 5 : tl);
    size_t l;
    const char* nm = str(name_id[i], l);
    // atom names: one-letter elements start in column 14 unless the name has 4 characters
    size_t el;
    const char* e = str(elem_id[i], el);
    size_t start = (l >= 4 || el >= 2) ? 12 : 13;
    memcpy(line + start, nm, std::min<size_t>(l, 4));
    const char* rn = str(resn_id[i], l);
    { size_t w = std::min<size_t>(l, 3); memcpy(line + 17 + (3 - w), rn, w); }
    const char* ch = str(chain_id[i], l);
    if (l) line[21] = ch[0];
    int64_t rs = resid[i];
    rs = ((rs % 10000) + 10000) % 10000;
    tl = snprintf(t, sizeof t, "%4lld", static_cast<long long>(rs));
    memcpy(line + 22, t, 4);
    const char* ic = str(icode_id[i], l);
    if (l) line[26] = ic[0];
    char* q = t;
    tl = snprintf(t, sizeof t, "%8.3f", xyz[3 * i]);
    memcpy(line + 30, t, std::min(tl, 8));
    tl = snprintf(t, sizeof t, "%8.3f", xyz[3 * i + 1]);
    memcpy(line + 38, t, std::min(tl, 8));
    tl = snprintf(t, sizeof t, "%8.3f", xyz[3 * i + 2]);
    memcpy(line + 46, t, std::min(tl, 8));
    (void)q;
    tl = snprintf(t, sizeof t, "%6.2f", occ[i]);
    memcpy(line + 54, t, std::min(tl, 6));
    tl = snprintf(t, sizeof t, "%6.2f", bfac[i]);
    memcpy(line + 60, t, std::min(tl, 6));
    { size_t w = std::min<size_t>(el, 2); memcpy(line + 76 + (2 - w), e, w); }
    memcpy(o, line, 80);
    o += 80;
    *o++ = '\n';
  }
  return static_cast<size_t>(o - out);
}

}  // extern "C"
