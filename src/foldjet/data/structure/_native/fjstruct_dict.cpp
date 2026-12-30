// foldjet/structure/_native/fjstruct_dict.cpp
//
// Flat CIF dictionary parse, multi-threaded and lazy: the tokens and the state machine of
// foldjet.data.featurise.cif.parse ({"data_": [name], "_cat.item": [values]}), see
// fjstruct_util.cpp for the grammar notes.  The buffer is cut into line-aligned chunks that
// never split a ';' text field (the parity of ';' lines before each cut is counted first);
// chunks are tokenised in parallel into (offset, length) tokens; one serial pass over the
// structural tokens (tags, loop_, key/value pairs; loop values are skipped in strides)
// records for every key a few (first token, stride, count) segments.  A column's bytes are
// gathered only when asked for.  Results are the same for any thread count.
// status: 0 ok; 1 non-ASCII, 2 open quote, 3 no data_ header, 4 value without tag,
//         5 repeated tag inside one loop, 6 too large: the caller uses the Python parser.
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "fjstruct_pool.h"

namespace {
using fjpool::parallel;

struct Tok {
  uint32_t off, len;  // off bit 31 set: offset into the owning chunk's arena
};
constexpr uint32_t kArena = 0x80000000u;

struct Chunk {
  std::vector<Tok> toks;
  std::string arena;
  std::vector<uint32_t> loopw;  // local indices of "loop_" tokens
  int status = 0;
};

constexpr uint64_t kName = ~uint64_t(0);

struct Seg {
  uint64_t start;   // global token index of the first value
  uint64_t stride;
  uint64_t count;
};

struct Dict {
  const char* buf = nullptr;
  size_t n = 0;
  std::vector<Chunk> chunks;
  std::vector<uint64_t> base;  // global index of each chunk's first token (+ total)
  std::vector<std::string> keys;
  std::vector<std::vector<Seg>> segs;
  std::string data_name;
  std::string kpool;
  std::vector<int64_t> counts;
};

inline bool sp(char c) { return c == ' ' || c == '\t'; }
inline bool rs(char c) { return c == ' ' || (c >= 9 && c <= 13) || (c >= 0x1c && c <= 0x1f); }

inline bool is_loop_word(const char* p, size_t n) {
  if (n != 5) return false;
  char b[5];
  for (int i = 0; i < 5; ++i) b[i] = (p[i] >= 'A' && p[i] <= 'Z') ? static_cast<char>(p[i] + 32) : p[i];
  return memcmp(b, "loop_", 5) == 0;
}

// tokenise [a, e) (a at a line start outside any text field; e a line start or n)
int tokenise(const char* buf, size_t n, size_t a, size_t e, Chunk& c) {
  size_t p = a;
  c.toks.reserve((e - a) / 6 + 16);
  auto push = [&](const char* s, size_t l) {
    if (is_loop_word(s, l)) c.loopw.push_back(static_cast<uint32_t>(c.toks.size()));
    c.toks.push_back(Tok{static_cast<uint32_t>(s - buf), static_cast<uint32_t>(l)});
  };
  while (p < e) {
    size_t le;
    {
      const void* nl = memchr(buf + p, '\n', n - p);
      le = nl ? static_cast<size_t>(static_cast<const char*>(nl) - buf) : n;
    }
    const char* line = buf + p;
    size_t L = le - p;
    p = le + 1;
    if (L == 0 || line[0] == '#') continue;
    if (line[0] == ';') {
      std::string field(line + 1, L - 1);
      while (!field.empty() && rs(field.back())) field.pop_back();
      while (p <= n) {
        const void* nl = p < n ? memchr(buf + p, '\n', n - p) : nullptr;
        size_t e2 = nl ? static_cast<size_t>(static_cast<const char*>(nl) - buf) : n;
        bool atend = p >= n;
        const char* more = buf + p;
        size_t m = e2 - p;
        p = e2 + 1;
        while (m && rs(more[m - 1])) --m;
        if (m && more[0] == ';') break;
        field.push_back('\n');
        field.append(more, m);
        if (atend || e2 >= n) {
          if (e2 >= n) {
            p = n + 1;
            break;
          }
        }
      }
      uint32_t off = static_cast<uint32_t>(c.arena.size());
      c.arena += field;
      if (is_loop_word(field.data(), field.size())) c.loopw.push_back(static_cast<uint32_t>(c.toks.size()));
      c.toks.push_back(Tok{off | kArena, static_cast<uint32_t>(field.size())});
      continue;
    }
    size_t i = 0;
    while (i < L) {
      while (i < L && sp(line[i])) ++i;
      if (i == L || line[i] == '#') break;
      if (line[i] == '"' || line[i] == '\'') {
        char q = line[i++];
        size_t st = i;
        for (;;) {
          const void* x = memchr(line + i, q, L - i);
          if (!x) return 2;
          i = static_cast<size_t>(static_cast<const char*>(x) - line);
          if (i + 1 == L || sp(line[i + 1])) break;
          ++i;
        }
        push(line + st, i - st);
        ++i;
      } else {
        size_t st = i++;
        while (i < L && !sp(line[i])) ++i;
        push(line + st, i - st);
      }
    }
  }
  return 0;
}

struct Cursor {
  const Dict* d;
  size_t ci = 0;
  std::string_view at(uint64_t g) {
    while (g >= d->base[ci + 1]) ++ci;
    while (g < d->base[ci]) --ci;
    const Chunk& c = d->chunks[ci];
    const Tok& t = c.toks[g - d->base[ci]];
    if (t.off & kArena) return std::string_view(c.arena.data() + (t.off & ~kArena), t.len);
    return std::string_view(d->buf + t.off, t.len);
  }
};

}  // namespace

extern "C" {

void* fj_dp_parse(const char* buf, size_t n, int nt, int* status) {
  *status = 0;
  auto d = std::make_unique<Dict>();
  d->buf = buf;
  d->n = n;
  if (n >= (size_t(1) << 31) - 8) {
    *status = 6;
    return nullptr;
  }
  if (nt < 1) nt = 1;
  const size_t S = 256u << 10;
  size_t nslice = (n + S - 1) / S;
  if (nslice == 0) nslice = 1;
  // pass 1: ';'-line counts and the non-ASCII check per slice
  std::vector<uint32_t> semi(nslice, 0);
  std::atomic<int> nonascii{0};
  {
    std::atomic<size_t> next{0};
    parallel(std::max<int>(1, std::min<int>(nt, static_cast<int>(nslice))), [&](int) {
      for (;;) {
        size_t s = next.fetch_add(1);
        if (s >= nslice) return;
        size_t a = s * S, e = std::min(n, a + S);
        uint64_t orw = 0;
        size_t i = a;
        for (; i + 8 <= e; i += 8) {
          uint64_t w;
          memcpy(&w, buf + i, 8);
          orw |= w;
        }
        for (; i < e; ++i) orw |= static_cast<unsigned char>(buf[i]);
        if (orw & 0x8080808080808080ull) nonascii.store(1);
        uint32_t cnt = 0;
        if (a == 0 && n > 0 && buf[0] == ';') ++cnt;
        size_t q = a == 0 ? 0 : a - 1;  // a '\n' at q makes q+1 a line start
        while (q < e) {
          const void* nl = memchr(buf + q, '\n', e - q);
          if (!nl) break;
          size_t pos = static_cast<size_t>(static_cast<const char*>(nl) - buf);
          if (pos + 1 >= a && pos + 1 < e && pos + 1 < n && buf[pos + 1] == ';') ++cnt;
          q = pos + 1;
        }
        semi[s] = cnt;
      }
    });
  }
  if (nonascii.load()) {
    *status = 1;
    return nullptr;
  }
  // chunk boundaries: first line start >= slice start with an even number of ';' lines before
  std::vector<size_t> bound(nslice + 1, n);
  bound[0] = 0;
  {
    std::vector<uint32_t> par(nslice + 1, 0);
    for (size_t s = 0; s < nslice; ++s) par[s + 1] = (par[s] + semi[s]) & 1;
    std::atomic<size_t> next{1};
    parallel(std::max<int>(1, std::min<int>(nt, static_cast<int>(nslice))), [&](int) {
      for (;;) {
        size_t s = next.fetch_add(1);
        if (s >= nslice) return;
        size_t a = s * S;
        // first line start >= a
        size_t p = a;
        if (buf[a - 1] != '\n') {
          const void* nl = memchr(buf + a, '\n', n - a);
          p = nl ? static_cast<size_t>(static_cast<const char*>(nl) - buf) + 1 : n;
        }
        uint32_t inside = par[s];  // parity before the line at a (all ';' lines before a); lines in [a,p) cannot start
        // the parity before line p equals par[s] only if no ';' line starts in [a, p): none can (p is the first)
        while (inside && p < n) {
          const void* nl = memchr(buf + p, '\n', n - p);
          size_t le = nl ? static_cast<size_t>(static_cast<const char*>(nl) - buf) : n;
          bool semi_line = buf[p] == ';';
          p = le + 1;
          if (semi_line) inside = 0;
        }
        bound[s] = std::min(p, n);
      }
    });
    for (size_t s = 1; s <= nslice; ++s)
      if (bound[s] < bound[s - 1]) bound[s] = bound[s - 1];
    bound[nslice] = n;
  }
  d->chunks.resize(nslice);
  {
    std::atomic<size_t> next{0};
    std::atomic<int> bad{0};
    parallel(std::max<int>(1, std::min<int>(nt, static_cast<int>(nslice))), [&](int) {
      for (;;) {
        size_t s = next.fetch_add(1);
        if (s >= nslice || bad.load()) return;
        if (bound[s] >= bound[s + 1]) continue;
        int st = tokenise(buf, n, bound[s], bound[s + 1], d->chunks[s]);
        if (st) {
          d->chunks[s].status = st;
          bad.store(st);
        }
      }
    });
    if (bad.load()) {
      *status = bad.load();
      return nullptr;
    }
  }
  d->base.assign(nslice + 1, 0);
  for (size_t s = 0; s < nslice; ++s) d->base[s + 1] = d->base[s] + d->chunks[s].toks.size();
  const uint64_t ntok = d->base[nslice];
  std::vector<uint64_t> loopw;
  for (size_t s = 0; s < nslice; ++s)
    for (uint32_t l : d->chunks[s].loopw) loopw.push_back(d->base[s] + l);
  if (ntok == 0) {
    *status = 3;
    return nullptr;
  }
  Cursor cur{d.get()};
  {
    std::string_view t0 = cur.at(0);
    if (t0.size() < 5 || t0.substr(0, 5) != "data_") {
      *status = 3;
      return nullptr;
    }
    d->data_name.assign(t0.substr(5));
  }
  std::unordered_map<std::string, size_t> index;
  auto get = [&](std::string_view k, bool reset) -> size_t {
    auto it = index.find(std::string(k));
    if (it == index.end()) {
      d->keys.emplace_back(k);
      d->segs.emplace_back();
      index.emplace(std::string(k), d->keys.size() - 1);
      return d->keys.size() - 1;
    }
    if (reset) d->segs[it->second].clear();
    return it->second;
  };
  size_t dk = get("data_", false);
  d->segs[dk].push_back(Seg{kName, 1, 1});  // the name: special-cased when read
  bool in_loop = false;
  std::vector<size_t> columns;
  uint64_t loop_t0 = 0;  // global index of the first token after the loop's tag lines
  std::string key;
  bool have_key = false;
  uint64_t t = 1;
  while (t < ntok) {
    std::string_view tok = cur.at(t);
    if (is_loop_word(tok.data(), tok.size())) {
      in_loop = true;
      columns.clear();
      loop_t0 = t + 1;
      ++t;
      continue;
    }
    if (in_loop) {
      if (t == loop_t0 && !tok.empty() && tok[0] == '_') {  // a tag line
        size_t k = get(tok, true);
        if (std::find(columns.begin(), columns.end(), k) != columns.end()) {
          *status = 5;
          return nullptr;
        }
        columns.push_back(k);
        loop_t0 = t + 1;
        ++t;
        continue;
      }
      if (columns.empty()) {
        *status = 4;
        return nullptr;
      }
      // one run of values from loop_t0 = t: ends at the next loop_ token or at a '_' token in column 0
      const uint64_t nc = columns.size(), t0 = t;
      uint64_t lim = ntok;
      auto lw = std::lower_bound(loopw.begin(), loopw.end(), t0);
      if (lw != loopw.end()) lim = *lw;
      uint64_t end = lim;
      for (uint64_t j = t0 + nc; j < lim; j += nc) {
        std::string_view x = cur.at(j);
        if (!x.empty() && x[0] == '_') {
          end = j;
          break;
        }
      }
      for (uint64_t c = 0; c < nc; ++c) {
        if (t0 + c >= end) break;
        d->segs[columns[c]].push_back(Seg{t0 + c, nc, (end - (t0 + c) + nc - 1) / nc});
      }
      t = end;
      if (t < ntok) {
        std::string_view x = cur.at(t);
        if (!is_loop_word(x.data(), x.size())) in_loop = false;  // '_' in column 0: the loop is over, a key follows
      }
      continue;
    }
    if (!have_key || key.empty()) {
      key.assign(tok);
      have_key = !key.empty();
    } else {
      size_t k = get(key, false);
      d->segs[k].push_back(Seg{t, 1, 1});
      key.clear();
      have_key = false;
    }
    ++t;
  }
  for (size_t k = 0; k < d->keys.size(); ++k) {
    if (k) d->kpool.push_back('\0');
    d->kpool += d->keys[k];
    int64_t c = 0;
    for (auto& s : d->segs[k]) c += static_cast<int64_t>(s.count);
    d->counts.push_back(c);
  }
  return d.release();
}

void fj_dp_free(void* h) { delete static_cast<Dict*>(h); }
const char* fj_dp_keys(void* h, size_t* len, size_t* nkeys) {
  auto* d = static_cast<Dict*>(h);
  *len = d->kpool.size();
  *nkeys = d->keys.size();
  return d->kpool.data();
}
const int64_t* fj_dp_counts(void* h) { return static_cast<Dict*>(h)->counts.data(); }

// bytes of column k: its values joined by '\0'
size_t fj_dp_column_size(void* h, size_t k) {
  auto* d = static_cast<Dict*>(h);
  Cursor cur{d};
  size_t total = 0, cnt = 0;
  for (auto& s : d->segs[k])
    for (uint64_t i = 0, g = s.start; i < s.count; ++i, g += s.stride) total += (g == kName ? d->data_name.size() : cur.at(g).size()), ++cnt;
  return cnt ? total + cnt - 1 : 0;
}
void fj_dp_column_fill(void* h, size_t k, char* out) {
  auto* d = static_cast<Dict*>(h);
  Cursor cur{d};
  bool first = true;
  for (auto& s : d->segs[k])
    for (uint64_t i = 0, g = s.start; i < s.count; ++i, g += s.stride) {
      if (!first) *out++ = '\0';
      first = false;
      std::string_view v = g == kName ? std::string_view(d->data_name) : cur.at(g);
      memcpy(out, v.data(), v.size());
      out += v.size();
    }
}

}  // extern "C"
