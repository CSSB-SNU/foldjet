// Typed looped-category writer for mmCIF output (the text biotite's CIFCategory builds for a
// loop, from typed numpy columns instead of strings).
//
// Every value is turned into its text the way numpy's ``astype(str)`` does (shortest
// round-trip digits; positional notation for 1e-4 <= |x| < 1e6 (float32) / 1e16 (float64), scientific otherwise), CIF
// escaped (quotes / multi-line ``;`` block / empty ``''``), left-justified to the longest
// escaped value of its column + 1 (width in code points), the columns of a row joined, and the
// row stripped; rows are joined with '\n' and the text ends with '\n'.
//
// Column kinds: 0 UCS-4 string (``width`` code units, NUL padded), 1 int32, 2 int64,
// 3 float32, 4 float64, 5 bool (uint8), 6 uint8 (as integers).  String columns may carry a
// mask (1 -> '.', 2 -> '?'); a mask on a non-string column is rejected by the caller.
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct OutCol {
  int32_t kind;
  int32_t pad;
  int64_t width;
  const void* data;
  const uint8_t* mask;
};

inline bool py_space(unsigned char c) { return c == ' ' || (c >= 9 && c <= 13) || (c >= 0x1c && c <= 0x1f); }

// numpy-style text of a finite/non-finite binary float, from its shortest digits.
template <class T>
size_t fmt_float(T v, char* out) {
  char* o = out;
  if (std::isnan(v)) { memcpy(o, "nan", 3); return 3; }
  if (std::isinf(v)) {
    if (v < 0) *o++ = '-';
    memcpy(o, "inf", 3);
    return static_cast<size_t>(o - out) + 3;
  }
  if (v == 0) {
    if (std::signbit(v)) *o++ = '-';
    memcpy(o, "0.0", 3);
    return static_cast<size_t>(o - out) + 3;
  }
  char tmp[64];
  auto r = std::to_chars(tmp, tmp + sizeof(tmp), v, std::chars_format::scientific);
  // tmp = [-]d[.ddd]e[+-]XX
  const char* p = tmp;
  if (*p == '-') { *o++ = '-'; ++p; }
  char digits[40];
  int nd = 0;
  while (p < r.ptr && *p != 'e') {
    if (*p != '.') digits[nd++] = *p;
    ++p;
  }
  ++p;  // 'e'
  int sign = 1;
  if (*p == '-') { sign = -1; ++p; } else if (*p == '+') ++p;
  int e = 0;
  while (p < r.ptr) e = e * 10 + (*p++ - '0');
  e *= sign;
  double av = std::fabs(static_cast<double>(v));
  const double upper = sizeof(T) == 4 ? 1e6 : 1e16;  // numpy: float32 turns scientific at 1e6, float64 at 1e16
  bool positional = (av < upper) && (av >= 1e-4);
  if (positional) {
    if (e >= 0) {
      for (int i = 0; i <= e; ++i) *o++ = i < nd ? digits[i] : '0';
      *o++ = '.';
      if (nd > e + 1) { for (int i = e + 1; i < nd; ++i) *o++ = digits[i]; }
      else *o++ = '0';
    } else {
      *o++ = '0'; *o++ = '.';
      for (int i = 0; i < -e - 1; ++i) *o++ = '0';
      for (int i = 0; i < nd; ++i) *o++ = digits[i];
    }
  } else {
    *o++ = digits[0];
    if (nd > 1) { *o++ = '.'; for (int i = 1; i < nd; ++i) *o++ = digits[i]; }
    *o++ = 'e';
    *o++ = e < 0 ? '-' : '+';
    int ae = e < 0 ? -e : e;
    if (ae < 10) *o++ = '0';
    auto q = std::to_chars(o, o + 8, ae);
    o = q.ptr;
  }
  return static_cast<size_t>(o - out);
}

inline void put_utf8(std::string& s, uint32_t c) {
  if (c < 0x80) s.push_back(static_cast<char>(c));
  else if (c < 0x800) { s.push_back(static_cast<char>(0xC0 | (c >> 6))); s.push_back(static_cast<char>(0x80 | (c & 63))); }
  else if (c < 0x10000) {
    s.push_back(static_cast<char>(0xE0 | (c >> 12))); s.push_back(static_cast<char>(0x80 | ((c >> 6) & 63)));
    s.push_back(static_cast<char>(0x80 | (c & 63)));
  } else {
    s.push_back(static_cast<char>(0xF0 | (c >> 18))); s.push_back(static_cast<char>(0x80 | ((c >> 12) & 63)));
    s.push_back(static_cast<char>(0x80 | ((c >> 6) & 63))); s.push_back(static_cast<char>(0x80 | (c & 63)));
  }
}

// Append the escaped text of a code-point string; returns its length in code points.
size_t escape_append(std::string& out, const uint32_t* s, size_t n) {
  bool nl = false, sq = false, dq = false, sp = false, tab = false;
  for (size_t i = 0; i < n; ++i) {
    uint32_t c = s[i];
    if (c == '\n') nl = true;
    else if (c == '\'') sq = true;
    else if (c == '"') dq = true;
    else if (c == ' ') sp = true;
    else if (c == '\t') tab = true;
  }
  const char* pre = "";
  const char* post = "";
  if (nl || (sq && dq)) { pre = "\n;"; post = "\n;\n"; }
  else if (n == 0) { out += "''"; return 2; }
  else if (s[0] == '_') { pre = "'"; post = "'"; }
  else if (sq) { pre = "\""; post = "\""; }
  else if (dq || sp || tab) { pre = "'"; post = "'"; }
  out += pre;
  for (size_t i = 0; i < n; ++i) put_utf8(out, s[i]);
  out += post;
  return strlen(pre) + n + strlen(post);
}

struct Tokens {
  std::string blob;
  std::vector<uint32_t> off;  // nrows + 1
  size_t width = 0;           // longest token (code points)
};

}  // namespace

extern "C" {

// Returns the byte count written, or (size_t)-2 with *need set when ``cap`` is too small, or
// (size_t)-1 for an unsupported column kind.
size_t fj_out_looped(const OutCol* cols, int ncols, size_t nrows, char* out, size_t cap, size_t* need) {
  std::vector<Tokens> toks(ncols);
  char buf[96];
  std::vector<uint32_t> tmp;
  for (int c = 0; c < ncols; ++c) {
    Tokens& t = toks[c];
    t.off.resize(nrows + 1);
    t.off[0] = 0;
    const OutCol& col = cols[c];
    for (size_t r = 0; r < nrows; ++r) {
      size_t len = 0;
      size_t before = t.blob.size();
      if (col.kind == 0) {
        size_t w = static_cast<size_t>(col.width);
        const uint32_t* s = static_cast<const uint32_t*>(col.data) + r * w;
        uint8_t m = col.mask ? col.mask[r] : 0;
        if (m == 1) { t.blob += '.'; len = 1; }
        else if (m == 2) { t.blob += '?'; len = 1; }
        else {
          size_t n = w;
          while (n && s[n - 1] == 0) --n;
          len = escape_append(t.blob, s, n);
        }
      } else {
        size_t n = 0;
        switch (col.kind) {
          case 1: { auto q = std::to_chars(buf, buf + sizeof(buf), static_cast<const int32_t*>(col.data)[r]); n = q.ptr - buf; break; }
          case 2: { auto q = std::to_chars(buf, buf + sizeof(buf), static_cast<const int64_t*>(col.data)[r]); n = q.ptr - buf; break; }
          case 3: n = fmt_float<float>(static_cast<const float*>(col.data)[r], buf); break;
          case 4: n = fmt_float<double>(static_cast<const double*>(col.data)[r], buf); break;
          case 5: {
            bool b = static_cast<const uint8_t*>(col.data)[r] != 0;
            n = b ? 4 : 5;
            memcpy(buf, b ? "True" : "False", n);
            break;
          }
          case 6: { auto q = std::to_chars(buf, buf + sizeof(buf), static_cast<unsigned>(static_cast<const uint8_t*>(col.data)[r])); n = q.ptr - buf; break; }
          default: return static_cast<size_t>(-1);
        }
        t.blob.append(buf, n);
        len = n;
      }
      if (len > t.width) t.width = len;
      t.off[r + 1] = static_cast<uint32_t>(t.blob.size());
      (void)before;
    }
  }
  // exact size: per row, the padded columns minus the stripped tail, + '\n'
  std::vector<size_t> colw(ncols);
  size_t total_w = 0;
  for (int c = 0; c < ncols; ++c) { colw[c] = toks[c].width + 1; total_w += colw[c]; }
  // byte size bound: token bytes + padding spaces + newline per row
  size_t bytes = 0;
  for (int c = 0; c < ncols; ++c) bytes += toks[c].blob.size();
  bytes += nrows * (total_w + 1) + 16;
  if (bytes > cap) { *need = bytes; return static_cast<size_t>(-2); }
  char* o = out;
  std::string row;
  for (size_t r = 0; r < nrows; ++r) {
    row.clear();
    for (int c = 0; c < ncols; ++c) {
      const Tokens& t = toks[c];
      size_t b = t.off[r], e = t.off[r + 1];
      // code points of this token
      size_t cps = 0;
      for (size_t i = b; i < e; ++i) cps += (static_cast<unsigned char>(t.blob[i]) & 0xC0) != 0x80;
      row.append(t.blob, b, e - b);
      row.append(colw[c] - cps, ' ');
    }
    size_t a = 0, z = row.size();
    while (a < z && py_space(static_cast<unsigned char>(row[a]))) ++a;
    while (z > a && py_space(static_cast<unsigned char>(row[z - 1]))) --z;
    memcpy(o, row.data() + a, z - a);
    o += z - a;
    *o++ = '\n';
  }
  return static_cast<size_t>(o - out);
}

}  // extern "C"
