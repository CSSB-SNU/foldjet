// Hot loops for the biotite-compatible layer (structure/px_compat.py).  C ABI, no globals.
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace {
constexpr uint32_t LEN_MASK = (1u << 30) - 1;
struct Span {
  uint32_t off;
  uint32_t len;  // low 30 bits length, top two bits null flags (same layout as fjstruct_io.cpp)
};
static_assert(sizeof(Span) == 8);
}  // namespace

extern "C" {

// Longest span, whether any byte is >= 0x80, whether any span holds a newline.
void fj_px_span_info(const char* buf, const Span* sp, size_t n, int64_t* maxlen, int32_t* nonascii, int32_t* has_nl) {
  int64_t mx = 0;
  int32_t na = 0, nl = 0;
  for (size_t i = 0; i < n; ++i) {
    const char* p = buf + sp[i].off;
    size_t l = sp[i].len & LEN_MASK;
    if (static_cast<int64_t>(l) > mx) mx = static_cast<int64_t>(l);
    for (size_t k = 0; k < l; ++k) {
      unsigned char c = static_cast<unsigned char>(p[k]);
      na |= (c >= 0x80);
      nl |= (c == '\n');
    }
  }
  *maxlen = mx;
  *nonascii = na;
  *has_nl = nl;
}

// Spans as a numpy 'U<width>' array body (UCS4, zero padded); ASCII only.
void fj_px_span_ucs4(const char* buf, const Span* sp, size_t n, uint32_t* out, int64_t width) {
  const size_t w = static_cast<size_t>(width);
  for (size_t i = 0; i < n; ++i) {
    const unsigned char* p = reinterpret_cast<const unsigned char*>(buf + sp[i].off);
    size_t l = sp[i].len & LEN_MASK;
    uint32_t* o = out + i * w;
    for (size_t k = 0; k < l; ++k) o[k] = p[k];
    for (size_t k = l; k < w; ++k) o[k] = 0;
  }
}

}  // extern "C"
