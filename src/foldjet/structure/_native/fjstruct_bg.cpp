// BoltzGen compatibility helpers (gemmi / biotite replacement): kept apart from fjstruct_io.cpp.
//   fjbg_intern_*   : span interner (first-occurrence ids).  Same job as fj_span_intern, which returns a wrong id for the
//                     string that triggers its table growth (rehash invalidates the slot index); this one does not.
#include <cstdint>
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
