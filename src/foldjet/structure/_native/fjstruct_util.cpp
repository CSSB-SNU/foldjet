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
