// Xenithium · muse arch: which host rows hold which image, and the virtual token ids that name them.
//
// The prefix cache compares prompts by token id, so an id may only ever name one image's content. Rows are reused;
// ids are not: an image gets its ids once, by content, and keeps them after its rows went to another image (the same
// image sent again is encoded again, under the same ids).
#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace xenithium::arch::muse {

class ImageRows {
 public:
  struct Key {  // the decoded pixels: two 64-bit hashes and the size
    uint64_t a = 0, b = 0;
    int w = 0, h = 0;
    bool operator<(const Key &o) const { return a != o.a ? a < o.a : b != o.b ? b < o.b : w != o.w ? w < o.w : h < o.h; }
  };
  static Key key_of(const uint8_t *p, size_t n, int w, int h) {
    Key k{1469598103934665603ull, 0x9E3779B97F4A7C15ull, w, h};
    for (size_t i = 0; i < n; ++i) {
      k.a = (k.a ^ p[i]) * 1099511628211ull;
      k.b = (k.b + p[i] + 1) * 0xD6E8FEB86659FD93ull;
      k.b ^= k.b >> 32;
    }
    return k;
  }
  struct Grant {
    int64_t base = -1;  // the first virtual id; -1 = not granted
    int count = 0;
    std::shared_ptr<void> lease;  // the rows stay while it lives
  };

  ImageRows(int64_t vocab, int64_t rows) : s_(std::make_shared<State>()) { s_->vocab = s_->next = vocab, s_->cap = rows; }

  // The image when its rows are still held (nothing to encode); base -1 otherwise.
  Grant find(const Key &key, uint64_t owner) {
    std::lock_guard<std::mutex> lk(s_->mu);
    auto it = s_->by_key.find(key);
    return it == s_->by_key.end() || it->second.row < 0 ? Grant{} : grant(it->second, owner);
  }

  // Rows for an encoded image of n tokens; fill(row) writes them (under the lock). Gives up the least recently used
  // images no request holds, then waits up to `wait` for another request's. base -1 = no room (or out of ids).
  template <class Fill>
  Grant add(const Key &key, int n, uint64_t owner, std::chrono::milliseconds wait, Fill &&fill) {
    if (n <= 0 || n > s_->cap) return {};
    const auto deadline = std::chrono::steady_clock::now() + wait;
    std::unique_lock<std::mutex> lk(s_->mu);
    for (;;) {
      auto it = s_->by_key.find(key);  // again after every wait: another request may have added it
      if (it != s_->by_key.end() && it->second.row >= 0) return grant(it->second, owner);
      int64_t row = s_->gap(n);
      while (row < 0 && s_->evict()) row = s_->gap(n);
      if (row >= 0) {
        if (it == s_->by_key.end()) {
          if (s_->next + n > INT32_MAX) return {};
          Entry e;
          e.base = s_->next, e.n = n;
          s_->next += n;
          it = s_->by_key.emplace(key, std::move(e)).first;
          s_->by_base[it->second.base] = &it->second;  // map nodes do not move
        }
        fill(row);
        it->second.row = row;
        return grant(it->second, owner);
      }
      bool other = false;  // rows only the caller holds are not freed by waiting
      for (const auto &kv : s_->by_key) other = other || (kv.second.row >= 0 && kv.second.refs > 0 && (owner == 0 || !kv.second.holders.count(owner)));
      if (!other || s_->cv.wait_until(lk, deadline) == std::cv_status::timeout) return {};
    }
  }

  // The row a virtual id names now, its image kept in place while `pin` lives; -1 when the image is gone (its request
  // was cancelled). What the caller then feeds is not the image, so the ids are retired: no later prompt gets them.
  int64_t row_of(int64_t id, std::shared_ptr<void> &pin) {
    std::lock_guard<std::mutex> lk(s_->mu);
    auto b = s_->by_base.upper_bound(id);
    if (b == s_->by_base.begin()) return -1;
    Entry &e = *(--b)->second;
    if (id >= e.base + e.n) return -1;
    if (e.row < 0) {
      s_->by_base.erase(b);
      for (auto it = s_->by_key.begin(); it != s_->by_key.end(); ++it)
        if (&it->second == &e) {
          s_->by_key.erase(it);
          break;
        }
      return -1;
    }
    pin = grant(e, 0).lease;
    return e.row + (id - e.base);
  }

 private:
  struct Entry {
    int64_t base = 0, row = -1;  // row -1: only the ids are kept
    int n = 0, refs = 0;
    std::unordered_map<uint64_t, int> holders;  // owner -> its leases
    uint64_t used = 0;
  };
  struct State {
    std::mutex mu;
    std::condition_variable cv;
    std::map<Key, Entry> by_key;
    std::map<int64_t, Entry *> by_base;
    int64_t vocab = 0, next = 0, cap = 0;
    uint64_t tick = 0;
    int64_t gap(int n) const {  // first fit between the held images
      std::vector<std::pair<int64_t, int>> u;
      for (const auto &kv : by_key)
        if (kv.second.row >= 0) u.push_back({kv.second.row, kv.second.n});
      std::sort(u.begin(), u.end());
      int64_t at = 0;
      for (const auto &x : u) {
        if (x.first - at >= n) return at;
        at = x.first + x.second;
      }
      return cap - at >= n ? at : -1;
    }
    bool evict() {
      Entry *v = nullptr;
      for (auto &kv : by_key)
        if (kv.second.row >= 0 && kv.second.refs == 0 && (!v || kv.second.used < v->used)) v = &kv.second;
      if (v) v->row = -1;
      return v != nullptr;
    }
  };
  Grant grant(Entry &e, uint64_t owner) {  // under the lock
    ++e.refs, ++e.holders[owner], e.used = ++s_->tick;
    auto st = s_;
    Entry *p = &e;  // an entry with a lease is neither evicted nor retired
    return {e.base, e.n, std::shared_ptr<void>(nullptr, [st, p, owner](void *) {
              {
                std::lock_guard<std::mutex> lk(st->mu);
                --p->refs;
                auto h = p->holders.find(owner);
                if (h != p->holders.end() && --h->second <= 0) p->holders.erase(h);
              }
              st->cv.notify_all();
            })};
  }
  std::shared_ptr<State> s_;
};

}  // namespace xenithium::arch::muse
