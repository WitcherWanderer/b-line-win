// Host-only gate for the prefix cache past images: the ids Muse's image store hands out (arch/muse/image_rows.hpp) name
// one image's content for good, and core::BatchEngine continues a prompt past such ids (StepModel::media_ids_unique),
// but still stops at the first image of a model whose ids are reused. No GPU, no checkpoint.
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "xenithium/arch/muse/image_rows.hpp"
#include "xenithium/core/batch_engine.hpp"

using namespace xenithium;
using arch::muse::ImageRows;

static int passed = 0, failed = 0;
static void expect(bool ok, const std::string &what) {
  (ok ? passed : failed)++;
  if (!ok) std::printf("FAILED: %s\n", what.c_str());
}

static constexpr int kVocab = 1000;
static constexpr auto kNow = std::chrono::milliseconds(50);

static ImageRows::Key key(int i) {
  const uint8_t b[4] = {static_cast<uint8_t>(i), 7, 9, static_cast<uint8_t>(i >> 8)};
  return ImageRows::key_of(b, 4, 2, 2);
}

static void rows_cases() {
  std::vector<int> pool(100, -1);
  auto fill = [&](int tag, int n) { return [&pool, tag, n](int64_t r) { std::fill_n(pool.begin() + r, n, tag); }; };
  ImageRows ir(kVocab, 100);
  std::shared_ptr<void> pin;
  auto a = ir.add(key(1), 40, 1, kNow, fill(1, 40));
  auto b = ir.add(key(2), 40, 1, kNow, fill(2, 40));
  const int64_t ia = a.base, ib = b.base;
  expect(ia == kVocab && ib == kVocab + 40, "ids start at the vocabulary and do not overlap");
  expect(ir.find(key(1), 2).base == ia && ir.find(key(3), 2).base < 0, "an image sent again keeps its ids; an unknown one is not found");
  expect(ir.add(key(3), 40, 1, std::chrono::seconds(20), fill(3, 40)).base < 0, "a request does not wait for its own rows");
  expect(ir.add(key(3), 40, 2, kNow, fill(3, 40)).base < 0 && pool[0] == 1 && pool[40] == 2, "held rows are not overwritten");
  a = {};
  auto c = ir.add(key(3), 40, 2, kNow, fill(3, 40));
  expect(c.base == kVocab + 80 && pool[0] == 3, "a third image takes the freed rows under new ids");
  expect(ir.find(key(1), 2).base < 0, "the displaced image has to be encoded again");
  b = {};
  a = ir.add(key(1), 40, 3, kNow, fill(1, 40));
  expect(a.base == ia && pool[40] == 1, "and comes back under its old ids on other rows");
  const int64_t r = ir.row_of(ia + 5, pin);
  expect(r == 45 && pool[static_cast<size_t>(r)] == 1, "an id leads to the row that holds it now");
  a = {};
  expect(ir.add(key(2), 40, 4, kNow, fill(2, 40)).base < 0, "a pinned image stays though its request ended");
  pin.reset();
  b = ir.add(key(2), 40, 4, kNow, fill(2, 40));
  expect(b.base == ib, "without the pin its rows are free");
  expect(ir.row_of(ia, pin) == -1, "an image that is gone has no row");
  b = {}, c = {};
  a = ir.add(key(1), 40, 5, kNow, fill(1, 40));
  expect(a.base > kVocab + 80, "its ids were retired then: something else was fed under them");
  expect(ir.row_of(ia, pin) == -1 && ir.row_of(kVocab - 1, pin) == -1 && ir.row_of(1 << 30, pin) == -1, "unknown ids have no row");
  expect(ir.add(key(9), 101, 1, kNow, fill(9, 0)).base < 0, "an image over the capacity is refused");
  // another request's end wakes a waiter
  a = {};
  auto big = ir.add(key(4), 100, 6, kNow, fill(4, 100));
  std::thread t([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    big = {};
  });
  expect(ir.add(key(5), 100, 7, std::chrono::seconds(20), fill(5, 100)).base >= 0, "a waiter gets the rows when the other request ends");
  t.join();
  // many requests at once: an id's row always holds its own image
  std::atomic<int> bad{0}, got{0};
  std::vector<std::thread> th;
  for (int w = 0; w < 8; ++w)
    th.emplace_back([&, w] {
      for (int i = 0; i < 3000; ++i) {
        const int k = 20 + (i * 7 + w * 3) % 12;
        auto g = ir.find(key(k), static_cast<uint64_t>(100 + w));
        if (g.base < 0) g = ir.add(key(k), 12, static_cast<uint64_t>(100 + w), std::chrono::seconds(20), fill(k, 12));
        std::shared_ptr<void> p;
        const int64_t row = g.base < 0 ? -1 : ir.row_of(g.base + i % 12, p);
        if (row < 0 || pool[static_cast<size_t>(row)] != k) ++bad;
        ++got;
      }
    });
  for (auto &x : th) x.join();
  expect(bad == 0 && got == 24000, "8 threads: every id led to its own image (" + std::to_string(bad) + " wrong)");
}

// A slot's state is the tokens it was fed; a pick is a hash of all of them, so a state continued wrongly changes the reply.
class Fake final : public core::StepModel {
 public:
  explicit Fake(bool unique) : unique_(unique), h_(2) {}
  int slots() const override { return 2; }
  int64_t capacity() const override { return 65536; }
  int64_t vocab() const override { return kVocab; }
  bool media_ids_unique() const override { return unique_; }
  int max_rows() const override { return 2; }
  int prefill_chunk() const override { return 256; }
  void begin(int s) override { h_[s].clear(); }
  void prefill(int s, const int32_t *t, int n, int32_t) override {
    h_[s].insert(h_[s].end(), t, t + n);
    fed += n, last_ = pick(s);
  }
  int32_t prefill_pick() override { return last_; }
  void prefill_logits(std::vector<float> &row) override { row.assign(kVocab, 0.f), row[static_cast<size_t>(last_)] = 8.f; }
  void step(const std::vector<int> &sl, const int32_t *t) override {
    p_.clear();
    for (size_t i = 0; i < sl.size(); ++i) h_[sl[i]].push_back(t[i]), p_.push_back(pick(sl[i]));
  }
  void picks(int n, int32_t *o) override { std::copy_n(p_.begin(), n, o); }
  void logits(int n, std::vector<float> &o) override {
    o.assign(static_cast<size_t>(n) * kVocab, 0.f);
    for (int i = 0; i < n; ++i) o[static_cast<size_t>(i * kVocab + p_[static_cast<size_t>(i)])] = 8.f;
  }
  int snap_capacity() const override { return 16; }
  int snap_align() const override { return 64; }
  int snap_save(int s) override {
    if (snaps_.size() >= 16) return -1;
    snaps_[++id_] = h_[s];
    return id_;
  }
  void snap_restore(int s, int id) override { h_[s] = snaps_.at(id); }
  void snap_fork(int d, int, int id) override { h_[d] = snaps_.at(id); }
  void snap_free(int id) override { snaps_.erase(id); }
  std::atomic<int64_t> fed{0};

 private:
  int32_t pick(int s) const {
    uint64_t x = 1469598103934665603ull;
    for (int32_t t : h_[s]) x = (x ^ static_cast<uint32_t>(t)) * 1099511628211ull;
    return static_cast<int32_t>(x % (kVocab - 10)) + 5;
  }
  bool unique_;
  std::vector<std::vector<int32_t>> h_;
  std::map<int, std::vector<int32_t>> snaps_;
  std::vector<int32_t> p_;
  int32_t last_ = 0;
  int id_ = 0;
};

struct Collect final : core::EventSink {
  std::mutex mu;
  std::condition_variable cv;
  std::vector<int32_t> out;
  int cached = -1;
  bool done = false;
  void on_events(const core::Event *e, size_t n) override {
    std::lock_guard<std::mutex> lk(mu);
    for (size_t i = 0; i < n; ++i) {
      out.insert(out.end(), e[i].tokens, e[i].tokens + e[i].n);
      if (e[i].cached_tokens >= 0) cached = e[i].cached_tokens;
      if (e[i].finish != core::Finish::none) done = true;
    }
    cv.notify_all();
  }
};

struct Chat {
  Fake m;
  Collect s;
  core::BatchEngine e;
  uint64_t id = 0;
  static core::BatchConfig cfg() {
    core::BatchConfig c;
    c.log_interval_s = 0, c.prefix_mark_last = true, c.prefix_slot_reserve = true;
    return c;
  }
  explicit Chat(bool unique) : m(unique), e(m, cfg()) { e.start(&s); }
  ~Chat() { e.stop(); }
  std::vector<int32_t> ask(const std::vector<int32_t> &p, int &cached) {
    core::SamplingParams sp;
    sp.temperature = 0, sp.max_tokens = 12, sp.prefix_mark = static_cast<int32_t>(p.size()) - 4;
    { std::lock_guard<std::mutex> lk(s.mu); s.out.clear(), s.cached = -1, s.done = false; }
    e.submit(++id, p, sp);
    std::unique_lock<std::mutex> lk(s.mu);
    expect(s.cv.wait_for(lk, std::chrono::seconds(20), [&] { return s.done; }), "the request finished");
    cached = s.cached;
    return s.out;
  }
};

static void engine_cases() {
  auto text = [](std::vector<int32_t> &p, int n, int seed) { for (int i = 0; i < n; ++i) p.push_back((i * 31 + seed * 17) % 900 + 20); };
  auto image = [](std::vector<int32_t> &p, int64_t base, int n) { for (int i = 0; i < n; ++i) p.push_back(static_cast<int32_t>(base + i)); };
  for (const bool unique : {true, false}) {
    const std::string who = unique ? "ids by content: " : "reused ids: ";
    Chat c(unique);
    std::vector<int32_t> p;
    int cached = 0, short_of = 0, past = 0;
    text(p, 3000, 1);
    const int before = static_cast<int>(p.size());
    image(p, kVocab, 700), image(p, kVocab + 700, 35);
    bool same = true;
    for (int turn = 0; turn < 24; ++turn) {  // an agent's steps: each resends the chat with its images
      const int prev = static_cast<int>(p.size());
      text(p, 150 + turn * 23 % 400, turn + 2);
      const auto got = c.ask(p, cached);
      Chat cold(unique);
      int zero = 0;
      same = same && got == cold.ask(p, zero) && zero == 0;
      if (turn > 0) short_of = std::max(short_of, prev - cached), past += cached > before;
    }
    expect(same, who + "every reply is the cold run's");
    std::printf("%s24 turns, at most %d tokens read again besides the new ones, %d turns continued past the images\n", who.c_str(), short_of, past);
    if (unique) expect(short_of <= 256 && past == 23, who + "each turn continues near the previous one's end");
    else expect(past == 0, who + "nothing is continued past an image");
    std::vector<int32_t> q(p.begin(), p.begin() + before);  // the same chat with another picture in the same place
    image(q, kVocab + 5000, 735);
    q.insert(q.end(), p.begin() + before + 735, p.end());
    const auto other = c.ask(q, cached);
    Chat cold(unique);
    int zero = 0;
    expect(cached <= before && other == cold.ask(q, zero), who + "another image in the same place is read, not taken from the cache");
  }
}

int main() {
  rows_cases();
  engine_cases();
  std::printf("%d passed, %d failed\n", passed, failed);
  return failed != 0;
}
