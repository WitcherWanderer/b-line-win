// GpuTurn: the engine thread and an image encoder on another thread take turns on the card. The engine holds a turn for
// one pass of its loop, the encoder for one picture. Whoever waits goes next, so neither starves the other.
#pragma once

#include <condition_variable>
#include <mutex>

namespace xenithium::core {

class GpuTurn {
 public:
  enum Side { engine = 0, encoder = 1 };
  void lock(Side s) {
    std::unique_lock<std::mutex> lk(mu_);
    ++waiting_[s];
    cv_.wait(lk, [&] { return !held_ && (waiting_[1 - s] == 0 || last_ != s); });
    --waiting_[s];
    held_ = true;
    last_ = s;
  }
  void unlock() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      held_ = false;
    }
    cv_.notify_all();
  }
  // null = no encoder shares the card: nothing to wait for
  class Hold {
   public:
    Hold(GpuTurn *t, Side s) : t_(t) {
      if (t_) t_->lock(s);
    }
    ~Hold() {
      if (t_) t_->unlock();
    }
    Hold(const Hold &) = delete;
    Hold &operator=(const Hold &) = delete;

   private:
    GpuTurn *t_;
  };

 private:
  std::mutex mu_;
  std::condition_variable cv_;
  int waiting_[2] = {0, 0};
  int last_ = encoder;
  bool held_ = false;
};

}  // namespace xenithium::core
