// Persistent worker pool shared by the structure I/O routines (std::thread only, no OpenMP).
// parallel(nt, fn) runs fn(0..nt-1) exactly once each; the calling thread takes part.  When the
// pool is busy with another caller's job (two Python threads doing I/O at once), or nt == 1,
// the caller runs all tasks itself: results never depend on who runs which task.
#pragma once
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace fjpool {

struct Job {
  const std::function<void(int)>* fn;
  int ntasks;
  std::atomic<int> next{0};
  std::atomic<int> done{0};
};

class Pool {
 public:
  static Pool& get() {
    static Pool* p = new Pool();  // never destroyed: workers outlive static destruction
    return *p;
  }
  void run(int nt, const std::function<void(int)>& fn) {
    if (nt <= 1) {
      fn(0);
      return;
    }
    std::unique_lock<std::mutex> call(call_m_, std::try_to_lock);
    if (!call.owns_lock()) {
      for (int t = 0; t < nt; ++t) fn(t);
      return;
    }
    auto job = std::make_shared<Job>();
    job->fn = &fn;
    job->ntasks = nt;
    {
      std::lock_guard<std::mutex> lk(m_);
      while (static_cast<int>(workers_.size()) < nt - 1) workers_.emplace_back([this] { loop(); });
      job_ = job;
      ++gen_;
    }
    cv_.notify_all();
    work(*job);
    while (job->done.load(std::memory_order_acquire) < nt) std::this_thread::yield();
  }

 private:
  void work(Job& j) {
    for (;;) {
      int t = j.next.fetch_add(1);
      if (t >= j.ntasks) return;
      (*j.fn)(t);
      j.done.fetch_add(1, std::memory_order_release);
    }
  }
  void loop() {
    uint64_t seen = 0;
    for (;;) {
      std::shared_ptr<Job> job;
      {
        std::unique_lock<std::mutex> lk(m_);
        // stay hot for a while after a job: the next call usually follows at once
        auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(200);
        lk.unlock();
        while (gen_snapshot() == seen && std::chrono::steady_clock::now() < until) std::this_thread::yield();
        lk.lock();
        cv_.wait(lk, [&] { return gen_ != seen; });
        seen = gen_;
        job = job_;
      }
      work(*job);
    }
  }
  uint64_t gen_snapshot() {
    std::lock_guard<std::mutex> lk(m_);
    return gen_;
  }
  std::mutex call_m_, m_;
  std::condition_variable cv_;
  std::shared_ptr<Job> job_;
  uint64_t gen_ = 0;
  std::vector<std::thread> workers_;
};

inline void parallel(int nt, const std::function<void(int)>& fn) { Pool::get().run(nt, fn); }

}  // namespace fjpool
