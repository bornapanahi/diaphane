// threads.cpp: a small thread pool.
//
// The tools from the standard library:
//   std::thread              a second line of execution running at once
//   std::mutex               a lock: only one thread at a time holds it
//   std::condition_variable  lets a thread sleep until another wakes it
//
//   std::atomic              a number that many threads can read and change
//                            safely without a lock
//
// How one parallel_for works:
//   1. The main thread writes down the job and bumps `job_id`, then wakes
//      every worker.
//   2. Each worker (and the main thread) does its own slice.
//   3. Each worker says "done" by lowering `running`. The main thread waits
//      until running == 0.
//
// Waking a sleeping thread takes the operating system several microseconds,
// and one token can need a hundred parallel_for calls. So a worker that just
// finished first "spins" for a short while: it keeps checking job_id in a
// loop, and only goes to sleep if no new job shows up. The main thread
// spins while it waits for the workers, too.

#include "threads.h"

#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace diaphane {

namespace {

class ThreadPool {
public:
    explicit ThreadPool(int n_threads) : n_threads_(n_threads) {
        // Thread 0 is the main thread, so start n - 1 more.
        for (int i = 1; i < n_threads; i++) {
            workers_.emplace_back([this, i] { worker_loop(i); });
        }
    }

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_.store(true);
        }
        wake_.notify_all();
        for (std::thread& t : workers_) t.join();  // wait for each to exit
    }

    int size() const { return n_threads_; }

    void run(int n, const std::function<void(int, int)>& work) {
        if (n_threads_ == 1 || n < n_threads_) {  // not worth splitting
            work(0, n);
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            work_ = &work;
            n_ = n;
            running_.store(n_threads_ - 1);
            job_id_.fetch_add(1);  // spinning workers see this at once
        }
        wake_.notify_all();        // sleeping workers need a nudge
        do_slice(0);               // the main thread does slice 0 itself
        while (running_.load() != 0) {
            std::this_thread::yield();  // let the workers finish
        }
    }

private:
    // Slice i of n_ items: thread i gets items [begin, end).
    void do_slice(int i) {
        int begin = static_cast<int>(static_cast<long long>(n_) * i / n_threads_);
        int end = static_cast<int>(static_cast<long long>(n_) * (i + 1) / n_threads_);
        (*work_)(begin, end);
    }

    void worker_loop(int i) {
        long long seen = 0;  // the last job this worker did
        while (true) {
            // Spin a little: check for a new job without sleeping.
            int spins = 0;
            while (job_id_.load() == seen && !stop_.load() && spins < 20000) {
                spins++;
            }
            if (job_id_.load() == seen && !stop_.load()) {
                // Nothing came: sleep until there is a new job or a stop.
                std::unique_lock<std::mutex> lock(mutex_);
                wake_.wait(lock, [&] { return stop_.load() || job_id_.load() != seen; });
            }
            if (stop_.load()) return;
            {
                // Taking the lock once makes sure we see work_ and n_ as
                // the main thread wrote them.
                std::lock_guard<std::mutex> lock(mutex_);
                seen = job_id_.load();
            }
            do_slice(i);
            running_.fetch_sub(1);
        }
    }

    int n_threads_;
    std::vector<std::thread> workers_;
    std::mutex mutex_;                  // guards work_ and n_
    std::condition_variable wake_;      // workers wait here for a job
    const std::function<void(int, int)>* work_ = nullptr;
    int n_ = 0;
    std::atomic<int> running_{0};       // workers still busy with this job
    std::atomic<long long> job_id_{0};  // goes up by one per job
    std::atomic<bool> stop_{false};
};

std::unique_ptr<ThreadPool>& pool() {
    static std::unique_ptr<ThreadPool> p;  // made on first use
    return p;
}

}  // namespace

void set_thread_count(int n) {
    if (n <= 0) n = static_cast<int>(std::thread::hardware_concurrency());
    if (n <= 0) n = 1;  // hardware_concurrency() may not know
    pool().reset();     // stop the old threads first
    pool() = std::make_unique<ThreadPool>(n);
}

int thread_count() {
    if (!pool()) set_thread_count(1);
    return pool()->size();
}

void parallel_for(int n, const std::function<void(int, int)>& work) {
    if (!pool()) set_thread_count(1);
    pool()->run(n, work);
}

}  // namespace diaphane
