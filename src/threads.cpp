// threads.cpp: a small thread pool.
//
// The tools from the standard library:
//   std::thread              a second line of execution running at once
//   std::mutex               a lock: only one thread at a time holds it
//   std::condition_variable  lets a thread sleep until another wakes it
//
// How one parallel_for works:
//   1. The main thread writes down the job and bumps `job_id`, then wakes
//      every worker.
//   2. Each worker (and the main thread) does its own slice.
//   3. Each worker says "done" by lowering `running`. The last one wakes the
//      main thread, which was waiting for running == 0.

#include "threads.h"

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
            stop_ = true;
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
            running_ = n_threads_ - 1;
            job_id_++;
        }
        wake_.notify_all();
        do_slice(0);  // the main thread does slice 0 itself
        std::unique_lock<std::mutex> lock(mutex_);
        done_.wait(lock, [this] { return running_ == 0; });
        work_ = nullptr;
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
            {
                std::unique_lock<std::mutex> lock(mutex_);
                // Sleep until there is a new job, or we are told to stop.
                wake_.wait(lock, [&] { return stop_ || job_id_ != seen; });
                if (stop_) return;
                seen = job_id_;
            }
            do_slice(i);
            {
                std::lock_guard<std::mutex> lock(mutex_);
                running_--;
                if (running_ == 0) done_.notify_one();
            }
        }
    }

    int n_threads_;
    std::vector<std::thread> workers_;
    std::mutex mutex_;                  // guards everything below
    std::condition_variable wake_;      // workers wait here for a job
    std::condition_variable done_;      // the main thread waits here
    const std::function<void(int, int)>* work_ = nullptr;
    int n_ = 0;
    int running_ = 0;                   // workers still busy with this job
    long long job_id_ = 0;              // goes up by one per job
    bool stop_ = false;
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
