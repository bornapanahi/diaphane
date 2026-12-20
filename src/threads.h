// threads.h: use every CPU core, with std::thread.
//
// A matmul computes many rows, and each row does not depend on the others.
// So with 8 cores we can give each core 1/8 of the rows, and the matmul
// takes about 1/8 of the time.
//
// Starting a thread is slow (tens of microseconds), and we do hundreds of
// matmuls per token. So we start the threads ONCE (a "thread pool"). They
// sleep until there is work, do their share, and go back to sleep.

#pragma once

#include <functional>

namespace diaphane {

// How many threads do the work (the main thread counts as one).
// 0 means "one per CPU core". 1 means no extra threads at all.
void set_thread_count(int n);
int thread_count();

// Split the numbers 0..n-1 into one slice per thread and call
// work(begin, end) for every slice, at the same time on different threads.
// Returns when every slice is done.
// work() must only write to its own slice, never to shared data.
void parallel_for(int n, const std::function<void(int begin, int end)>& work);

}  // namespace diaphane
