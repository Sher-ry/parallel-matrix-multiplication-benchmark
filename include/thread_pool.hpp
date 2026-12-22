#ifndef PMMB_THREAD_POOL_HPP
#define PMMB_THREAD_POOL_HPP

#include "sys_info.hpp"

#include <cstddef>
#include <functional>
#include <pthread.h>
#include <queue>
#include <vector>

namespace pmmb {

/**
 * Persistent POSIX thread pool using pthread_mutex_t and pthread_cond_t.
 * Demonstrates classic OS producer-consumer synchronization and eliminates
 * repeated pthread_create/pthread_join overhead across benchmark trials.
 */
class ThreadPool {
public:
    ThreadPool(int num_threads, AffinityPolicy affinity, const CpuInfo& cpu_info);
    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    void enqueue(std::function<void()> task);
    void wait_idle();
    int thread_count() const noexcept { return static_cast<int>(workers_.size()); }

private:
    struct WorkerInit {
        ThreadPool* pool;
        int worker_id;
        int cpu_id;
    };

    static void* worker_entry(void* arg);
    void worker_loop(int cpu_id);

    std::vector<pthread_t> workers_;
    std::vector<WorkerInit> worker_inits_;

    std::queue<std::function<void()>> tasks_;
    std::size_t active_tasks_ = 0;
    bool stop_ = false;

    pthread_mutex_t mutex_{};
    pthread_cond_t work_cv_{};
    pthread_cond_t done_cv_{};
};

} // namespace pmmb

#endif // PMMB_THREAD_POOL_HPP
