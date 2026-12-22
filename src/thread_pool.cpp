#include "thread_pool.hpp"

#include <stdexcept>
#include <utility>

namespace pmmb {

ThreadPool::ThreadPool(int num_threads, AffinityPolicy affinity, const CpuInfo& cpu_info) {
    if (num_threads < 1) {
        num_threads = 1;
    }

    if (pthread_mutex_init(&mutex_, nullptr) != 0 ||
        pthread_cond_init(&work_cv_, nullptr) != 0 ||
        pthread_cond_init(&done_cv_, nullptr) != 0) {
        throw std::runtime_error("Failed to initialize pthread synchronization primitives");
    }

    workers_.resize(static_cast<std::size_t>(num_threads));
    worker_inits_.resize(static_cast<std::size_t>(num_threads));

    for (int i = 0; i < num_threads; ++i) {
        worker_inits_[static_cast<std::size_t>(i)] = WorkerInit{
            this, i, select_cpu_for_worker(i, affinity, cpu_info)};
        if (pthread_create(&workers_[static_cast<std::size_t>(i)], nullptr,
                           &ThreadPool::worker_entry,
                           &worker_inits_[static_cast<std::size_t>(i)]) != 0) {
            throw std::runtime_error("pthread_create failed while building ThreadPool");
        }
    }
}

ThreadPool::~ThreadPool() {
    pthread_mutex_lock(&mutex_);
    stop_ = true;
    pthread_cond_broadcast(&work_cv_);
    pthread_mutex_unlock(&mutex_);

    for (pthread_t& worker : workers_) {
        pthread_join(worker, nullptr);
    }

    pthread_cond_destroy(&done_cv_);
    pthread_cond_destroy(&work_cv_);
    pthread_mutex_destroy(&mutex_);
}

void ThreadPool::enqueue(std::function<void()> task) {
    pthread_mutex_lock(&mutex_);
    tasks_.push(std::move(task));
    pthread_cond_signal(&work_cv_);
    pthread_mutex_unlock(&mutex_);
}

void ThreadPool::wait_idle() {
    pthread_mutex_lock(&mutex_);
    while (!tasks_.empty() || active_tasks_ > 0) {
        pthread_cond_wait(&done_cv_, &mutex_);
    }
    pthread_mutex_unlock(&mutex_);
}

void* ThreadPool::worker_entry(void* arg) {
    auto* init = static_cast<WorkerInit*>(arg);
    init->pool->worker_loop(init->cpu_id);
    return nullptr;
}

void ThreadPool::worker_loop(int cpu_id) {
    if (cpu_id >= 0) {
        pin_current_thread_to_cpu(cpu_id);
    }

    while (true) {
        std::function<void()> task;

        pthread_mutex_lock(&mutex_);
        while (!stop_ && tasks_.empty()) {
            pthread_cond_wait(&work_cv_, &mutex_);
        }
        if (stop_ && tasks_.empty()) {
            pthread_mutex_unlock(&mutex_);
            return;
        }
        task = std::move(tasks_.front());
        tasks_.pop();
        ++active_tasks_;
        pthread_mutex_unlock(&mutex_);

        task();

        pthread_mutex_lock(&mutex_);
        --active_tasks_;
        if (tasks_.empty() && active_tasks_ == 0) {
            pthread_cond_broadcast(&done_cv_);
        }
        pthread_mutex_unlock(&mutex_);
    }
}

} // namespace pmmb
