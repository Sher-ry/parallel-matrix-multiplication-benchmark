#include "kernels.hpp"

#include <algorithm>
#include <pthread.h>
#include <stdexcept>
#include <vector>

namespace pmmb {

namespace {

void compute_naive_rows(const double* __restrict__ a, const double* __restrict__ b,
                        double* __restrict__ c, std::size_t n,
                        std::size_t row_start, std::size_t row_end) {
    for (std::size_t i = row_start; i < row_end; ++i) {
        const std::size_t i_off = i * n;
        for (std::size_t j = 0; j < n; ++j) {
            double sum = 0.0;
            for (std::size_t k = 0; k < n; ++k) {
                sum += a[i_off + k] * b[k * n + j];
            }
            c[i_off + j] = sum;
        }
    }
}

void compute_ikj_rows(const double* __restrict__ a, const double* __restrict__ b,
                      double* __restrict__ c, std::size_t n,
                      std::size_t row_start, std::size_t row_end) {
    for (std::size_t i = row_start; i < row_end; ++i) {
        double* __restrict__ c_row = c + i * n;
        const double* __restrict__ a_row = a + i * n;
        for (std::size_t k = 0; k < n; ++k) {
            const double a_ik = a_row[k];
            const double* __restrict__ b_row = b + k * n;
            for (std::size_t j = 0; j < n; ++j) {
                c_row[j] += a_ik * b_row[j];
            }
        }
    }
}

void compute_tiled_rows(const double* __restrict__ a, const double* __restrict__ b,
                        double* __restrict__ c, std::size_t n,
                        std::size_t row_start, std::size_t row_end,
                        std::size_t block) {
    for (std::size_t ii = row_start; ii < row_end; ii += block) {
        const std::size_t i_max = std::min(ii + block, row_end);
        for (std::size_t kk = 0; kk < n; kk += block) {
            const std::size_t k_max = std::min(kk + block, n);
            for (std::size_t jj = 0; jj < n; jj += block) {
                const std::size_t j_max = std::min(jj + block, n);
                for (std::size_t i = ii; i < i_max; ++i) {
                    double* __restrict__ c_row = c + i * n;
                    const double* __restrict__ a_row = a + i * n;
                    for (std::size_t k = kk; k < k_max; ++k) {
                        const double a_ik = a_row[k];
                        const double* __restrict__ b_row = b + k * n;
                        for (std::size_t j = jj; j < j_max; ++j) {
                            c_row[j] += a_ik * b_row[j];
                        }
                    }
                }
            }
        }
    }
}

void compute_tiled_2d_tile(const double* __restrict__ a, const double* __restrict__ b,
                           double* __restrict__ c, std::size_t n,
                           std::size_t ii, std::size_t i_max,
                           std::size_t jj, std::size_t j_max,
                           std::size_t block) {
    for (std::size_t kk = 0; kk < n; kk += block) {
        const std::size_t k_max = std::min(kk + block, n);
        for (std::size_t i = ii; i < i_max; ++i) {
            double* __restrict__ c_row = c + i * n;
            const double* __restrict__ a_row = a + i * n;
            for (std::size_t k = kk; k < k_max; ++k) {
                const double a_ik = a_row[k];
                const double* __restrict__ b_row = b + k * n;
                for (std::size_t j = jj; j < j_max; ++j) {
                    c_row[j] += a_ik * b_row[j];
                }
            }
        }
    }
}

struct RowWorkerArgs {
    const double* a;
    const double* b;
    double* c;
    std::size_t n;
    std::size_t row_start;
    std::size_t row_end;
    std::size_t block;
    int cpu_id;
    Algorithm algo;
};

void* row_worker_entry(void* raw) {
    auto* args = static_cast<RowWorkerArgs*>(raw);
    if (args->cpu_id >= 0) {
        pin_current_thread_to_cpu(args->cpu_id);
    }

    switch (args->algo) {
        case Algorithm::PthreadNaive:
            compute_naive_rows(args->a, args->b, args->c, args->n,
                               args->row_start, args->row_end);
            break;
        case Algorithm::PthreadIkj:
            compute_ikj_rows(args->a, args->b, args->c, args->n,
                             args->row_start, args->row_end);
            break;
        case Algorithm::PthreadTiled:
            compute_tiled_rows(args->a, args->b, args->c, args->n,
                               args->row_start, args->row_end, args->block);
            break;
        default:
            break;
    }
    return nullptr;
}

struct FalseSharingArgs {
    const double* a;
    const double* b;
    double* c;
    std::size_t n;
    int tid;
    int num_threads;
    int cpu_id;
};

void* false_sharing_worker_entry(void* raw) {
    auto* args = static_cast<FalseSharingArgs*>(raw);
    if (args->cpu_id >= 0) {
        pin_current_thread_to_cpu(args->cpu_id);
    }

    const std::size_t n = args->n;
    const std::size_t stride = static_cast<std::size_t>(args->num_threads);
    const std::size_t offset = static_cast<std::size_t>(args->tid);
    const double* a = args->a;
    const double* b = args->b;
    double* c = args->c;

    // Deliberately interleave column ownership across threads:
    // adjacent 8-byte doubles inside the same 64-byte cache line are modified
    // concurrently by different cores on every k step, triggering MESI ping-pong.
    for (std::size_t i = 0; i < n; ++i) {
        double* c_row = c + i * n;
        const double* a_row = a + i * n;
        for (std::size_t k = 0; k < n; ++k) {
            const double a_ik = a_row[k];
            const double* b_row = b + k * n;
            for (std::size_t j = offset; j < n; j += stride) {
                c_row[j] += a_ik * b_row[j];
            }
        }
    }
    return nullptr;
}

void run_row_striped_pthreads(const Matrix& a, const Matrix& b, Matrix& c,
                              const KernelConfig& cfg, const CpuInfo& cpu_info) {
    const std::size_t n = a.size();
    const int threads = std::max(1, cfg.num_threads);
    const int active_threads = static_cast<int>(std::min<std::size_t>(threads, n));

    std::vector<pthread_t> handles(static_cast<std::size_t>(active_threads));
    std::vector<RowWorkerArgs> args(static_cast<std::size_t>(active_threads));

    const std::size_t base_rows = n / static_cast<std::size_t>(active_threads);
    const std::size_t rem_rows = n % static_cast<std::size_t>(active_threads);

    std::size_t cursor = 0;
    for (int t = 0; t < active_threads; ++t) {
        const std::size_t count = base_rows + (static_cast<std::size_t>(t) < rem_rows ? 1 : 0);
        args[static_cast<std::size_t>(t)] = RowWorkerArgs{
            a.data(),
            b.data(),
            c.data(),
            n,
            cursor,
            cursor + count,
            std::max<std::size_t>(1, cfg.block_size),
            select_cpu_for_worker(t, cfg.affinity, cpu_info),
            cfg.algo};
        cursor += count;

        if (pthread_create(&handles[static_cast<std::size_t>(t)], nullptr,
                           &row_worker_entry,
                           &args[static_cast<std::size_t>(t)]) != 0) {
            throw std::runtime_error("pthread_create failed in row-striped kernel");
        }
    }

    for (int t = 0; t < active_threads; ++t) {
        pthread_join(handles[static_cast<std::size_t>(t)], nullptr);
    }
}

void run_false_sharing_pthreads(const Matrix& a, const Matrix& b, Matrix& c,
                                const KernelConfig& cfg, const CpuInfo& cpu_info) {
    const std::size_t n = a.size();
    const int threads = std::max(1, cfg.num_threads);

    std::vector<pthread_t> handles(static_cast<std::size_t>(threads));
    std::vector<FalseSharingArgs> args(static_cast<std::size_t>(threads));

    for (int t = 0; t < threads; ++t) {
        args[static_cast<std::size_t>(t)] = FalseSharingArgs{
            a.data(),
            b.data(),
            c.data(),
            n,
            t,
            threads,
            select_cpu_for_worker(t, cfg.affinity, cpu_info)};
        if (pthread_create(&handles[static_cast<std::size_t>(t)], nullptr,
                           &false_sharing_worker_entry,
                           &args[static_cast<std::size_t>(t)]) != 0) {
            throw std::runtime_error("pthread_create failed in false-sharing kernel");
        }
    }

    for (int t = 0; t < threads; ++t) {
        pthread_join(handles[static_cast<std::size_t>(t)], nullptr);
    }
}

void run_thread_pool_tiled(const Matrix& a, const Matrix& b, Matrix& c,
                           const KernelConfig& cfg, const CpuInfo& cpu_info,
                           ThreadPool* persistent_pool) {
    const std::size_t n = a.size();
    const std::size_t block = std::max<std::size_t>(1, cfg.block_size);
    const double* a_ptr = a.data();
    const double* b_ptr = b.data();
    double* c_ptr = c.data();

    auto dispatch = [&](ThreadPool& pool) {
        const std::size_t row_blocks = (n + block - 1) / block;
        const std::size_t target_tasks = static_cast<std::size_t>(pool.thread_count()) * 2;

        if (row_blocks >= target_tasks) {
            // 1D row-block tasks keep mutex overhead minimal while preserving dynamic balance
            for (std::size_t ii = 0; ii < n; ii += block) {
                const std::size_t i_max = std::min(ii + block, n);
                pool.enqueue([a_ptr, b_ptr, c_ptr, n, ii, i_max, block]() {
                    compute_tiled_rows(a_ptr, b_ptr, c_ptr, n, ii, i_max, block);
                });
            }
        } else {
            // 2D tile tasks ensure enough parallel work on smaller matrices
            for (std::size_t ii = 0; ii < n; ii += block) {
                const std::size_t i_max = std::min(ii + block, n);
                for (std::size_t jj = 0; jj < n; jj += block) {
                    const std::size_t j_max = std::min(jj + block, n);
                    pool.enqueue([a_ptr, b_ptr, c_ptr, n, ii, i_max, jj, j_max, block]() {
                        compute_tiled_2d_tile(a_ptr, b_ptr, c_ptr, n, ii, i_max, jj, j_max, block);
                    });
                }
            }
        }
        pool.wait_idle();
    };

    if (persistent_pool != nullptr) {
        dispatch(*persistent_pool);
    } else {
        ThreadPool local_pool(std::max(1, cfg.num_threads), cfg.affinity, cpu_info);
        dispatch(local_pool);
    }
}

} // namespace

const std::vector<AlgorithmMeta>& list_algorithms() {
    static const std::vector<AlgorithmMeta> kAlgos = {
        {Algorithm::SeqNaive, "seq_naive", "Sequential Naive (i-j-k)", false,
         "Baseline triple loop with stride-N column misses on matrix B"},
        {Algorithm::SeqIkj, "seq_ikj", "Sequential Cache-Friendly (i-k-j)", false,
         "Reordered loop for contiguous unit-stride access and AVX2 vectorization"},
        {Algorithm::SeqTiled, "seq_tiled", "Sequential Tiled (Cache-Blocked)", false,
         "L1/L2 cache-blocked sequential multiplication using configurable tile size B"},
        {Algorithm::PthreadNaive, "pthread_naive", "Pthreads Naive (i-j-k)", true,
         "Row-striped pthread_create/join executing the naive i-j-k loop"},
        {Algorithm::PthreadIkj, "pthread_ikj", "Pthreads Cache-Friendly (i-k-j)", true,
         "Row-striped pthreads with contiguous memory access per row"},
        {Algorithm::PthreadTiled, "pthread_tiled", "Pthreads Tiled (Cache-Blocked)", true,
         "Row-band parallel pthreads combined with L1/L2 cache tiling"},
        {Algorithm::PthreadPool, "pthread_pool", "Pthreads Thread Pool + Dynamic Tiles", true,
         "Persistent pthread pool (mutex + condvar) pulling cache-blocked tiles dynamically"},
        {Algorithm::PthreadFalseSharing, "pthread_false_sharing",
         "Pthreads False Sharing Demo", true,
         "Cyclic column-interleaved writes exposing 64B cache-line bouncing across cores"},
    };
    return kAlgos;
}

std::string algorithm_to_string(Algorithm algo) {
    for (const auto& meta : list_algorithms()) {
        if (meta.algo == algo) {
            return meta.id;
        }
    }
    return "unknown";
}

bool parse_algorithm(const std::string& name, Algorithm& out) {
    for (const auto& meta : list_algorithms()) {
        if (meta.id == name) {
            out = meta.algo;
            return true;
        }
    }
    return false;
}

bool is_parallel_algorithm(Algorithm algo) {
    for (const auto& meta : list_algorithms()) {
        if (meta.algo == algo) {
            return meta.is_parallel;
        }
    }
    return false;
}

void multiply_reference(const Matrix& a, const Matrix& b, Matrix& c) {
    c.zero();
    compute_ikj_rows(a.data(), b.data(), c.data(), a.size(), 0, a.size());
}

void run_kernel(const Matrix& a, const Matrix& b, Matrix& c,
                const KernelConfig& cfg, const CpuInfo& cpu_info,
                ThreadPool* persistent_pool) {
    const std::size_t n = a.size();
    c.zero();

    switch (cfg.algo) {
        case Algorithm::SeqNaive:
            compute_naive_rows(a.data(), b.data(), c.data(), n, 0, n);
            break;
        case Algorithm::SeqIkj:
            compute_ikj_rows(a.data(), b.data(), c.data(), n, 0, n);
            break;
        case Algorithm::SeqTiled:
            compute_tiled_rows(a.data(), b.data(), c.data(), n, 0, n,
                               std::max<std::size_t>(1, cfg.block_size));
            break;
        case Algorithm::PthreadNaive:
        case Algorithm::PthreadIkj:
        case Algorithm::PthreadTiled:
            run_row_striped_pthreads(a, b, c, cfg, cpu_info);
            break;
        case Algorithm::PthreadPool:
            run_thread_pool_tiled(a, b, c, cfg, cpu_info, persistent_pool);
            break;
        case Algorithm::PthreadFalseSharing:
            run_false_sharing_pthreads(a, b, c, cfg, cpu_info);
            break;
    }
}

} // namespace pmmb
