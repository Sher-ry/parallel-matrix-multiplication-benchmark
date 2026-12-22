#include "benchmark.hpp"

#include <algorithm>
#include <cmath>
#include <ctime>
#include <iomanip>
#include <memory>
#include <numeric>
#include <sstream>
#include <sys/resource.h>

namespace pmmb {

namespace {

double timespec_diff_ms(const timespec& start, const timespec& end) {
    const double sec = static_cast<double>(end.tv_sec - start.tv_sec);
    const double nsec = static_cast<double>(end.tv_nsec - start.tv_nsec);
    return sec * 1000.0 + nsec / 1e6;
}

double timeval_diff_ms(const timeval& start, const timeval& end) {
    const double sec = static_cast<double>(end.tv_sec - start.tv_sec);
    const double usec = static_cast<double>(end.tv_usec - start.tv_usec);
    return sec * 1000.0 + usec / 1e3;
}

} // namespace

BenchmarkResult run_benchmark(const BenchmarkOptions& opts, const CpuInfo& cpu_info) {
    const std::size_t n = opts.matrix_size;
    const int trials = std::max(1, opts.trials);
    const int warmups = std::max(0, opts.warmup_runs);

    Matrix a(n);
    Matrix b(n);
    Matrix c(n);
    a.fill_random(opts.seed);
    b.fill_random(opts.seed + 1337ULL);

    KernelConfig effective_cfg = opts.kernel;
    if (!is_parallel_algorithm(effective_cfg.algo)) {
        effective_cfg.num_threads = 1;
    } else {
        effective_cfg.num_threads = std::max(1, effective_cfg.num_threads);
    }

    // Create persistent thread pool once outside timed trials when benchmarking pthread_pool
    std::unique_ptr<ThreadPool> pool;
    if (effective_cfg.algo == Algorithm::PthreadPool) {
        pool = std::make_unique<ThreadPool>(effective_cfg.num_threads,
                                            effective_cfg.affinity, cpu_info);
    }

    // Warm-up passes (populate caches, stabilize CPU Turbo Boost frequency)
    for (int w = 0; w < warmups; ++w) {
        run_kernel(a, b, c, effective_cfg, cpu_info, pool.get());
    }

    BenchmarkResult res;
    res.algorithm = algorithm_to_string(effective_cfg.algo);
    res.matrix_size = n;
    res.threads = effective_cfg.num_threads;
    res.block_size = effective_cfg.block_size;
    res.affinity = affinity_to_string(effective_cfg.affinity);
    res.trials = trials;
    res.trial_details.reserve(static_cast<std::size_t>(trials));

    std::vector<double> wall_times;
    wall_times.reserve(static_cast<std::size_t>(trials));

    for (int t = 0; t < trials; ++t) {
        rusage ru_start{};
        rusage ru_end{};
        timespec ts_start{};
        timespec ts_end{};

        getrusage(RUSAGE_SELF, &ru_start);
        clock_gettime(CLOCK_MONOTONIC, &ts_start);

        run_kernel(a, b, c, effective_cfg, cpu_info, pool.get());

        clock_gettime(CLOCK_MONOTONIC, &ts_end);
        getrusage(RUSAGE_SELF, &ru_end);

        TrialMetrics tm;
        tm.wall_ms = timespec_diff_ms(ts_start, ts_end);
        tm.user_ms = timeval_diff_ms(ru_start.ru_utime, ru_end.ru_utime);
        tm.sys_ms = timeval_diff_ms(ru_start.ru_stime, ru_end.ru_stime);
        tm.voluntary_ctx_switches = ru_end.ru_nvcsw - ru_start.ru_nvcsw;
        tm.involuntary_ctx_switches = ru_end.ru_nivcsw - ru_start.ru_nivcsw;
        tm.minor_page_faults = ru_end.ru_minflt - ru_start.ru_minflt;

        res.trial_details.push_back(tm);
        wall_times.push_back(tm.wall_ms);

        res.avg_user_ms += tm.user_ms;
        res.avg_sys_ms += tm.sys_ms;
        res.avg_vol_ctx += static_cast<double>(tm.voluntary_ctx_switches);
        res.avg_invol_ctx += static_cast<double>(tm.involuntary_ctx_switches);
        res.avg_minor_faults += static_cast<double>(tm.minor_page_faults);
    }

    const double inv_trials = 1.0 / static_cast<double>(trials);
    res.avg_user_ms *= inv_trials;
    res.avg_sys_ms *= inv_trials;
    res.avg_vol_ctx *= inv_trials;
    res.avg_invol_ctx *= inv_trials;
    res.avg_minor_faults *= inv_trials;

    std::vector<double> sorted = wall_times;
    std::sort(sorted.begin(), sorted.end());
    res.min_ms = sorted.front();
    res.max_ms = sorted.back();
    if (sorted.size() % 2 == 1) {
        res.median_ms = sorted[sorted.size() / 2];
    } else {
        res.median_ms = 0.5 * (sorted[sorted.size() / 2 - 1] + sorted[sorted.size() / 2]);
    }

    res.mean_ms = std::accumulate(wall_times.begin(), wall_times.end(), 0.0) * inv_trials;
    double variance = 0.0;
    for (double w : wall_times) {
        const double d = w - res.mean_ms;
        variance += d * d;
    }
    res.stddev_ms = std::sqrt(variance * inv_trials);

    // Total floating-point ops for N x N matmul is 2 * N^3
    const double flops = 2.0 * static_cast<double>(n) * static_cast<double>(n) * static_cast<double>(n);
    const double median_sec = res.median_ms / 1000.0;
    res.gflops = (median_sec > 0.0) ? (flops / (median_sec * 1e9)) : 0.0;

    if (opts.verify) {
        Matrix ref(n);
        multiply_reference(a, b, ref);
        const auto v = Matrix::verify(c, ref);
        res.verified = true;
        res.verify_passed = v.passed;
        res.max_abs_error = v.max_abs_error;
    }

    return res;
}

std::string csv_header() {
    return "algorithm,matrix_size,threads,block_size,affinity,trials,"
           "median_ms,mean_ms,min_ms,max_ms,stddev_ms,gflops,"
           "user_ms,sys_ms,vol_ctx_switches,invol_ctx_switches,minor_faults,"
           "verified,verify_passed,max_abs_error";
}

std::string result_to_csv(const BenchmarkResult& r) {
    std::ostringstream oss;
    oss << r.algorithm << ","
        << r.matrix_size << ","
        << r.threads << ","
        << r.block_size << ","
        << r.affinity << ","
        << r.trials << ","
        << std::fixed << std::setprecision(4)
        << r.median_ms << ","
        << r.mean_ms << ","
        << r.min_ms << ","
        << r.max_ms << ","
        << r.stddev_ms << ","
        << r.gflops << ","
        << r.avg_user_ms << ","
        << r.avg_sys_ms << ","
        << std::setprecision(2)
        << r.avg_vol_ctx << ","
        << r.avg_invol_ctx << ","
        << r.avg_minor_faults << ","
        << (r.verified ? 1 : 0) << ","
        << (r.verify_passed ? 1 : 0) << ","
        << std::scientific << std::setprecision(3) << r.max_abs_error;
    return oss.str();
}

std::string result_to_json(const BenchmarkResult& r) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4);
    oss << "{"
        << "\"algorithm\":\"" << r.algorithm << "\","
        << "\"matrix_size\":" << r.matrix_size << ","
        << "\"threads\":" << r.threads << ","
        << "\"block_size\":" << r.block_size << ","
        << "\"affinity\":\"" << r.affinity << "\","
        << "\"trials\":" << r.trials << ","
        << "\"median_ms\":" << r.median_ms << ","
        << "\"mean_ms\":" << r.mean_ms << ","
        << "\"min_ms\":" << r.min_ms << ","
        << "\"max_ms\":" << r.max_ms << ","
        << "\"stddev_ms\":" << r.stddev_ms << ","
        << "\"gflops\":" << r.gflops << ","
        << "\"user_ms\":" << r.avg_user_ms << ","
        << "\"sys_ms\":" << r.avg_sys_ms << ","
        << std::setprecision(2)
        << "\"vol_ctx_switches\":" << r.avg_vol_ctx << ","
        << "\"invol_ctx_switches\":" << r.avg_invol_ctx << ","
        << "\"minor_faults\":" << r.avg_minor_faults << ","
        << "\"verified\":" << (r.verified ? "true" : "false") << ","
        << "\"verify_passed\":" << (r.verify_passed ? "true" : "false") << ","
        << std::scientific << std::setprecision(3)
        << "\"max_abs_error\":" << r.max_abs_error
        << "}";
    return oss.str();
}

std::string result_to_pretty_text(const BenchmarkResult& r) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3);
    oss << "Algorithm       : " << r.algorithm << "\n"
        << "Matrix Size     : " << r.matrix_size << " x " << r.matrix_size
        << " (3 matrices = " << std::setprecision(2)
        << (3.0 * static_cast<double>(r.matrix_size) * static_cast<double>(r.matrix_size) * sizeof(double) / (1024.0 * 1024.0))
        << " MiB)\n"
        << "Threads / Block : " << r.threads << " threads | block=" << r.block_size
        << " | affinity=" << r.affinity << "\n"
        << std::setprecision(3)
        << "Wall Time (ms)  : median=" << r.median_ms
        << "  mean=" << r.mean_ms
        << "  min=" << r.min_ms
        << "  max=" << r.max_ms
        << "  stddev=" << r.stddev_ms << "\n"
        << "Throughput      : " << r.gflops << " GFLOPS\n"
        << "OS CPU Usage    : user=" << r.avg_user_ms << " ms | sys=" << r.avg_sys_ms << " ms\n"
        << std::setprecision(1)
        << "OS Scheduling   : vol_ctx=" << r.avg_vol_ctx
        << " | invol_ctx=" << r.avg_invol_ctx
        << " | minor_faults=" << r.avg_minor_faults << "\n";
    if (r.verified) {
        oss << "Verification    : " << (r.verify_passed ? "PASS" : "FAIL")
            << " (max_abs_error=" << std::scientific << std::setprecision(2)
            << r.max_abs_error << ")\n";
    }
    return oss.str();
}

} // namespace pmmb
