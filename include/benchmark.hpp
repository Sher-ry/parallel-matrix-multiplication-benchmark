#ifndef PMMB_BENCHMARK_HPP
#define PMMB_BENCHMARK_HPP

#include "kernels.hpp"
#include "matrix.hpp"
#include "sys_info.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace pmmb {

struct BenchmarkOptions {
    std::size_t matrix_size = 512;
    KernelConfig kernel;
    int warmup_runs = 1;
    int trials = 5;
    bool verify = false;
    std::uint64_t seed = 42;
};

struct TrialMetrics {
    double wall_ms = 0.0;
    double user_ms = 0.0;
    double sys_ms = 0.0;
    long voluntary_ctx_switches = 0;
    long involuntary_ctx_switches = 0;
    long minor_page_faults = 0;
};

struct BenchmarkResult {
    std::string algorithm;
    std::size_t matrix_size = 0;
    int threads = 1;
    std::size_t block_size = 32;
    std::string affinity;
    int trials = 0;

    double median_ms = 0.0;
    double mean_ms = 0.0;
    double min_ms = 0.0;
    double max_ms = 0.0;
    double stddev_ms = 0.0;
    double gflops = 0.0;

    double avg_user_ms = 0.0;
    double avg_sys_ms = 0.0;
    double avg_vol_ctx = 0.0;
    double avg_invol_ctx = 0.0;
    double avg_minor_faults = 0.0;

    bool verified = false;
    bool verify_passed = false;
    double max_abs_error = 0.0;

    std::vector<TrialMetrics> trial_details;
};

BenchmarkResult run_benchmark(const BenchmarkOptions& opts, const CpuInfo& cpu_info);

std::string csv_header();
std::string result_to_csv(const BenchmarkResult& r);
std::string result_to_json(const BenchmarkResult& r);
std::string result_to_pretty_text(const BenchmarkResult& r);

} // namespace pmmb

#endif // PMMB_BENCHMARK_HPP
