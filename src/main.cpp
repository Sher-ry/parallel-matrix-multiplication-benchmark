#include "benchmark.hpp"
#include "kernels.hpp"
#include "sys_info.hpp"

#include <cstdlib>
#include <iostream>
#include <string>

namespace {

void print_usage(const char* prog) {
    std::cout
        << "Parallel Matrix Multiplication Benchmark (C++17 / POSIX pthreads)\n\n"
        << "Usage: " << prog << " [options]\n\n"
        << "Options:\n"
        << "  --algo <name>         Algorithm to run (default: pthread_tiled)\n"
        << "  --size <N>            Square matrix dimension N x N (default: 512)\n"
        << "  --threads <T>         Number of POSIX worker threads (default: 4)\n"
        << "  --block <B>           Cache tile size B x B for tiled kernels (default: 32)\n"
        << "  --affinity <policy>   CPU affinity: none | physical | packed (default: none)\n"
        << "  --warmup <W>          Number of warm-up runs before timing (default: 1)\n"
        << "  --trials <K>          Number of timed runs (default: 5)\n"
        << "  --seed <S>            RNG seed for deterministic matrices (default: 42)\n"
        << "  --verify              Verify result against reference implementation\n"
        << "  --csv                 Print result as a single CSV row\n"
        << "  --csv-header          Print CSV header before the CSV row\n"
        << "  --json                Print result as a single JSON object\n"
        << "  --sysinfo             Print detected CPU/cache/topology info and exit\n"
        << "  --list-algos          List supported algorithms and exit\n"
        << "  -h, --help            Show this help message\n\n"
        << "Supported algorithms:\n";
    for (const auto& meta : pmmb::list_algorithms()) {
        std::cout << "  " << meta.id << "  - " << meta.description << "\n";
    }
}

} // namespace

int main(int argc, char* argv[]) {
    pmmb::BenchmarkOptions opts;
    bool output_csv = false;
    bool output_csv_header = false;
    bool output_json = false;
    bool show_sysinfo = false;
    bool show_algos = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_value = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Error: missing value for " << flag << "\n";
                std::exit(2);
            }
            return argv[++i];
        };

        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--list-algos") {
            show_algos = true;
        } else if (arg == "--sysinfo") {
            show_sysinfo = true;
        } else if (arg == "--algo") {
            const std::string val = need_value(arg);
            if (!pmmb::parse_algorithm(val, opts.kernel.algo)) {
                std::cerr << "Error: unknown algorithm '" << val << "'\n";
                return 2;
            }
        } else if (arg == "--size") {
            opts.matrix_size = std::stoull(need_value(arg));
        } else if (arg == "--threads") {
            opts.kernel.num_threads = std::stoi(need_value(arg));
        } else if (arg == "--block") {
            opts.kernel.block_size = std::stoull(need_value(arg));
        } else if (arg == "--affinity") {
            const std::string val = need_value(arg);
            if (!pmmb::parse_affinity_policy(val, opts.kernel.affinity)) {
                std::cerr << "Error: unknown affinity policy '" << val
                          << "' (expected: none, physical, packed)\n";
                return 2;
            }
        } else if (arg == "--warmup") {
            opts.warmup_runs = std::stoi(need_value(arg));
        } else if (arg == "--trials") {
            opts.trials = std::stoi(need_value(arg));
        } else if (arg == "--seed") {
            opts.seed = std::stoull(need_value(arg));
        } else if (arg == "--verify") {
            opts.verify = true;
        } else if (arg == "--csv") {
            output_csv = true;
        } else if (arg == "--csv-header") {
            output_csv = true;
            output_csv_header = true;
        } else if (arg == "--json") {
            output_json = true;
        } else {
            std::cerr << "Error: unrecognized argument '" << arg << "'\n";
            print_usage(argv[0]);
            return 2;
        }
    }

    const pmmb::CpuInfo cpu_info = pmmb::detect_cpu_info();

    if (show_algos) {
        if (output_json) {
            std::cout << "[";
            const auto& algos = pmmb::list_algorithms();
            for (std::size_t i = 0; i < algos.size(); ++i) {
                if (i > 0) std::cout << ",";
                std::cout << "{\"id\":\"" << algos[i].id
                          << "\",\"label\":\"" << algos[i].label
                          << "\",\"is_parallel\":" << (algos[i].is_parallel ? "true" : "false")
                          << ",\"description\":\"" << algos[i].description << "\"}";
            }
            std::cout << "]\n";
        } else {
            for (const auto& meta : pmmb::list_algorithms()) {
                std::cout << meta.id << "\t(" << (meta.is_parallel ? "parallel" : "sequential")
                          << ")\t" << meta.description << "\n";
            }
        }
        return 0;
    }

    if (show_sysinfo) {
        if (output_json) {
            std::cout << pmmb::cpu_info_to_json(cpu_info) << "\n";
        } else {
            std::cout << "CPU Model      : " << cpu_info.model_name << "\n"
                      << "Cores / Threads: " << cpu_info.physical_cores << " physical / "
                      << cpu_info.logical_cpus << " logical (" << cpu_info.threads_per_core
                      << " threads/core)\n"
                      << "Caches         : L1d=" << cpu_info.l1d_cache
                      << " | L2=" << cpu_info.l2_cache
                      << " | L3=" << cpu_info.l3_cache << "\n"
                      << "System RAM     : " << cpu_info.total_ram_gb << " GiB\n";
        }
        return 0;
    }

    if (opts.matrix_size == 0 || opts.matrix_size > 16384) {
        std::cerr << "Error: matrix size must be between 1 and 16384\n";
        return 2;
    }
    if (opts.kernel.num_threads < 1 || opts.kernel.num_threads > 256) {
        std::cerr << "Error: thread count must be between 1 and 256\n";
        return 2;
    }
    if (opts.kernel.block_size == 0) {
        std::cerr << "Error: block size must be >= 1\n";
        return 2;
    }

    const pmmb::BenchmarkResult result = pmmb::run_benchmark(opts, cpu_info);

    if (output_json) {
        std::cout << pmmb::result_to_json(result) << "\n";
    } else if (output_csv) {
        if (output_csv_header) {
            std::cout << pmmb::csv_header() << "\n";
        }
        std::cout << pmmb::result_to_csv(result) << "\n";
    } else {
        std::cout << pmmb::result_to_pretty_text(result);
    }

    if (opts.verify && !result.verify_passed) {
        return 1;
    }
    return 0;
}
