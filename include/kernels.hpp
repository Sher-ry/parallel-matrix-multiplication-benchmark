#ifndef PMMB_KERNELS_HPP
#define PMMB_KERNELS_HPP

#include "matrix.hpp"
#include "sys_info.hpp"
#include "thread_pool.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace pmmb {

enum class Algorithm {
    SeqNaive,            // Classic i-j-k sequential baseline
    SeqIkj,              // Cache-friendly i-k-j sequential loop
    SeqTiled,            // Cache-blocked sequential loop
    PthreadNaive,        // Row-striped pthreads with i-j-k
    PthreadIkj,          // Row-striped pthreads with cache-friendly i-k-j
    PthreadTiled,        // Row-block parallel pthreads with cache blocking
    PthreadPool,         // Persistent pthread ThreadPool with dynamic 2D tile queue
    PthreadFalseSharing  // Cyclic column-interleaved writes exposing 64B cache-line bouncing
};

struct KernelConfig {
    Algorithm algo = Algorithm::PthreadTiled;
    int num_threads = 4;
    std::size_t block_size = 32;
    AffinityPolicy affinity = AffinityPolicy::None;
};

struct AlgorithmMeta {
    Algorithm algo;
    std::string id;
    std::string label;
    bool is_parallel;
    std::string description;
};

const std::vector<AlgorithmMeta>& list_algorithms();
std::string algorithm_to_string(Algorithm algo);
bool parse_algorithm(const std::string& name, Algorithm& out);
bool is_parallel_algorithm(Algorithm algo);

void run_kernel(const Matrix& a, const Matrix& b, Matrix& c,
                const KernelConfig& cfg, const CpuInfo& cpu_info,
                ThreadPool* persistent_pool = nullptr);

// Reference implementation used for verification
void multiply_reference(const Matrix& a, const Matrix& b, Matrix& c);

} // namespace pmmb

#endif // PMMB_KERNELS_HPP
