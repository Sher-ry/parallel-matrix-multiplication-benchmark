#ifndef PMMB_SYS_INFO_HPP
#define PMMB_SYS_INFO_HPP

#include <pthread.h>
#include <string>
#include <vector>

namespace pmmb {

enum class AffinityPolicy {
    None,     // Let the Linux CFS scheduler place/migrate threads freely
    Physical, // Spread threads across distinct physical cores before using SMT siblings
    Packed    // Pack threads onto SMT siblings of the same core first (for HT comparison)
};

struct CpuInfo {
    std::string model_name = "Unknown CPU";
    int logical_cpus = 1;
    int physical_cores = 1;
    int threads_per_core = 1;
    std::string l1d_cache = "Unknown";
    std::string l2_cache = "Unknown";
    std::string l3_cache = "Unknown";
    double total_ram_gb = 0.0;
    std::vector<int> physical_first_order; // CPU IDs ordered to fill physical cores first
    std::vector<int> packed_smt_order;     // CPU IDs ordered with SMT siblings adjacent
};

CpuInfo detect_cpu_info();
std::string affinity_to_string(AffinityPolicy policy);
bool parse_affinity_policy(const std::string& name, AffinityPolicy& out);

/**
 * Selects the target Linux logical CPU ID for worker_index under the requested policy.
 * Returns -1 when AffinityPolicy::None is active.
 */
int select_cpu_for_worker(int worker_index, AffinityPolicy policy, const CpuInfo& info);

/**
 * Applies CPU affinity to a pthread handle. Returns true on success (or when cpu_id < 0).
 */
bool pin_pthread_to_cpu(pthread_t thread, int cpu_id);

/**
 * Applies CPU affinity to the calling thread. Returns true on success (or when cpu_id < 0).
 */
bool pin_current_thread_to_cpu(int cpu_id);

std::string cpu_info_to_json(const CpuInfo& info);

} // namespace pmmb

#endif // PMMB_SYS_INFO_HPP
