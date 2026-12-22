#include "sys_info.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <iomanip>
#include <map>
#include <sched.h>
#include <sstream>
#include <unistd.h>
#include <utility>

namespace pmmb {

namespace {

std::string trim(const std::string& s) {
    std::size_t start = 0;
    while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) {
        ++start;
    }
    std::size_t end = s.size();
    while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) {
        --end;
    }
    return s.substr(start, end - start);
}

bool read_first_line(const std::string& path, std::string& out) {
    std::ifstream f(path);
    if (!f.is_open()) {
        return false;
    }
    std::getline(f, out);
    out = trim(out);
    return !out.empty();
}

bool read_int_file(const std::string& path, int& out) {
    std::string line;
    if (!read_first_line(path, line)) {
        return false;
    }
    try {
        out = std::stoi(line);
        return true;
    } catch (...) {
        return false;
    }
}

std::string escape_json(const std::string& s) {
    std::ostringstream oss;
    for (char ch : s) {
        switch (ch) {
            case '"': oss << "\\\""; break;
            case '\\': oss << "\\\\"; break;
            case '\n': oss << "\\n"; break;
            case '\r': oss << "\\r"; break;
            case '\t': oss << "\\t"; break;
            default: oss << ch; break;
        }
    }
    return oss.str();
}

} // namespace

CpuInfo detect_cpu_info() {
    CpuInfo info;

    long online = sysconf(_SC_NPROCESSORS_ONLN);
    info.logical_cpus = (online > 0) ? static_cast<int>(online) : 1;

    // CPU model name from /proc/cpuinfo
    {
        std::ifstream cpuinfo("/proc/cpuinfo");
        std::string line;
        while (std::getline(cpuinfo, line)) {
            if (line.rfind("model name", 0) == 0) {
                auto pos = line.find(':');
                if (pos != std::string::npos) {
                    info.model_name = trim(line.substr(pos + 1));
                    break;
                }
            }
        }
    }

    // Total RAM from /proc/meminfo
    {
        std::ifstream meminfo("/proc/meminfo");
        std::string line;
        while (std::getline(meminfo, line)) {
            if (line.rfind("MemTotal:", 0) == 0) {
                std::istringstream iss(line.substr(9));
                double kb = 0.0;
                if (iss >> kb) {
                    info.total_ram_gb = kb / (1024.0 * 1024.0);
                }
                break;
            }
        }
    }

    // Cache hierarchy from sysfs (cpu0)
    for (int idx = 0; idx < 8; ++idx) {
        const std::string base = "/sys/devices/system/cpu/cpu0/cache/index" + std::to_string(idx);
        int level = 0;
        std::string type;
        std::string size;
        if (!read_int_file(base + "/level", level) ||
            !read_first_line(base + "/type", type) ||
            !read_first_line(base + "/size", size)) {
            continue;
        }
        if (level == 1 && type == "Data") {
            info.l1d_cache = size;
        } else if (level == 2) {
            info.l2_cache = size;
        } else if (level == 3) {
            info.l3_cache = size;
        }
    }

    // Physical core -> logical CPU siblings mapping via sysfs topology
    std::map<std::pair<int, int>, std::vector<int>> core_to_cpus;
    for (int cpu = 0; cpu < info.logical_cpus; ++cpu) {
        const std::string topo = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology";
        int pkg = 0;
        int core = cpu;
        read_int_file(topo + "/physical_package_id", pkg);
        read_int_file(topo + "/core_id", core);
        core_to_cpus[{pkg, core}].push_back(cpu);
    }

    if (core_to_cpus.empty()) {
        info.physical_cores = info.logical_cpus;
        info.threads_per_core = 1;
        for (int cpu = 0; cpu < info.logical_cpus; ++cpu) {
            info.physical_first_order.push_back(cpu);
            info.packed_smt_order.push_back(cpu);
        }
        return info;
    }

    info.physical_cores = static_cast<int>(core_to_cpus.size());
    std::size_t max_siblings = 1;
    for (auto& kv : core_to_cpus) {
        std::sort(kv.second.begin(), kv.second.end());
        max_siblings = std::max(max_siblings, kv.second.size());
        for (int cpu : kv.second) {
            info.packed_smt_order.push_back(cpu);
        }
    }
    info.threads_per_core = static_cast<int>(max_siblings);

    for (std::size_t sibling = 0; sibling < max_siblings; ++sibling) {
        for (const auto& kv : core_to_cpus) {
            if (sibling < kv.second.size()) {
                info.physical_first_order.push_back(kv.second[sibling]);
            }
        }
    }

    return info;
}

std::string affinity_to_string(AffinityPolicy policy) {
    switch (policy) {
        case AffinityPolicy::None: return "none";
        case AffinityPolicy::Physical: return "physical";
        case AffinityPolicy::Packed: return "packed";
    }
    return "none";
}

bool parse_affinity_policy(const std::string& name, AffinityPolicy& out) {
    if (name == "none" || name == "default" || name == "os") {
        out = AffinityPolicy::None;
        return true;
    }
    if (name == "physical" || name == "spread") {
        out = AffinityPolicy::Physical;
        return true;
    }
    if (name == "packed" || name == "smt" || name == "ht") {
        out = AffinityPolicy::Packed;
        return true;
    }
    return false;
}

int select_cpu_for_worker(int worker_index, AffinityPolicy policy, const CpuInfo& info) {
    if (policy == AffinityPolicy::None || info.logical_cpus <= 0) {
        return -1;
    }
    if (policy == AffinityPolicy::Physical && !info.physical_first_order.empty()) {
        return info.physical_first_order[static_cast<std::size_t>(worker_index) %
                                         info.physical_first_order.size()];
    }
    if (policy == AffinityPolicy::Packed && !info.packed_smt_order.empty()) {
        return info.packed_smt_order[static_cast<std::size_t>(worker_index) %
                                     info.packed_smt_order.size()];
    }
    return worker_index % info.logical_cpus;
}

bool pin_pthread_to_cpu(pthread_t thread, int cpu_id) {
    if (cpu_id < 0) {
        return true;
    }
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(cpu_id, &cpuset);
    return pthread_setaffinity_np(thread, sizeof(cpu_set_t), &cpuset) == 0;
}

bool pin_current_thread_to_cpu(int cpu_id) {
    return pin_pthread_to_cpu(pthread_self(), cpu_id);
}

std::string cpu_info_to_json(const CpuInfo& info) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    oss << "{"
        << "\"model_name\":\"" << escape_json(info.model_name) << "\","
        << "\"physical_cores\":" << info.physical_cores << ","
        << "\"logical_cpus\":" << info.logical_cpus << ","
        << "\"threads_per_core\":" << info.threads_per_core << ","
        << "\"l1d_cache\":\"" << escape_json(info.l1d_cache) << "\","
        << "\"l2_cache\":\"" << escape_json(info.l2_cache) << "\","
        << "\"l3_cache\":\"" << escape_json(info.l3_cache) << "\","
        << "\"total_ram_gb\":" << info.total_ram_gb << ","
        << "\"physical_first_order\":[";
    for (std::size_t i = 0; i < info.physical_first_order.size(); ++i) {
        if (i > 0) oss << ",";
        oss << info.physical_first_order[i];
    }
    oss << "],\"packed_smt_order\":[";
    for (std::size_t i = 0; i < info.packed_smt_order.size(); ++i) {
        if (i > 0) oss << ",";
        oss << info.packed_smt_order[i];
    }
    oss << "]}";
    return oss.str();
}

} // namespace pmmb
