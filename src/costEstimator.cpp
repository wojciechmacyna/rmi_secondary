#include "rmi/costEstimator.hpp"

#include <cmath>

double LinearCostEstimator::estimate_build_cost(std::size_t static_size, std::size_t buffer_size, double previous_training_time) const
{
    constexpr double weight = 0.5;
    return static_cast<double>(static_size + buffer_size) * weight;
}

double LinearCostEstimator::estimate_search_penalty(
    std::uint64_t queries,
    double moving_avg_search_steps,
    std::size_t,
    std::size_t,
    std::size_t) const
{
    constexpr double weight = 2.0;
    return static_cast<double>(queries) * moving_avg_search_steps * weight;
}

double AverageCostEstimator::estimate_build_cost(std::size_t static_size, std::size_t buffer_size, double previous_training_time) const
{
    if (buffer_size == 0)
        return 0.0;

    std::size_t data_size = static_cast<std::size_t>(static_size + buffer_size);
    constexpr double default_ns_per_key = 20.0;

    double ns_per_key = (previous_training_time > 0.0 && static_size > 0)
                            ? (previous_training_time / static_cast<double>(static_size))
                            : default_ns_per_key;

    //merge overhead
    double merge_overhead = (data_size > 1) ? 0.20 : 0.0;

    return static_cast<double>(data_size) * ns_per_key * (1.0 + merge_overhead);
}

double AverageCostEstimator::estimate_search_penalty(
    std::uint64_t queries,
    double moving_avg_search_steps,
    std::size_t max_searched_steps,
    std::size_t buffer_size,
    std::size_t static_size) const
{
    // Time per last-mile search comparison (binary/exponential search step in ns)
    constexpr double ns_per_search_step = 4.0;

    // Overhead of using the separate delta buffer
    constexpr double buffer_probe_overhead_ns = 5.0;

    // Assume well-tuned RMI typically has a post-rebuild error bound of ~16 to 256 keys,
    // which takes log2(256) ≈ 8 binary search steps.
    constexpr double ideal_rmi_steps = 8.0;

    // Observed excess steps in the static RMI
    double effective_rmi_steps = (max_searched_steps > 0)
                                     ? (0.85 * moving_avg_search_steps) + (0.15 * static_cast<double>(max_searched_steps))
                                     : moving_avg_search_steps;

    double excess_rmi_steps = std::max(0.0, effective_rmi_steps - ideal_rmi_steps);

    // Penalty from having to also query the delta buffer
    double buffer_steps = (buffer_size > 0)
                              ? std::log2(static_cast<double>(buffer_size) + 1.0)
                              : 0.0;

    // Total wasted nanoseconds per query
    double penalty_per_query_ns = (excess_rmi_steps * ns_per_search_step) +
                                  (buffer_size > 0 ? buffer_probe_overhead_ns + (buffer_steps * ns_per_search_step) : 0.0);

    return static_cast<double>(queries) * penalty_per_query_ns;
}
