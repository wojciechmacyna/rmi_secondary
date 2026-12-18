#include "experiments_config/experiment_config.hpp"

#include <matplot/matplot.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace experiments;

namespace
{

    constexpr std::size_t data_size = 20'000'000;
    constexpr std::size_t lookup_count = 100'000;
    constexpr std::array<Distribution, 3> tested_distributions{
        Distribution::Uniform,
        Distribution::Normal,
        Distribution::Lognormal,
    };

    struct LeafStat
    {
        std::size_t leaf_id = 0;
        std::size_t leaf_size = 0;
        double max_error = 0.0;
    };

    struct BenchmarkResult
    {
        std::string distribution;
        std::size_t total_keys = 0;
        double build_time_ms = 0.0;
        double average_lookup_ns = 0.0;
        std::size_t found = 0;
        std::size_t queried = 0;
        std::size_t leaf_count = 0;
        double leaf_max_error = 0.0;
        std::vector<LeafStat> leaf_stats;
    };

    BenchmarkResult run_benchmark(Distribution dist_type, std::uint32_t seed)
    {
        const std::string name = distribution_name(dist_type);
        const auto data = generate_data(data_size, dist_type, seed);

        std::cout << "\n=== Running test: " << name << " Distribution ===\n";
        std::cout << "Data size (keys): " << data.size() << '\n';

        torch::manual_seed(seed);
        RMITree tree = make_rmi();

        // Phase 1: Construction Time
        const auto build_start = std::chrono::steady_clock::now();
        tree.train(data);
        const auto build_end = std::chrono::steady_clock::now();
        const double build_ms =
            std::chrono::duration<double, std::milli>(build_end - build_start).count();
        std::cout << "[Construction] RMI build time: " << build_ms << " ms\n";

        // Phase 2: Lookup
        const auto lookup_keys = generate_lookup_keys(data, lookup_count, base_seed);
        std::size_t found_count = 0;

        const auto search_start = std::chrono::steady_clock::now();
        for (const key_type key : lookup_keys)
        {
            const auto pos = tree.search(key);
            if (std::find_if(pos.begin(), pos.end(),
                             [&](position_type p)
                             { return p < data.size() && data[p] == key; }) != pos.end())
            {
                ++found_count;
            }
        }
        const auto search_end = std::chrono::steady_clock::now();
        const double avg_lookup_ns =
            std::chrono::duration<double, std::nano>(search_end - search_start).count() /
            static_cast<double>(lookup_keys.size());

        std::cout << "[Lookup] Average time per query: " << avg_lookup_ns << " ns\n";
        std::cout << "[Lookup] Found: " << found_count << " / " << lookup_keys.size() << '\n';

        const auto &leaves = tree.get_leaves();
        std::vector<LeafStat> leaf_stats;
        leaf_stats.reserve(leaves.size());
        double max_error = 0.0;
        for (std::size_t i = 0; i < leaves.size(); ++i)
        {
            const auto cur_size = static_cast<std::size_t>(leaves[i].get_static_size());
            const double cur_error = leaves[i].get_max_error();
            max_error = std::max(max_error, cur_error);
            leaf_stats.push_back({i, cur_size, cur_error});
            std::cout << "Leaf " << i << " Size: " << cur_size
                      << ": Maximum error = " << cur_error << '\n';
        }

        return {name, data.size(), build_ms, avg_lookup_ns, found_count,
                lookup_keys.size(), leaves.size(), max_error, std::move(leaf_stats)};
    }

    void save_csv(const std::vector<BenchmarkResult> &results,
                  const std::string &path = "search_experiments_results.csv")
    {
        std::ofstream csv(path);
        if (!csv)
        {
            throw std::runtime_error("Cannot open CSV file for writing: " + path);
        }

        csv << "distribution,total_keys,build_ms,avg_lookup_ns,found,queried,leaf_count,max_leaf_error\n";
        csv << std::fixed << std::setprecision(2);
        for (const auto &r : results)
        {
            csv << r.distribution << ','
                << r.total_keys << ','
                << r.build_time_ms << ','
                << r.average_lookup_ns << ','
                << r.found << ','
                << r.queried << ','
                << r.leaf_count << ','
                << r.leaf_max_error << '\n';
        }

        if (!csv)
        {
            throw std::runtime_error("Failed while writing CSV file: " + path);
        }

        std::cout << "CSV saved: " << path << '\n';
    }

    void save_leaves_csv(const std::vector<BenchmarkResult> &results,
                         const std::string &path = "search_experiments_leaves.csv")
    {
        std::ofstream csv(path);
        if (!csv)
        {
            throw std::runtime_error("Cannot open CSV file for writing: " + path);
        }

        csv << "distribution,leaf_id,leaf_size,max_error\n";
        csv << std::fixed << std::setprecision(2);
        for (const auto &r : results)
        {
            for (const auto &leaf : r.leaf_stats)
            {
                csv << r.distribution << ','
                    << leaf.leaf_id << ','
                    << leaf.leaf_size << ','
                    << leaf.max_error << '\n';
            }
        }

        if (!csv)
        {
            throw std::runtime_error("Failed while writing CSV file: " + path);
        }

        std::cout << "CSV saved: " << path << '\n';
    }

    void save_plots(const std::vector<BenchmarkResult> &results)
    {
        std::vector<std::string> labels;
        std::vector<double> build_times, lookup_times, ticks;
        for (std::size_t i = 0; i < results.size(); ++i)
        {
            labels.push_back(distribution_name(tested_distributions[i]));
            build_times.push_back(results[i].build_time_ms);
            lookup_times.push_back(results[i].average_lookup_ns);
            ticks.push_back(static_cast<double>(i + 1));
        }

        matplot::figure(true);
        matplot::bar(build_times);
        matplot::title("RMI Build Time by Data Distribution");
        matplot::xlabel("Data Distribution");
        matplot::ylabel("Build Time (ms)");
        matplot::xticks(ticks);
        matplot::xticklabels(labels);
        matplot::save("search_experiments_build_time.png");

        matplot::figure(true);
        matplot::bar(lookup_times);
        matplot::title("Average RMI Lookup Time by Data Distribution");
        matplot::xlabel("Data Distribution");
        matplot::ylabel("Average Lookup Time (ns)");
        matplot::xticks(ticks);
        matplot::xticklabels(labels);
        matplot::save("search_experiments_lookup_time.png");

        std::cout << "Plots saved: search_experiments_build_time.png, "
                  << "search_experiments_lookup_time.png\n";
    }

} // namespace

int main()
{
    try
    {
        std::vector<BenchmarkResult> results;
        for (std::size_t i = 0; i < tested_distributions.size(); ++i)
        {
            const auto seed = base_seed + static_cast<std::uint32_t>((i + 1) * 1000U);
            results.push_back(run_benchmark(tested_distributions[i], seed));
        }
        save_csv(results);
        save_leaves_csv(results);
        save_plots(results);
        return 0;
    }
    catch (const std::exception &error)
    {
        std::cerr << "Search experiments failed: " << error.what() << '\n';
        return 1;
    }
}