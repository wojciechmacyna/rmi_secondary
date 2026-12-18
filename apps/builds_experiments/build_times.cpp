#include "experiments_config/experiment_config.hpp"

#include <matplot/matplot.h>
#include <tlx/container/btree_multimap.hpp>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace experiments;

namespace
{

    constexpr std::array<std::size_t, 4> data_sizes{
        10'000, 100'000, 1'000'000, 10'000'000};
    constexpr std::size_t repetition_count = 10;
    constexpr std::size_t query_count = 100'000;

    using BTree = MapAdapter<tlx::btree_multimap<key_type, position_type>>;
    using RBTree = MapAdapter<std::multimap<key_type, position_type>>;

    constexpr std::array<const char *, 3> labels{
        "RMI", "TLX B+ tree", "std::multimap"};

    struct DistributionSpec
    {
        Distribution kind;
        const char *file_suffix;
    };

    constexpr std::array<DistributionSpec, 3> tested_distributions{{
        {Distribution::Uniform, "uniform"},
        {Distribution::Normal, "normal"},
        {Distribution::Lognormal, "lognormal"},
    }};

    struct AverageTimes
    {
        double build_ms = 0.0;
        double search_ns = 0.0;
    };

    struct StructureResults
    {
        std::vector<double> build_ms;
        std::vector<double> search_ns;
    };

    struct DistributionResults
    {
        DistributionSpec spec;
        std::array<StructureResults, labels.size()> structures;
        std::vector<std::size_t> actual_data_sizes;
    };

    std::vector<Entry> generate_queries(const std::vector<key_type> &data, std::uint32_t seed)
    {
        std::mt19937 gen(seed);
        std::uniform_int_distribution<std::size_t> idx_dist(0, data.size() - 1);
        std::vector<Entry> queries;
        queries.reserve(query_count);
        for (std::size_t i = 0; i < query_count; ++i)
        {
            const std::size_t idx = idx_dist(gen);
            queries.emplace_back(data[idx], static_cast<position_type>(idx));
        }
        return queries;
    }

    template <typename Index>
    AverageTimes benchmark_index(const std::vector<key_type> &data,
                                 const std::vector<Entry> &queries,
                                 std::uint32_t seed)
    {
        double total_build_ms = 0.0;
        double total_search_ns = 0.0;

        for (std::size_t rep = 0; rep < repetition_count; ++rep)
        {
            torch::manual_seed(seed + static_cast<std::uint32_t>(rep));

            const auto build_start = std::chrono::steady_clock::now();
            Index index;
            index.build(data);
            const auto build_end = std::chrono::steady_clock::now();
            total_build_ms +=
                std::chrono::duration<double, std::milli>(build_end - build_start).count();

            std::size_t found_count = 0;
            const auto search_start = std::chrono::steady_clock::now();
            for (const auto &[key, expected_pos] : queries)
            {
                if (index.matches(key, expected_pos))
                {
                    ++found_count;
                }
            }
            const auto search_end = std::chrono::steady_clock::now();
            total_search_ns +=
                std::chrono::duration<double, std::nano>(search_end - search_start).count() /
                static_cast<double>(queries.size());

            if (found_count != queries.size())
            {
                throw std::runtime_error(
                    "Search correctness failed: found " + std::to_string(found_count) +
                    " of " + std::to_string(queries.size()) + " queries.");
            }
        }

        const double reps = static_cast<double>(repetition_count);
        return {total_build_ms / reps, total_search_ns / reps};
    }

    void run_dataset(const DistributionSpec &spec,
                     std::size_t data_size,
                     std::uint32_t seed,
                     DistributionResults &results)
    {
        const auto data = generate_data(data_size, spec.kind, seed);
        const auto queries = generate_queries(data, seed + 1U);

        std::cout << '\n'
                  << distribution_name(spec.kind) << " distribution, "
                  << data.size() << " keys, repetitions=" << repetition_count << '\n';

        const std::array<AverageTimes, labels.size()> measurements{
            benchmark_index<RmiAdapter>(data, queries, seed + 10U),
            benchmark_index<BTree>(data, queries, seed + 20U),
            benchmark_index<RBTree>(data, queries, seed + 30U),
        };

        std::cout << std::fixed << std::setprecision(2);
        for (std::size_t i = 0; i < measurements.size(); ++i)
        {
            results.structures[i].build_ms.push_back(measurements[i].build_ms);
            results.structures[i].search_ns.push_back(measurements[i].search_ns);
            std::cout << labels[i]
                      << ": average build=" << measurements[i].build_ms << " ms"
                      << ", average search=" << measurements[i].search_ns << " ns/query\n";
        }
        results.actual_data_sizes.push_back(data.size());
    }

    void save_csv(const std::vector<DistributionResults> &results,
                  const std::string &path = "build_experiments_results.csv")
    {
        std::ofstream csv(path);
        if (!csv)
        {
            throw std::runtime_error("Cannot open CSV file for writing: " + path);
        }

        csv << "distribution,index,data_size,repetitions,queries,avg_build_ms,avg_search_ns\n";
        csv << std::fixed << std::setprecision(2);
        for (const auto &res : results)
        {
            const std::string dist_name = distribution_name(res.spec.kind);
            for (std::size_t size_idx = 0; size_idx < res.actual_data_sizes.size(); ++size_idx)
            {
                const std::size_t n = res.actual_data_sizes[size_idx];
                for (std::size_t s = 0; s < labels.size(); ++s)
                {
                    csv << dist_name << ','
                        << labels[s] << ','
                        << n << ','
                        << repetition_count << ','
                        << query_count << ','
                        << res.structures[s].build_ms[size_idx] << ','
                        << res.structures[s].search_ns[size_idx] << '\n';
                }
            }
        }

        if (!csv)
        {
            throw std::runtime_error("Failed while writing CSV file: " + path);
        }

        std::cout << "\nCSV saved: " << path << '\n';
    }

    void save_metric_plot(const DistributionResults &result, bool plot_build_time)
    {
        matplot::figure(true);

        std::vector<double> centers;
        std::vector<std::string> size_labels;
        for (std::size_t i = 0; i < result.actual_data_sizes.size(); ++i)
        {
            centers.push_back(static_cast<double>(i + 1));
            size_labels.push_back(std::to_string(result.actual_data_sizes[i]));
        }

        constexpr double bar_width = 0.22;
        constexpr std::array<double, labels.size()> offsets{-0.24, 0.0, 0.24};

        for (std::size_t s = 0; s < labels.size(); ++s)
        {
            std::vector<double> x;
            for (const double c : centers)
            {
                x.push_back(c + offsets[s]);
            }

            const auto &values = plot_build_time ? result.structures[s].build_ms
                                                 : result.structures[s].search_ns;
            auto bars = matplot::bar(x, values);
            bars->bar_width(bar_width);
            bars->display_name(labels[s]);
            if (s == 0)
            {
                matplot::hold(matplot::on);
            }
        }

        const std::string metric = plot_build_time ? "build_time" : "search_time";
        const std::string title = plot_build_time ? "Average Build Time - "
                                                  : "Average Search Time - ";
        matplot::title(title + distribution_name(result.spec.kind) + " distribution");
        matplot::xlabel("Actual dataset size (keys)");
        matplot::ylabel(plot_build_time ? "Average Build Time (ms)"
                                        : "Average Search Time (ns/query)");
        matplot::xticks(centers);
        matplot::xticklabels(size_labels);
        matplot::legend();
        matplot::save("build_experiments_" + metric + "_" + result.spec.file_suffix + ".png");
    }

} // namespace

int main()
{
    try
    {
        std::vector<DistributionResults> results;
        for (std::size_t d = 0; d < tested_distributions.size(); ++d)
        {
            results.push_back({tested_distributions[d], {}, {}});
            for (std::size_t s = 0; s < data_sizes.size(); ++s)
            {
                const auto seed = base_seed +
                                  static_cast<std::uint32_t>((d + 1) * 1000U + s * 100U);
                run_dataset(tested_distributions[d], data_sizes[s], seed, results.back());
            }
        }

        save_csv(results);

        for (const auto &res : results)
        {
            save_metric_plot(res, true);
            save_metric_plot(res, false);
        }

        std::cout << "\nSaved average build/search bar charts in the current directory.\n";
        return 0;
    }
    catch (const std::exception &error)
    {
        std::cerr << "Build experiments failed: " << error.what() << '\n';
        return 1;
    }
}