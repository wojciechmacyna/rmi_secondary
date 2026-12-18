#include "experiments_config/experiment_config.hpp"

#include "alex_multimap.h"
#include <matplot/matplot.h>
#include <tlx/container/btree_multimap.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace experiments;

namespace
{

    using BTree = MapAdapter<tlx::btree_multimap<key_type, position_type>>;
    using RBTree = MapAdapter<std::multimap<key_type, position_type>>;

    constexpr std::size_t base_key_count = 2'000'000;
    constexpr std::size_t inserted_key_count = 500'000;
    constexpr std::size_t insert_rounds = 5;
    constexpr std::size_t lookup_count = 2'000'000;

    // Proporcja operacji zapisu do wszystkich operacji w tym eksperymencie (~0.172).
    // Dla testow wrazliwosci mozesz podmienic na 0.0 (read-only) lub 0.5 (50/50).
    constexpr double total_inserts =
        static_cast<double>(inserted_key_count * insert_rounds);
    constexpr double total_lookups =
        static_cast<double>(lookup_count * (insert_rounds + 1));
    constexpr double alex_expected_insert_frac =
        total_inserts / (total_inserts + total_lookups);

    struct AlexAdapter
    {
        using AlexMap = alex::AlexMultimap<key_type, position_type>;

        AlexMap map;
        double expected_insert_frac;

        explicit AlexAdapter(double insert_frac = alex_expected_insert_frac)
            : expected_insert_frac(insert_frac)
        {
        }

        void build(const std::vector<key_type> &keys)
        {
            if (keys.empty())
            {
                return;
            }
            if (keys.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            {
                throw std::overflow_error("Dataset size exceeds AlexMultimap::bulk_load int limit.");
            }

            std::vector<Entry> values;
            values.reserve(keys.size());
            for (std::size_t i = 0; i < keys.size(); ++i)
            {
                values.emplace_back(keys[i], static_cast<position_type>(i));
            }
            if (!std::is_sorted(keys.begin(), keys.end()))
            {
                std::sort(values.begin(), values.end());
            }

            map.set_expected_insert_frac(expected_insert_frac);
            map.bulk_load(values.data(), static_cast<int>(values.size()));
        }

        void insert(key_type key, position_type pos)
        {
            map.insert(key, pos);
        }

        std::vector<position_type> search(key_type key)
        {
            std::vector<position_type> positions;
            const auto [first, last] = map.equal_range(key);
            for (auto it = first; it != last; ++it)
            {
                positions.push_back(it.payload());
            }
            return positions;
        }

        bool matches(key_type key, position_type expected_pos)
        {
            const auto [first, last] = map.equal_range(key);
            for (auto it = first; it != last; ++it)
            {
                if (it.payload() == expected_pos)
                {
                    return true;
                }
            }
            return false;
        }
    };

    using Alex = AlexAdapter;

    struct Workload
    {
        std::vector<key_type> base_keys;
        std::vector<std::vector<Entry>> insert_batches;
    };

    Workload build_workload(Distribution dist_type, std::uint32_t seed)
    {
        Workload workload;
        workload.base_keys = generate_data(base_key_count, dist_type, seed);
        workload.insert_batches.reserve(insert_rounds);

        key_type max_key = workload.base_keys.back();
        std::size_t next_pos = workload.base_keys.size();

        for (std::size_t r = 0; r < insert_rounds; ++r)
        {
            if (max_key == std::numeric_limits<key_type>::max())
            {
                throw std::overflow_error("max_key reached key_type::max().");
            }
            const auto new_keys = generate_data(
                inserted_key_count, dist_type,
                seed + static_cast<std::uint32_t>(r + 1)); // add max_key + 1 as secondary argument to ensure new keys are larger than max_key so there won't be duplicates

            std::vector<Entry> batch;
            batch.reserve(new_keys.size());
            for (const key_type key : new_keys)
            {
                batch.emplace_back(key, static_cast<position_type>(next_pos++));
            }
            max_key = new_keys.back();
            workload.insert_batches.push_back(std::move(batch));
        }
        return workload;
    }

    template <typename Index>
    bool run_index(const std::string &dist_name,
                   const char *index_name,
                   const Workload &workload,
                   std::uint32_t seed,
                   std::vector<double> &search_times,
                   std::vector<double> &insert_times,
                   std::ofstream &csv)
    {
        std::cout << "\n--- " << index_name << " ---\n";

        Index index;
        auto all_keys = workload.base_keys;
        all_keys.reserve(workload.base_keys.size() + inserted_key_count * insert_rounds);
        search_times.reserve(insert_rounds + 1);
        insert_times.reserve(insert_rounds);

        const auto build_start = std::chrono::steady_clock::now();
        index.build(workload.base_keys);
        const auto build_end = std::chrono::steady_clock::now();
        const double build_ms =
            std::chrono::duration<double, std::milli>(build_end - build_start).count();
        std::cout << std::fixed << std::setprecision(2)
                  << "Initial build (" << workload.base_keys.size() << " keys): "
                  << build_ms << " ms\n";

        std::size_t found_count = 0;
        const double baseline_ns =
            benchmark_searches(index, all_keys, lookup_count, found_count, seed + 100U);
        search_times.push_back(baseline_ns);
        std::cout << "[baseline] keys=" << all_keys.size()
                  << " | avg_search=" << baseline_ns << " ns"
                  << " | found=" << found_count << '/' << lookup_count << '\n';
        csv << dist_name << ',' << index_name << ",0,0,"
            << all_keys.size() << ',' << build_ms << ",,"
            << baseline_ns << ',' << found_count << ',' << lookup_count
            << '\n' << std::flush;
        if (found_count != lookup_count)
        {
            std::cerr << "Baseline search missed keys for " << index_name << '\n';
            return false;
        }

        for (std::size_t r = 0; r < workload.insert_batches.size(); ++r)
        {
            const auto &batch = workload.insert_batches[r];

            const auto start = std::chrono::steady_clock::now();
            for (const auto &[key, pos] : batch)
            {
                index.insert(key, pos);
            }
            const auto end = std::chrono::steady_clock::now();
            const double avg_insert_ns =
                std::chrono::duration<double, std::nano>(end - start).count() /
                static_cast<double>(batch.size());
            insert_times.push_back(avg_insert_ns);

            for (const auto &[key, pos] : batch)
            {
                all_keys.push_back(key);
            }

            const double search_ns = benchmark_searches(
                index, all_keys, lookup_count, found_count,
                seed + 101U + static_cast<std::uint32_t>(r));
            search_times.push_back(search_ns);

            std::cout << "[round " << (r + 1) << "] inserted=" << batch.size()
                      << " | total_keys=" << all_keys.size()
                      << " | avg_insert=" << avg_insert_ns << " ns/key"
                      << " | avg_search=" << search_ns << " ns"
                      << " | found=" << found_count << '/' << lookup_count << '\n';
            csv << dist_name << ',' << index_name << ',' << (r + 1) << ','
                << batch.size() << ',' << all_keys.size() << ",,"
                << avg_insert_ns << ',' << search_ns << ','
                << found_count << ',' << lookup_count
                << '\n' << std::flush;
            if (found_count != lookup_count)
            {
                std::cerr << "Search benchmark missed keys for " << index_name
                          << " round " << (r + 1) << '\n';
                return false;
            }
        }
        return true;
    }

    void save_plot(const std::string &title,
                   const std::string &ylabel,
                   const std::string &filename,
                   const std::vector<double> &x,
                   const std::vector<double> &rmi,
                   const std::vector<double> &bptree,
                   const std::vector<double> &rbtree,
                   const std::vector<double> &alex)
    {
#ifdef RMI_SKIP_PLOTS
        return;
#endif
        auto fig = matplot::figure(true);
        fig->size(900, 550);
        auto ax = fig->current_axes();
        ax->title(title);
        ax->hold(matplot::on);
        ax->plot(x, rmi, "-o")->display_name("RMI");
        ax->plot(x, bptree, "-s")->display_name("TLX B+ tree");
        ax->plot(x, rbtree, "-^")->display_name("std::multimap");
        ax->plot(x, alex, "-d")->display_name("ALEX");
        ax->xticks(x);
        ax->xlabel("Data size (millions of keys)");
        ax->ylabel(ylabel);
        ax->legend({"RMI", "TLX B+ tree", "std::multimap", "ALEX"});
        ax->legend()->location(matplot::legend::general_alignment::right);
        fig->save(filename);
    }

    bool run_experiment(Distribution dist_type, std::uint32_t seed, std::ofstream &csv)
    {
        const std::string name = distribution_name(dist_type);
        std::cout << "\n=== Sequence Insert Comparison: " << name << " ===\n";
        torch::manual_seed(seed);

        const Workload workload = build_workload(dist_type, seed);

        std::vector<double> search_x;
        search_x.reserve(insert_rounds + 1);
        std::size_t total_keys = workload.base_keys.size();
        search_x.push_back(static_cast<double>(total_keys) / 1e6);
        for (const auto &batch : workload.insert_batches)
        {
            total_keys += batch.size();
            search_x.push_back(static_cast<double>(total_keys) / 1e6);
        }

        std::vector<double> rmi_searches, rmi_inserts;
        std::vector<double> bptree_searches, bptree_inserts;
        std::vector<double> rbtree_searches, rbtree_inserts;
        std::vector<double> alex_searches, alex_inserts;

        const bool ok =
            run_index<RmiAdapter>(name, "RMI", workload, seed, rmi_searches, rmi_inserts, csv) &&
            run_index<BTree>(name, "TLX B+ tree", workload, seed, bptree_searches, bptree_inserts, csv) &&
            run_index<RBTree>(name, "std::multimap", workload, seed, rbtree_searches, rbtree_inserts, csv) &&
            run_index<Alex>(name, "ALEX", workload, seed, alex_searches, alex_inserts, csv);
        if (!ok)
        {
            return false;
        }

        save_plot("Sequence Insert Search Comparison — " + name,
                  "Average Search Time (ns)",
                  name + "_search_comparison.png",
                  search_x, rmi_searches, bptree_searches, rbtree_searches, alex_searches);

        const std::vector<double> insert_x(search_x.begin() + 1, search_x.end());
        save_plot("Sequence Insert Time Comparison — " + name,
                  "Average Insert Time (ns/key)",
                  name + "_insert_comparison.png",
                  insert_x, rmi_inserts, bptree_inserts, rbtree_inserts, alex_inserts);

        return true;
    }

} // namespace

int main()
{
    try
    {
        const std::string csv_path = "sequence_insert_results.csv";
        std::ofstream csv(csv_path, std::ios::out | std::ios::trunc);
        if (!csv)
        {
            throw std::runtime_error("Failed to open output CSV file: " + csv_path);
        }
        csv << std::fixed << std::setprecision(2);
        csv << "distribution,index,round,inserted,total_keys,build_ms,avg_insert_ns,avg_search_ns,found,queried\n"
            << std::flush;

        bool ok = true;
        ok &= run_experiment(Distribution::Uniform, base_seed + 1000, csv);
        ok &= run_experiment(Distribution::Normal, base_seed + 2000, csv);
        ok &= run_experiment(Distribution::Lognormal, base_seed + 3000, csv);
        // ok &= run_experiment(Distribution::Exponential, base_seed + 4000, csv);

        if (!ok)
        {
            std::cerr << "\nOne or more sequence insert comparisons failed.\n";
            return 1;
        }

        std::cout << "\nAll sequence insert comparisons passed. Results saved to "
                  << csv_path << '\n';
        return 0;
    }
    catch (const std::exception &error)
    {
        std::cerr << "Sequence insert comparison failed: " << error.what() << '\n';
        return 1;
    }
}