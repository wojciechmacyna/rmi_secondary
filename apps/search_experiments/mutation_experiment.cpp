#include "experiments_config/experiment_config.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace experiments;

namespace
{

    constexpr std::size_t base_key_count = 2'000'000;
    constexpr std::size_t inserted_key_count = 1'000'000;
    constexpr std::size_t updated_key_count = 1'000'000;
    constexpr std::size_t removed_key_count = 1'000'000;
    constexpr std::size_t lookup_count = 1'000'000;

    struct StageResult
    {
        std::string distribution;
        std::string stage;
        std::size_t keys = 0;
        std::size_t mutation_count = 0;
        std::optional<double> build_ms;
        std::optional<double> mutation_ms;
        std::optional<double> avg_mutation_ns;
        double avg_search_ns = 0.0;
        std::size_t found = 0;
        std::size_t queried = 0;
    };

    std::optional<double> avg_op_ns(double elapsed_ms, std::size_t count)
    {
        if (count == 0)
        {
            return std::nullopt;
        }
        return (elapsed_ms * 1'000'000.0) / static_cast<double>(count);
    }

    bool verify_removed(RMITree &tree,
                        const std::vector<Entry> &removed,
                        const std::string &stage)
    {
        for (const auto &[key, removed_pos] : removed)
        {
            const auto positions = tree.search(key);
            if (std::find(positions.begin(), positions.end(), removed_pos) != positions.end())
            {
                std::cerr << "Correctness failure after " << stage
                          << ": removed key " << key << " at position " << removed_pos
                          << " is still searchable.\n";
                return false;
            }
        }
        return true;
    }

    void print_stage(const std::string &stage,
                     std::size_t current_key_count,
                     double mutation_ms,
                     double avg_search_ns,
                     std::size_t found_count)
    {
        std::cout << std::fixed << std::setprecision(2)
                  << "[" << stage << "]\n"
                  << "  Keys:            " << current_key_count << '\n'
                  << "  Mutation time:   " << mutation_ms << " ms\n"
                  << "  Average search:  " << avg_search_ns << " ns\n"
                  << "  Passed lookups:  " << found_count << " / " << lookup_count << '\n';
    }

    bool run_mutation_benchmark(Distribution dist_type,
                                std::uint32_t seed,
                                std::vector<StageResult> &results)
    {
        const std::string name = distribution_name(dist_type);
        std::cout << "\n=== Mutation Experiment: " << name << " ===\n";

        auto all_keys = generate_data(base_key_count + inserted_key_count, dist_type, seed);
        if (all_keys.size() < 2)
        {
            std::cerr << "Not enough keys generated for " << name << '\n';
            return false;
        }

        // Hold out a random subset from the same distribution for the insert phase.
        std::mt19937 rng(seed + 100U);
        std::shuffle(all_keys.begin(), all_keys.end(), rng);

        const std::size_t actual_inserts = std::min(inserted_key_count, all_keys.size() - 1);
        std::vector<key_type> inserted_keys(
            all_keys.begin(), all_keys.begin() + static_cast<std::ptrdiff_t>(actual_inserts));
        std::vector<key_type> active_keys(
            all_keys.begin() + static_cast<std::ptrdiff_t>(actual_inserts), all_keys.end());
        std::sort(active_keys.begin(), active_keys.end());

        std::vector<Entry> active_entries;
        active_entries.reserve(active_keys.size() + inserted_keys.size());
        for (std::size_t i = 0; i < active_keys.size(); ++i)
        {
            active_entries.emplace_back(active_keys[i], static_cast<position_type>(i));
        }

        // 1. Build & Baseline
        torch::manual_seed(seed);
        auto tree = make_rmi();
        const auto build_start = std::chrono::steady_clock::now();
        tree.train(active_keys);
        const auto build_end = std::chrono::steady_clock::now();
        const double build_ms =
            std::chrono::duration<double, std::milli>(build_end - build_start).count();

        std::cout << std::fixed << std::setprecision(2)
                  << "Initial training (" << active_keys.size() << " keys): "
                  << build_ms << " ms\n";

        std::size_t found_count = 0;
        const double baseline_ns =
            benchmark_searches(tree, active_keys, lookup_count, found_count, seed + 1U);
        print_stage("baseline", active_keys.size(), 0.0, baseline_ns, found_count);
        results.push_back({name, "baseline", active_keys.size(), 0,
                           build_ms, std::nullopt, std::nullopt,
                           baseline_ns, found_count, lookup_count});

        // 2. Inserts
        const std::size_t base_size = active_keys.size();
        std::vector<Entry> insert_ops;
        insert_ops.reserve(inserted_keys.size());
        for (std::size_t i = 0; i < inserted_keys.size(); ++i)
        {
            insert_ops.emplace_back(inserted_keys[i], static_cast<position_type>(base_size + i));
        }

        const auto insert_start = std::chrono::steady_clock::now();
        for (const auto &[key, pos] : insert_ops)
        {
            tree.insert(key, pos);
        }
        const auto insert_end = std::chrono::steady_clock::now();
        const double insert_ms =
            std::chrono::duration<double, std::milli>(insert_end - insert_start).count();

        active_keys.insert(active_keys.end(), inserted_keys.begin(), inserted_keys.end());
        std::sort(active_keys.begin(), active_keys.end());
        active_entries.insert(active_entries.end(), insert_ops.begin(), insert_ops.end());

        if (!verify_present(tree, active_entries, "inserts (" + name + ")"))
        {
            return false;
        }
        const double insert_search_ns =
            benchmark_searches(tree, active_keys, lookup_count, found_count, seed + 2U);
        print_stage("after inserts (" + std::to_string(insert_ops.size()) + ")",
                    active_keys.size(), insert_ms, insert_search_ns, found_count);
        results.push_back({name, "inserts", active_keys.size(), insert_ops.size(),
                           std::nullopt, insert_ms, avg_op_ns(insert_ms, insert_ops.size()),
                           insert_search_ns, found_count, lookup_count});

        // 3. Updates
        std::vector<std::size_t> update_indices(active_entries.size());
        std::iota(update_indices.begin(), update_indices.end(), 0);
        std::shuffle(update_indices.begin(), update_indices.end(), rng);
        update_indices.resize(std::min(updated_key_count, update_indices.size()));

        position_type next_pos = static_cast<position_type>(base_size + inserted_keys.size());
        const auto update_start = std::chrono::steady_clock::now();
        for (const std::size_t index : update_indices)
        {
            auto &[key, pos] = active_entries[index];
            tree.update(key, pos, next_pos);
            pos = next_pos++;
        }
        const auto update_end = std::chrono::steady_clock::now();
        const double update_ms =
            std::chrono::duration<double, std::milli>(update_end - update_start).count();

        if (!verify_present(tree, active_entries, "updates (" + name + ")"))
        {
            return false;
        }
        const double update_search_ns =
            benchmark_searches(tree, active_keys, lookup_count, found_count, seed + 3U);
        print_stage("after updates (" + std::to_string(update_indices.size()) + ")",
                    active_keys.size(), update_ms, update_search_ns, found_count);
        results.push_back({name, "updates", active_keys.size(), update_indices.size(),
                           std::nullopt, update_ms, avg_op_ns(update_ms, update_indices.size()),
                           update_search_ns, found_count, lookup_count});

        // 4. Removes
        std::vector<std::size_t> remove_indices(active_entries.size());
        std::iota(remove_indices.begin(), remove_indices.end(), 0);
        std::shuffle(remove_indices.begin(), remove_indices.end(), rng);
        remove_indices.resize(std::min(removed_key_count, active_entries.size() - 1));

        std::vector<Entry> removed_entries;
        std::vector<key_type> removed_keys;
        removed_entries.reserve(remove_indices.size());
        removed_keys.reserve(remove_indices.size());

        const auto remove_start = std::chrono::steady_clock::now();
        for (const std::size_t index : remove_indices)
        {
            const Entry entry = active_entries[index];
            removed_entries.push_back(entry);
            removed_keys.push_back(entry.first);
            tree.remove(entry.first, entry.second);
        }
        const auto remove_end = std::chrono::steady_clock::now();
        const double remove_ms =
            std::chrono::duration<double, std::milli>(remove_end - remove_start).count();

        std::sort(removed_keys.begin(), removed_keys.end());
        std::vector<bool> is_removed(active_entries.size(), false);
        for (const std::size_t index : remove_indices)
        {
            is_removed[index] = true;
        }

        std::vector<Entry> remaining_entries;
        remaining_entries.reserve(active_entries.size() - removed_entries.size());
        for (std::size_t i = 0; i < active_entries.size(); ++i)
        {
            if (!is_removed[i])
            {
                remaining_entries.push_back(active_entries[i]);
            }
        }
        active_entries = std::move(remaining_entries);

        std::vector<key_type> remaining_keys;
        remaining_keys.reserve(active_keys.size() - removed_keys.size());
        std::set_difference(active_keys.begin(), active_keys.end(),
                            removed_keys.begin(), removed_keys.end(),
                            std::back_inserter(remaining_keys));
        active_keys = std::move(remaining_keys);

        if (!verify_removed(tree, removed_entries, "removes (" + name + ")") ||
            !verify_present(tree, active_entries, "removes (" + name + ")"))
        {
            return false;
        }
        const double remove_search_ns =
            benchmark_searches(tree, active_keys, lookup_count, found_count, seed + 4U);
        print_stage("after removes (" + std::to_string(removed_entries.size()) + ")",
                    active_keys.size(), remove_ms, remove_search_ns, found_count);
        results.push_back({name, "removes", active_keys.size(), removed_entries.size(),
                           std::nullopt, remove_ms, avg_op_ns(remove_ms, removed_entries.size()),
                           remove_search_ns, found_count, lookup_count});

        return true;
    }

    void save_csv(const std::vector<StageResult> &results,
                  const std::string &path = "mutation_experiments_results.csv")
    {
        std::ofstream csv(path);
        if (!csv)
        {
            throw std::runtime_error("Cannot open CSV file for writing: " + path);
        }

        csv << "distribution,stage,keys,mutation_count,build_ms,mutation_ms,avg_mutation_ns,avg_search_ns,found,queried\n";
        csv << std::fixed << std::setprecision(2);
        for (const auto &r : results)
        {
            csv << r.distribution << ','
                << r.stage << ','
                << r.keys << ','
                << r.mutation_count << ',';
            if (r.build_ms)
            {
                csv << *r.build_ms;
            }
            csv << ',';
            if (r.mutation_ms)
            {
                csv << *r.mutation_ms;
            }
            csv << ',';
            if (r.avg_mutation_ns)
            {
                csv << *r.avg_mutation_ns;
            }
            csv << ','
                << r.avg_search_ns << ','
                << r.found << ','
                << r.queried << '\n';
        }

        if (!csv)
        {
            throw std::runtime_error("Failed while writing CSV file: " + path);
        }

        std::cout << "\nCSV saved: " << path << '\n';
    }

} // namespace

int main()
{
    try
    {
        std::vector<StageResult> results;
        results.reserve(16);

        bool ok = true;
        ok &= run_mutation_benchmark(Distribution::Uniform, base_seed + 1000, results);
        ok &= run_mutation_benchmark(Distribution::Normal, base_seed + 2000, results);
        ok &= run_mutation_benchmark(Distribution::Lognormal, base_seed + 3000, results);
        ok &= run_mutation_benchmark(Distribution::Exponential, base_seed + 4000, results);

        save_csv(results);

        if (!ok)
        {
            std::cerr << "\nOne or more mutation experiments failed.\n";
            return 1;
        }

        std::cout << "\nAll mutation experiments passed.\n";
        return 0;
    }
    catch (const std::exception &error)
    {
        std::cerr << "Mutation experiment failed: " << error.what() << '\n';
        return 1;
    }
}