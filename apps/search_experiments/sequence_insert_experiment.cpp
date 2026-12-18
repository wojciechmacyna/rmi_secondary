#include "experiments_config/experiment_config.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace experiments;

namespace
{

    constexpr std::size_t base_key_count = 20'000'000;
    constexpr std::size_t inserted_key_count = 5'000'000;
    constexpr std::size_t insert_rounds = 5;
    constexpr std::size_t lookup_count = 20'000'000;

    struct InsertResult
    {
        std::vector<Entry> inserted_values;
        double insert_ms = 0.0;
        double average_insert_time_ns = 0.0;
    };

    struct RoundRecord
    {
        std::string distribution;
        std::size_t round = 0;
        std::size_t inserted_keys = 0;
        std::size_t total_keys = 0;
        std::optional<double> train_ms;
        std::optional<double> insert_ms;
        std::optional<double> avg_insert_ns;
        double avg_search_ns = 0.0;
        std::size_t found = 0;
        std::size_t queried = 0;
    };

    void save_csv(const std::vector<RoundRecord> &rows,
                  const std::string &path = "sequence_insert_experiment_results.csv",
                  bool announce = true)
    {
        std::ofstream csv(path);
        if (!csv)
        {
            throw std::runtime_error("Cannot open CSV file for writing: " + path);
        }

        csv << "distribution,round,inserted_keys,total_keys,train_ms,insert_ms,avg_insert_ns,avg_search_ns,found,queried\n";
        csv << std::fixed << std::setprecision(2);
        for (const auto &row : rows)
        {
            csv << row.distribution << ','
                << row.round << ','
                << row.inserted_keys << ','
                << row.total_keys << ',';
            if (row.train_ms)
            {
                csv << *row.train_ms;
            }
            csv << ',';
            if (row.insert_ms)
            {
                csv << *row.insert_ms;
            }
            csv << ',';
            if (row.avg_insert_ns)
            {
                csv << *row.avg_insert_ns;
            }
            csv << ','
                << row.avg_search_ns << ','
                << row.found << ','
                << row.queried << '\n';
        }

        if (!csv)
        {
            throw std::runtime_error("Failed while writing CSV file: " + path);
        }

        if (announce)
        {
            std::cout << "\nCSV saved: " << path << '\n';
        }
    }

    InsertResult insert_values(RMITree &tree,
                               key_type &max_key,
                               std::size_t &max_index,
                               Distribution dist_type,
                               std::uint32_t seed,
                               std::size_t count)
    {
        if (max_key == std::numeric_limits<key_type>::max())
        {
            throw std::overflow_error("max_key already reached key_type::max().");
        }

        const auto new_keys = generate_data(count, dist_type, seed, max_key + 1);

        InsertResult result;
        result.inserted_values.reserve(new_keys.size());
        for (const key_type key : new_keys)
        {
            result.inserted_values.emplace_back(key, static_cast<position_type>(max_index++));
        }
        max_key = new_keys.back();

        const auto start = std::chrono::steady_clock::now();
        for (const auto &[key, pos] : result.inserted_values)
        {
            tree.insert(key, pos);
        }
        const auto end = std::chrono::steady_clock::now();

        const double elapsed_ns =
            std::chrono::duration<double, std::nano>(end - start).count();
        result.insert_ms = elapsed_ns / 1'000'000.0;
        result.average_insert_time_ns =
            elapsed_ns / static_cast<double>(new_keys.size());
        return result;
    }

    bool run_experiment(Distribution dist_type,
                        std::uint32_t seed,
                        std::vector<RoundRecord> &csv_rows)
    {
        const std::string name = distribution_name(dist_type);
        std::cout << "\n=== Sequence Insert Experiment: " << name << " ===\n";

        torch::manual_seed(seed);
        auto tree = make_rmi();

        auto all_keys = generate_data(base_key_count, dist_type, seed);
        all_keys.reserve(all_keys.size() + inserted_key_count * insert_rounds);

        const auto train_start = std::chrono::steady_clock::now();
        tree.train(all_keys);
        const auto train_end = std::chrono::steady_clock::now();
        const double train_ms =
            std::chrono::duration<double, std::milli>(train_end - train_start).count();

        std::cout << std::fixed << std::setprecision(2)
                  << "Initial training (" << all_keys.size() << " keys): "
                  << train_ms << " ms\n";

        key_type max_key = all_keys.back();
        std::size_t max_idx = all_keys.size();
        std::size_t found_count = 0;

        const double baseline_ns =
            benchmark_searches(tree, all_keys, lookup_count, found_count, seed + 100U);
        std::cout << "[baseline] keys=" << all_keys.size()
                  << " | avg_search=" << baseline_ns << " ns"
                  << " | found=" << found_count << '/' << lookup_count << '\n';

        csv_rows.push_back({name, 0, 0, all_keys.size(),
                            train_ms, std::nullopt, std::nullopt,
                            baseline_ns, found_count, lookup_count});
        save_csv(csv_rows, "sequence_insert_experiment_results.csv", false);

        if (found_count != lookup_count)
        {
            std::cerr << "Baseline search missed keys for " << name << '\n';
            return false;
        }

        for (std::size_t i = 0; i < insert_rounds; ++i)
        {
            const std::string stage = name + " round " + std::to_string(i + 1);
            const auto batch = insert_values(
                tree, max_key, max_idx, dist_type,
                seed + static_cast<std::uint32_t>(i + 1), inserted_key_count);

            if (!verify_present(tree, batch.inserted_values, stage))
            {
                return false;
            }

            for (const auto &[key, pos] : batch.inserted_values)
            {
                all_keys.push_back(key);
            }

            const double search_ns = benchmark_searches(
                tree, all_keys, lookup_count, found_count,
                seed + 101U + static_cast<std::uint32_t>(i));

            std::cout << "[round " << (i + 1) << "] inserted=" << batch.inserted_values.size()
                      << " | total_keys=" << all_keys.size()
                      << " | avg_insert=" << batch.average_insert_time_ns << " ns/key"
                      << " | avg_search=" << search_ns << " ns"
                      << " | found=" << found_count << '/' << lookup_count << '\n';

            csv_rows.push_back({name, i + 1, batch.inserted_values.size(), all_keys.size(),
                                std::nullopt, batch.insert_ms, batch.average_insert_time_ns,
                                search_ns, found_count, lookup_count});
            save_csv(csv_rows, "sequence_insert_experiment_results.csv", false);

            if (found_count != lookup_count)
            {
                std::cerr << "Search benchmark missed keys in " << stage << '\n';
                return false;
            }
        }

        return true;
    }

} // namespace

int main()
{
    try
    {
        std::vector<RoundRecord> csv_rows;
        csv_rows.reserve(3 * (insert_rounds + 1));

        bool ok = true;
        ok &= run_experiment(Distribution::Uniform, base_seed + 1000, csv_rows);
        ok &= run_experiment(Distribution::Normal, base_seed + 2000, csv_rows);
        ok &= run_experiment(Distribution::Lognormal, base_seed + 3000, csv_rows);
        //ok &= run_experiment(Distribution::Exponential, base_seed + 4000, csv_rows);

        save_csv(csv_rows);

        if (!ok)
        {
            std::cerr << "\nOne or more sequence insert experiments failed.\n";
            return 1;
        }

        std::cout << "\nAll sequence insert experiments passed.\n";
        return 0;
    }
    catch (const std::exception &error)
    {
        std::cerr << "Sequence insert experiment failed: " << error.what() << '\n';
        return 1;
    }
}