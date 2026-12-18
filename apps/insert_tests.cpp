#include "rmi/RMIBuilder.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace
{
constexpr std::size_t base_key_count = 10'000;
constexpr std::size_t inserted_key_count = base_key_count;
constexpr std::size_t buffered_probe_count = 1'000;
constexpr std::size_t updated_key_count = 500;
constexpr std::size_t removed_key_count = 500;
constexpr auto scheduler_timeout = std::chrono::seconds(10);

struct ExperimentResult
{
    std::string status = "running";
    std::size_t base_keys = base_key_count;
    std::size_t inserted_keys = inserted_key_count;
    std::size_t updated_keys = updated_key_count;
    std::size_t removed_keys = removed_key_count;
    std::size_t buffered_probe = buffered_probe_count;
    std::optional<double> insert_duration_ms;
    std::optional<double> scheduler_flush_wait_ms;
    std::size_t verified_post_flush_states = 0;
};

void save_csv(const ExperimentResult &result,
              const std::string &path = "insert_experiment_results.csv")
{
    std::ofstream csv(path);
    if (!csv)
    {
        throw std::runtime_error("Cannot open CSV file for writing: " + path);
    }

    csv << "status,base_keys,inserted_keys,updated_keys,removed_keys,"
           "buffered_probe_count,insert_duration_ms,scheduler_flush_wait_ms,"
           "verified_post_flush_states\n";
    csv << std::fixed << std::setprecision(2)
        << result.status << ','
        << result.base_keys << ','
        << result.inserted_keys << ','
        << result.updated_keys << ','
        << result.removed_keys << ','
        << result.buffered_probe << ',';
    if (result.insert_duration_ms)
    {
        csv << *result.insert_duration_ms;
    }
    csv << ',';
    if (result.scheduler_flush_wait_ms)
    {
        csv << *result.scheduler_flush_wait_ms;
    }
    csv << ','
        << result.verified_post_flush_states << '\n';

    if (!csv)
    {
        throw std::runtime_error("Failed while writing CSV file: " + path);
    }

    std::cout << "CSV saved: " << path << '\n';
}

RMITree make_tree()
{
    RMITreeBuilder builder;
    builder.set_layer_sizes({1})
        .set_leaf_count(1)
        .set_model_factory([](std::size_t) -> std::unique_ptr<Model>
                           { return std::make_unique<LinearRegressionModel>(); })
        .set_buffer_factory([]() -> std::unique_ptr<Buffer>
                            { return std::make_unique<BPTreeBuffer>(); });

    return std::move(builder).build();
}

bool verify_positions(RMITree &tree, const std::vector<key_type> &keys,
                      position_type first_position)
{
    for (std::size_t i = 0; i < keys.size(); ++i)
    {
        const auto result = tree.search(keys[i]);
        if (std::find(result.begin(), result.end(), first_position + i) == result.end())
        {
            std::cerr << "Lookup mismatch for key " << keys[i] << ": expected position "
                      << first_position + i << '\n';
            return false;
        }
    }
    return true;
}

bool verify_removed(RMITree &tree, const std::vector<key_type> &keys)
{
    for (const auto key : keys)
    {
        if (!tree.search(key).empty())
        {
            std::cerr << "Removed key " << key << " is still searchable.\n";
            return false;
        }
    }
    return true;
}

bool verify_updated(RMITree &tree, const std::vector<key_type> &keys,
                    position_type first_position)
{
    for (std::size_t i = 0; i < keys.size(); ++i)
    {
        const auto result = tree.search(keys[i]);
        const auto expected_position = first_position + i;
        if (std::find(result.begin(), result.end(), expected_position) == result.end())
        {
            std::cerr << "Updated key " << keys[i] << ": expected position "
                      << expected_position << '\n';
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
        ExperimentResult csv_result;

        std::vector<key_type> base_keys;
        base_keys.reserve(base_key_count);
        for (std::size_t i = 0; i < base_key_count; ++i)
        {
            base_keys.push_back(static_cast<key_type>(i * 2));
        }

        auto tree = make_tree();
        tree.train(base_keys);

        std::vector<key_type> inserted_keys;
        inserted_keys.reserve(inserted_key_count);
        for (std::size_t i = 0; i < inserted_key_count; ++i)
        {
            const auto key = static_cast<key_type>((base_key_count + i) * 2);
            inserted_keys.push_back(key);
        }

        auto &leaf = tree.get_leaves().front();
        const auto insert_start = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < buffered_probe_count; ++i)
        {
            const auto key = inserted_keys[i];
            tree.insert(key, base_key_count + i);
        }

        const std::vector<key_type> buffered_probe_keys(
            inserted_keys.begin(), inserted_keys.begin() + buffered_probe_count);
        if (leaf.get_buffer_size() != buffered_probe_count ||
            !verify_positions(tree, buffered_probe_keys, base_key_count))
        {
            std::cerr << "Buffered inserts were not searchable before scheduler flush.\n";
            csv_result.status = "failed_buffered_probe";
            save_csv(csv_result);
            return 1;
        }

        std::vector<key_type> updated_keys;
        updated_keys.reserve(updated_key_count);
        for (std::size_t i = 0; i < updated_key_count; ++i)
        {
            updated_keys.push_back(base_keys[i]);
            tree.insert(base_keys[i], base_key_count + inserted_key_count + i);
        }

        std::vector<key_type> removed_keys;
        removed_keys.reserve(removed_key_count);
        for (std::size_t i = 0; i < removed_key_count; ++i)
        {
            const auto key = base_keys[updated_key_count + i];
            removed_keys.push_back(key);
            tree.remove(key, updated_key_count + i);
        }

        for (std::size_t i = buffered_probe_count; i < inserted_key_count; ++i)
        {
            tree.insert(inserted_keys[i], base_key_count + i);
        }
        const auto insert_end = std::chrono::steady_clock::now();
        const double insert_time =
            std::chrono::duration<double, std::milli>(insert_end - insert_start).count();
        csv_result.insert_duration_ms = insert_time;

        if (!verify_positions(tree, inserted_keys, base_key_count) ||
            !verify_updated(tree, updated_keys, base_key_count + inserted_key_count) ||
            !verify_removed(tree, removed_keys))
        {
            std::cerr << "Buffered insert, update, or remove verification failed.\n";
            csv_result.status = "failed_pre_flush_verify";
            save_csv(csv_result);
            return 1;
        }

        const auto scheduler_start = std::chrono::steady_clock::now();
        while (leaf.get_buffer_size() != 0 &&
               std::chrono::steady_clock::now() - scheduler_start < scheduler_timeout)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        const auto scheduler_end = std::chrono::steady_clock::now();
        const double scheduler_time =
            std::chrono::duration<double, std::milli>(scheduler_end - scheduler_start).count();
        csv_result.scheduler_flush_wait_ms = scheduler_time;

        if (leaf.get_buffer_size() != 0)
        {
            std::cerr << "Scheduler did not flush the insert buffer within "
                      << scheduler_timeout.count() << " seconds.\n";
            csv_result.status = "failed_scheduler_timeout";
            save_csv(csv_result);
            return 1;
        }

        std::vector<key_type> unchanged_keys;
        unchanged_keys.reserve(base_key_count - updated_key_count - removed_key_count);
        unchanged_keys.insert(unchanged_keys.end(),
                              base_keys.begin() + updated_key_count + removed_key_count,
                              base_keys.end());
        if (!verify_positions(tree, unchanged_keys,
                              updated_key_count + removed_key_count) ||
            !verify_positions(tree, inserted_keys, base_key_count) ||
            !verify_updated(tree, updated_keys, base_key_count + inserted_key_count) ||
            !verify_removed(tree, removed_keys))
        {
            csv_result.status = "failed_post_flush_verify";
            save_csv(csv_result);
            return 1;
        }

        csv_result.status = "passed";
        csv_result.verified_post_flush_states = base_key_count + inserted_key_count;
        save_csv(csv_result);

        std::cout << "Insert experiment passed\n"
                  << "  Base keys: " << base_key_count << '\n'
                  << "  Inserted keys: " << inserted_key_count << '\n'
                  << "  Updated keys: " << updated_key_count << '\n'
                  << "  Removed keys: " << removed_key_count << '\n'
                  << "  Insert duration: " << insert_time << " ms\n"
                  << "  Scheduler flush wait: " << scheduler_time << " ms\n"
                  << "  Verified post-flush key states: "
                  << csv_result.verified_post_flush_states << '\n';
        return 0;
    }
    catch (const std::exception &error)
    {
        std::cerr << "Insert experiment failed: " << error.what() << '\n';
        return 1;
    }
}