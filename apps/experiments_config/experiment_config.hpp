#pragma once

#include "rmi/RMIBuilder.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace experiments
{
#ifndef RMI_ABLATION_LAYER1
#define RMI_ABLATION_LAYER1 100
#endif
#ifndef RMI_ABLATION_LEAF_COUNT
#define RMI_ABLATION_LEAF_COUNT 1000
#endif

    struct RmiConfig
    {
        std::vector<std::size_t> layer_sizes{1, RMI_ABLATION_LAYER1};
        std::size_t leaf_count = RMI_ABLATION_LEAF_COUNT;
    };

    using Entry = std::pair<key_type, position_type>;

    inline constexpr std::uint32_t base_seed = 42;

    enum class Distribution
    {
        Uniform,
        Normal,
        Lognormal,
        Exponential,
    };

    struct DistributionParams
    {
        double uniform_span_multiplier = 5.0;
        double normal_mean_factor = 0.5;
        double normal_stddev_divisor = 6.0;
        double lognormal_m = 10.0;
        double lognormal_s = 1.5;
        double exponential_scale = 10'000'000.0;
    };

    std::string distribution_name(Distribution dist);

    std::vector<key_type> generate_data(std::size_t count,
                                        Distribution dist,
                                        std::uint32_t seed,
                                        key_type min_value = 0,
                                        const DistributionParams &params = {});

    std::vector<key_type> generate_lookup_keys(const std::vector<key_type> &active_keys,
                                               std::size_t lookup_count,
                                               std::uint32_t seed);

    RMITree make_rmi(const RmiConfig &cfg);
    RMITree make_rmi(bool use_scheduler=true, bool use_monotonic_models=false);

    bool verify_present(RMITree &tree,
                        const std::vector<Entry> &expected,
                        const std::string &stage);

    struct RmiAdapter
    {
        RMITree tree;

        explicit RmiAdapter(const RmiConfig &cfg = {}) : tree(make_rmi(cfg)) {}

        void build(const std::vector<key_type> &keys) { tree.train(keys); }
        void insert(key_type key, position_type pos) { tree.insert(key, pos); }
        std::vector<position_type> search(key_type key) { return tree.search(key); }

        bool matches(key_type key, position_type expected_pos)
        {
            const auto pos = tree.search(key);
            return std::find(pos.begin(), pos.end(), expected_pos) != pos.end();
        }
    };

    template <typename Map>
    struct MapAdapter
    {
        Map map;

        MapAdapter() : map(typename Map::key_compare{}) {}

        void build(const std::vector<key_type> &keys)
        {
            position_type pos = 0;
            for (const key_type key : keys)
            {
                map.insert(typename Map::value_type{key, pos++});
            }
        }

        void insert(key_type key, position_type pos)
        {
            map.insert(typename Map::value_type{key, pos});
        }

        std::vector<position_type> search(key_type key) const
        {
            std::vector<position_type> positions;
            const auto [first, last] = map.equal_range(key);
            for (auto it = first; it != last; ++it)
            {
                positions.push_back(it->second);
            }
            return positions;
        }

        bool matches(key_type key, position_type expected_pos) const
        {
            const auto [first, last] = map.equal_range(key);
            for (auto it = first; it != last; ++it)
            {
                if (it->second == expected_pos)
                {
                    return true;
                }
            }
            return false;
        }
    };

    template <typename Index>
    double benchmark_searches(Index &index,
                              const std::vector<key_type> &active_keys,
                              std::size_t lookup_count,
                              std::size_t &found_count,
                              std::uint32_t seed)
    {
        const auto queries = generate_lookup_keys(active_keys, lookup_count, seed);
        found_count = 0;
        if (queries.empty())
        {
            return 0.0;
        }

        const auto start = std::chrono::steady_clock::now();
        for (const key_type key : queries)
        {
            if (!index.search(key).empty())
            {
                ++found_count;
            }
        }
        const auto end = std::chrono::steady_clock::now();

        return std::chrono::duration<double, std::nano>(end - start).count() /
               static_cast<double>(queries.size());
    }

    double benchmark_searches(RMITree &tree,
                              const std::vector<key_type> &active_keys,
                              std::size_t lookup_count,
                              std::size_t &found_count,
                              std::uint32_t seed);

} // namespace experiments