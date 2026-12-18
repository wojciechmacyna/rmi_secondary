#include "experiment_config.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <utility>

namespace experiments
{
    // Customize the default RMI model types for experiments here.
    RMITree make_rmi(bool use_scheduler, bool use_monotonic_models)
    {
        RMITreeBuilder builder;
        builder.set_layer_sizes({1, 100}) //change the layer sizes here to change the default RMI configuration for experiments
            .set_leaf_count(1000) //change the leaf count here to change the default RMI configuration for experiments
            .set_model_factory([](std::size_t layer_idx) -> std::unique_ptr<Model> //change the model types here to change the default RMI configuration for experiments
                               {
                                   if (layer_idx == 0)
                                       return std::make_unique<LinearRegressionModel>();
                                   if (layer_idx == 1)
                                       return std::make_unique<LinearSplineModel>();
                                   return std::make_unique<LinearRegressionModel>();
                               })
            .set_buffer_factory([]() -> std::unique_ptr<Buffer>
                                { return std::make_unique<BPTreeBuffer>(); })
            .use_scheduler(use_scheduler)
            .set_use_monotonic_models(use_monotonic_models);

#ifdef RMI_DISABLE_SCHEDULER
        builder.use_scheduler(false);
#endif
        return std::move(builder).build();
    }



    RMITree make_rmi(const RmiConfig &cfg)
    {
        RMITreeBuilder builder;
        builder.set_layer_sizes(cfg.layer_sizes)
            .set_leaf_count(cfg.leaf_count)
            .set_model_factory([](std::size_t layer_idx) -> std::unique_ptr<Model>
                               {
                                   if (layer_idx == 0)
                                       return std::make_unique<LinearRegressionModel>();
                                   if (layer_idx == 1)
                                       return std::make_unique<LinearSplineModel>();
                                   return std::make_unique<LinearRegressionModel>();
                               })
            .set_buffer_factory([]() -> std::unique_ptr<Buffer>
                                { return std::make_unique<BPTreeBuffer>(); });

#ifdef RMI_DISABLE_SCHEDULER
        builder.use_scheduler(false);
#endif
        return std::move(builder).build();
    }


    namespace
    {
        key_type add_nonnegative_offset(key_type base, double offset)
        {
            if (std::isnan(offset))
            {
                throw std::runtime_error("Dataset generation produced a NaN key.");
            }
            if (offset <= 0.0)
            {
                return base;
            }
            constexpr auto max_key = std::numeric_limits<key_type>::max();
            const key_type headroom = max_key - base;
            if (offset >= static_cast<double>(headroom))
            {
                return max_key;
            }
            return base + static_cast<key_type>(offset);
        }
    } // namespace

    std::string distribution_name(Distribution dist)
    {
        switch (dist)
        {
        case Distribution::Uniform:
            return "Uniform";
        case Distribution::Normal:
            return "Normal";
        case Distribution::Lognormal:
            return "Lognormal";
        case Distribution::Exponential:
            return "Exponential";
        }
        throw std::logic_error("Unknown distribution type.");
    }

    std::vector<key_type> generate_data(std::size_t count,
                                        Distribution dist,
                                        std::uint32_t seed,
                                        key_type min_value,
                                        const DistributionParams &params)
    {
        std::mt19937 gen(seed);
        std::vector<key_type> data;
        data.reserve(count);

        switch (dist)
        {
        case Distribution::Uniform:
        {
            const key_type span = add_nonnegative_offset(
                0, static_cast<double>(count) * params.uniform_span_multiplier);
            const key_type headroom = std::numeric_limits<key_type>::max() - min_value;
            std::uniform_int_distribution<key_type> d(0, std::min(span, headroom));
            for (std::size_t i = 0; i < count; ++i)
            {
                data.push_back(min_value + d(gen));
            }
            break;
        }
        case Distribution::Normal:
        {
            const double n = static_cast<double>(count);
            std::normal_distribution<double> d(
                n * params.normal_mean_factor, n / params.normal_stddev_divisor);
            for (std::size_t i = 0; i < count; ++i)
            {
                double sample = d(gen);
                while (sample <= 0.0)
                {
                    sample = d(gen);
                }
                data.push_back(add_nonnegative_offset(min_value, sample));
            }
            break;
        }
        case Distribution::Lognormal:
        {
            std::lognormal_distribution<double> d(params.lognormal_m, params.lognormal_s);
            for (std::size_t i = 0; i < count; ++i)
            {
                data.push_back(add_nonnegative_offset(min_value, d(gen)));
            }
            break;
        }
        case Distribution::Exponential:
        {
            std::exponential_distribution<double> d(1.0);
            for (std::size_t i = 0; i < count; ++i)
            {
                data.push_back(add_nonnegative_offset(min_value, d(gen) * params.exponential_scale));
            }
            break;
        }
        }

        std::sort(data.begin(), data.end());
        if (data.empty())
        {
            throw std::runtime_error("Dataset generation produced no keys.");
        }
        return data;
    }

    std::vector<key_type> generate_lookup_keys(const std::vector<key_type> &active_keys,
                                               std::size_t lookup_count,
                                               std::uint32_t seed)
    {
        if (lookup_count == 0)
        {
            return {};
        }

        std::mt19937 gen(seed);
        std::uniform_int_distribution<std::size_t> idx_dist(0, active_keys.size() - 1);

        std::vector<key_type> queries;
        queries.reserve(lookup_count);
        for (std::size_t i = 0; i < lookup_count; ++i)
        {
            queries.push_back(active_keys[idx_dist(gen)]);
        }
        return queries;
    }

    bool verify_present(RMITree &tree,
                        const std::vector<Entry> &expected,
                        const std::string &stage)
    {
        for (const auto &[key, expected_pos] : expected)
        {
            const auto result = tree.search(key);
            if (std::find(result.begin(), result.end(), expected_pos) == result.end())
            {
                std::cerr << "Correctness failure in " << stage
                          << " for key " << key
                          << ": expected position " << expected_pos << '\n';
                return false;
            }
        }
        return true;
    }

    double benchmark_searches(RMITree &tree,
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
            if (!tree.search(key).empty())
            {
                ++found_count;
            }
        }
        const auto end = std::chrono::steady_clock::now();

        return std::chrono::duration<double, std::nano>(end - start).count() /
               static_cast<double>(queries.size());
    }

} // namespace experiments