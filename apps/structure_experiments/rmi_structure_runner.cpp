#include "rmi_structure_config.hpp"

#include "rmi/RMIBuilder.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace rmi_experiments
{
    namespace
    {

        struct Query
        {
            key_type key;
            position_type expected_position;
        };

        struct ModelVariant
        {
            ModelKind kind;
            std::size_t parameter = 0;
            std::string label;
        };

        struct Measurements
        {
            double build_time_ms = 0.0;
            double search_time_ns = 0.0;
            std::size_t passed_queries = 0;
        };

        const char *distribution_name(DistributionKind kind)
        {
            switch (kind)
            {
            case DistributionKind::Uniform:
                return "uniform";
            case DistributionKind::Normal:
                return "normal";
            case DistributionKind::Lognormal:
                return "lognormal";
            case DistributionKind::Exponential:
                return "exponential_skew";
            }
            throw std::logic_error("Unknown distribution type.");
        }

        const char *model_name(ModelKind kind)
        {
            switch (kind)
            {
            case ModelKind::LinearRegression:
                return "linear_regression";
            case ModelKind::DecisionTree:
                return "decision_tree";
            case ModelKind::LinearSpline:
                return "linear_spline";
            case ModelKind::CubicSpline:
                return "cubic_spline";
            case ModelKind::NeuralNetwork:
                return "neural_network";
            }
            throw std::logic_error("Unknown model type.");
        }

        bool contains_zero(const std::vector<std::size_t> &values)
        {
            return std::any_of(values.begin(), values.end(),
                               [](std::size_t value)
                               { return value == 0; });
        }

        void validate_config(const ExperimentConfig &config)
        {
            if (config.training_key_count == 0 || config.query_count == 0 ||
                config.repetitions == 0 || config.layer_counts.empty() ||
                config.leaf_counts.empty() || config.model_families.empty() ||
                config.distributions.empty() || config.csv_path.empty())
            {
                throw std::invalid_argument(
                    "Keys, queries, repetitions, layers, leaves, models, "
                    "distributions, and CSV path must be non-empty/positive.");
            }

            if (contains_zero(config.leaf_counts))
            {
                throw std::invalid_argument("Leaf counts must be positive.");
            }

            bool tests_three_layers = false;
            for (const auto layer_count : config.layer_counts)
            {
                if (layer_count != 2 && layer_count != 3)
                {
                    throw std::invalid_argument(
                        "Only 2-layer and 3-layer structures are supported.");
                }
                if (layer_count == 3)
                {
                    tests_three_layers = true;
                }
            }

            if (tests_three_layers)
            {
                if (config.middle_layer_sizes.empty() ||
                    contains_zero(config.middle_layer_sizes))
                {
                    throw std::invalid_argument(
                        "Middle layer sizes must be non-empty and positive for 3-layer tests.");
                }
                const auto max_leaf =
                    *std::max_element(config.leaf_counts.begin(), config.leaf_counts.end());
                const auto min_middle =
                    *std::min_element(config.middle_layer_sizes.begin(),
                                      config.middle_layer_sizes.end());
                if (min_middle >= max_leaf)
                {
                    throw std::invalid_argument(
                        "At least one middle layer size must be smaller than a leaf count.");
                }
            }

            for (const auto kind : config.model_families)
            {
                switch (kind)
                {
                case ModelKind::LinearRegression:
                    break;
                case ModelKind::DecisionTree:
                    if (config.decision_tree.max_depths.empty() ||
                        contains_zero(config.decision_tree.max_depths) ||
                        config.decision_tree.min_leaf_size == 0 ||
                        !std::isfinite(config.decision_tree.min_gain_split) ||
                        config.decision_tree.min_gain_split < 0.0)
                    {
                        throw std::invalid_argument("Invalid decision tree parameters.");
                    }
                    break;
                case ModelKind::LinearSpline:
                case ModelKind::CubicSpline:
                    if (config.spline_counts.empty() || contains_zero(config.spline_counts))
                    {
                        throw std::invalid_argument("Spline counts must be non-empty and positive.");
                    }
                    break;
                case ModelKind::NeuralNetwork:
                    if (config.neural_network.num_points.empty() ||
                        contains_zero(config.neural_network.num_points) ||
                        config.neural_network.batch_size == 0 ||
                        config.neural_network.epochs == 0 ||
                        !std::isfinite(config.neural_network.learning_rate) ||
                        config.neural_network.learning_rate <= 0.0F)
                    {
                        throw std::invalid_argument("Invalid neural network parameters.");
                    }
                    break;
                }
            }

            const auto &dp = config.distribution_params;
            for (const auto dist : config.distributions)
            {
                switch (dist)
                {
                case DistributionKind::Uniform:
                    if (!std::isfinite(dp.uniform_max_key_factor) || dp.uniform_max_key_factor <= 0.0)
                    {
                        throw std::invalid_argument("Invalid uniform distribution parameters.");
                    }
                    break;
                case DistributionKind::Normal:
                    if (!std::isfinite(dp.normal_mean_factor) ||
                        !std::isfinite(dp.normal_stddev_factor) ||
                        dp.normal_stddev_factor <= 0.0)
                    {
                        throw std::invalid_argument("Invalid normal distribution parameters.");
                    }
                    break;
                case DistributionKind::Lognormal:
                    if (!std::isfinite(dp.lognormal_mean) ||
                        !std::isfinite(dp.lognormal_stddev) ||
                        dp.lognormal_stddev <= 0.0)
                    {
                        throw std::invalid_argument("Invalid lognormal distribution parameters.");
                    }
                    break;
                case DistributionKind::Exponential:
                    if (!std::isfinite(dp.exponential_rate) || dp.exponential_rate <= 0.0 ||
                        !std::isfinite(dp.exponential_scale) || dp.exponential_scale <= 0.0)
                    {
                        throw std::invalid_argument("Invalid exponential distribution parameters.");
                    }
                    break;
                }
            }
        }

        key_type bounded_key(double value)
        {
            if (std::isnan(value))
            {
                throw std::runtime_error("Dataset generation produced a NaN key.");
            }
            constexpr auto min_key = std::numeric_limits<key_type>::min();
            constexpr auto max_key = std::numeric_limits<key_type>::max();
            if (value <= static_cast<double>(min_key))
            {
                return min_key;
            }
            if (value >= static_cast<double>(max_key))
            {
                return max_key;
            }
            return static_cast<key_type>(value);
        }

        std::vector<key_type> generate_dataset(const ExperimentConfig &config,
                                               DistributionKind distribution,
                                               std::uint32_t seed)
        {
            const auto &dp = config.distribution_params;
            std::mt19937 generator(seed);
            std::vector<key_type> keys;
            keys.reserve(config.training_key_count);

            switch (distribution)
            {
            case DistributionKind::Uniform:
            {
                const double maximum =
                    static_cast<double>(config.training_key_count) * dp.uniform_max_key_factor;
                std::uniform_int_distribution<key_type> sample(0, bounded_key(maximum));
                for (std::size_t i = 0; i < config.training_key_count; ++i)
                {
                    keys.push_back(sample(generator));
                }
                break;
            }
            case DistributionKind::Normal:
            {
                const double count = static_cast<double>(config.training_key_count);
                std::normal_distribution<double> sample(
                    count * dp.normal_mean_factor,
                    count * dp.normal_stddev_factor);
                for (std::size_t i = 0; i < config.training_key_count; ++i)
                {
                    double value = sample(generator);
                    while (value <= 0.0)
                    {
                        value = sample(generator);
                    }
                    keys.push_back(bounded_key(value));
                }
                break;
            }
            case DistributionKind::Lognormal:
            {
                std::lognormal_distribution<double> sample(
                    dp.lognormal_mean, dp.lognormal_stddev);
                for (std::size_t i = 0; i < config.training_key_count; ++i)
                {
                    keys.push_back(bounded_key(sample(generator)));
                }
                break;
            }
            case DistributionKind::Exponential:
            {
                std::exponential_distribution<double> sample(dp.exponential_rate);
                for (std::size_t i = 0; i < config.training_key_count; ++i)
                {
                    keys.push_back(bounded_key(sample(generator) * dp.exponential_scale));
                }
                break;
            }
            }

            std::sort(keys.begin(), keys.end());
            if (keys.empty())
            {
                throw std::runtime_error("Dataset generation produced no keys.");
            }
            return keys;
        }

        std::vector<Query> make_queries(const std::vector<key_type> &keys,
                                        std::size_t query_count,
                                        std::uint32_t seed)
        {
            std::mt19937 generator(seed);
            std::uniform_int_distribution<std::size_t> sample(0, keys.size() - 1);
            std::vector<Query> queries;
            queries.reserve(query_count);
            for (std::size_t i = 0; i < query_count; ++i)
            {
                const std::size_t index = sample(generator);
                queries.push_back({keys[index], static_cast<position_type>(index)});
            }
            return queries;
        }

        std::vector<ModelVariant> model_variants(ModelKind kind,
                                                 const ExperimentConfig &config)
        {
            std::vector<ModelVariant> variants;
            switch (kind)
            {
            case ModelKind::LinearRegression:
                variants.push_back({kind, 0, "default"});
                break;
            case ModelKind::DecisionTree:
                for (const auto depth : config.decision_tree.max_depths)
                {
                    variants.push_back({kind, depth, "max_depth=" + std::to_string(depth)});
                }
                break;
            case ModelKind::LinearSpline:
                for (const auto count : config.spline_counts)
                {
                    variants.push_back({kind, count, "num_lines=" + std::to_string(count)});
                }
                break;
            case ModelKind::CubicSpline:
                for (const auto count : config.spline_counts)
                {
                    variants.push_back({kind, count, "num_splines=" + std::to_string(count)});
                }
                break;
            case ModelKind::NeuralNetwork:
                for (const auto count : config.neural_network.num_points)
                {
                    variants.push_back({kind, count, "num_points=" + std::to_string(count)});
                }
                break;
            }
            return variants;
        }

        std::unique_ptr<Model> make_model(const ModelVariant &variant,
                                          const ExperimentConfig &config)
        {
            switch (variant.kind)
            {
            case ModelKind::LinearRegression:
                return std::make_unique<LinearRegressionModel>();
            case ModelKind::DecisionTree:
                return std::make_unique<DecisionTreeModel>(
                    config.decision_tree.min_leaf_size,
                    config.decision_tree.min_gain_split,
                    variant.parameter);
            case ModelKind::LinearSpline:
                return std::make_unique<LinearSplineModel>(variant.parameter);
            case ModelKind::CubicSpline:
                return std::make_unique<CubicSplineModel>(variant.parameter);
            case ModelKind::NeuralNetwork:
                return std::make_unique<NNModel>(
                    config.neural_network.batch_size,
                    config.neural_network.epochs,
                    config.neural_network.learning_rate,
                    variant.parameter);
            }
            throw std::logic_error("Unknown model type.");
        }

        std::string format_layer_sizes(const std::vector<std::size_t> &layer_sizes)
        {
            std::ostringstream out;
            for (std::size_t i = 0; i < layer_sizes.size(); ++i)
            {
                if (i != 0)
                {
                    out << '-';
                }
                out << layer_sizes[i];
            }
            return out.str();
        }

        std::string format_models(const std::vector<ModelKind> &model_types)
        {
            std::ostringstream out;
            for (std::size_t i = 0; i < model_types.size(); ++i)
            {
                if (i != 0)
                {
                    out << '|';
                }
                out << model_name(model_types[i]);
            }
            return out.str();
        }

        std::string format_parameters(const std::vector<ModelVariant> &variants)
        {
            std::ostringstream out;
            for (std::size_t i = 0; i < variants.size(); ++i)
            {
                if (i != 0)
                {
                    out << '|';
                }
                out << variants[i].label;
            }
            return out.str();
        }

        Measurements run_single_repetition(const ExperimentConfig &config,
                                           const std::vector<key_type> &keys,
                                           const std::vector<Query> &queries,
                                           const std::vector<std::size_t> &layer_sizes,
                                           std::size_t leaf_count,
                                           const std::vector<ModelVariant> &variants,
                                           std::size_t repetition)
        {
            torch::manual_seed(config.seed + 10'000U + static_cast<std::uint32_t>(repetition));

            RMITreeBuilder builder;
            builder.set_layer_sizes(layer_sizes)
                .set_leaf_count(leaf_count)
                .set_model_factory(
                    [&variants, &config](std::size_t layer_index)
                    {
                        if (layer_index >= variants.size())
                        {
                            throw std::logic_error("No model configured for RMI layer.");
                        }
                        return make_model(variants[layer_index], config);
                    })
                .set_buffer_factory(
                    []() -> std::unique_ptr<Buffer>
                    {
                        return std::make_unique<BPTreeBuffer>();
                    });

            auto tree = std::move(builder).build();

            const auto build_start = std::chrono::steady_clock::now();
            tree.train(keys);
            const auto build_end = std::chrono::steady_clock::now();

            Measurements result;
            result.build_time_ms =
                std::chrono::duration<double, std::milli>(build_end - build_start).count();

            std::size_t query_errors = 0;
            std::string first_error;

            const auto search_start = std::chrono::steady_clock::now();
            for (const auto &query : queries)
            {
                try
                {
                    const auto found = tree.search(query.key);
                    if (std::find(found.begin(), found.end(), query.expected_position) != found.end())
                    {
                        ++result.passed_queries;
                    }
                }
                catch (const std::exception &error)
                {
                    ++query_errors;
                    if (first_error.empty())
                    {
                        first_error = error.what();
                    }
                }
            }
            const auto search_end = std::chrono::steady_clock::now();

            result.search_time_ns =
                std::chrono::duration<double, std::nano>(search_end - search_start).count() /
                static_cast<double>(queries.size());

            if (query_errors != 0)
            {
                std::cerr << "Query exceptions (" << query_errors
                          << ", first: " << first_error << ") for sizes="
                          << format_layer_sizes(layer_sizes) << "-leaves-" << leaf_count
                          << " params=" << format_parameters(variants) << '\n';
            }
            return result;
        }

        void run_parameter_combinations(const ExperimentConfig &config,
                                        const std::vector<key_type> &keys,
                                        const std::vector<std::vector<Query>> &queries_by_rep,
                                        DistributionKind distribution,
                                        const std::vector<std::size_t> &layer_sizes,
                                        std::size_t leaf_count,
                                        const std::vector<ModelKind> &model_types,
                                        std::size_t layer_index,
                                        const std::vector<std::vector<ModelVariant>> &choices,
                                        std::vector<ModelVariant> &variants,
                                        std::ofstream &csv)
        {
            if (layer_index < choices.size())
            {
                for (const auto &variant : choices[layer_index])
                {
                    variants.push_back(variant);
                    run_parameter_combinations(
                        config, keys, queries_by_rep, distribution, layer_sizes,
                        leaf_count, model_types, layer_index + 1, choices, variants, csv);
                    variants.pop_back();
                }
                return;
            }

            const auto dist_label = distribution_name(distribution);
            const auto sizes_label = format_layer_sizes(layer_sizes);
            const auto models_label = format_models(model_types);
            const auto params_label = format_parameters(variants);

            Measurements totals;
            try
            {
                for (std::size_t rep = 0; rep < config.repetitions; ++rep)
                {
                    const auto current = run_single_repetition(
                        config, keys, queries_by_rep[rep], layer_sizes,
                        leaf_count, variants, rep);
                    totals.build_time_ms += current.build_time_ms;
                    totals.search_time_ns += current.search_time_ns;
                    totals.passed_queries += current.passed_queries;
                }
            }
            catch (const std::exception &error)
            {
                std::cerr << "Build/train failed for " << dist_label << " / "
                          << models_label << " / " << sizes_label << "-leaves-"
                          << leaf_count << " / " << params_label << ": "
                          << error.what() << '\n';
                return;
            }

            const std::size_t total_queries = config.query_count * config.repetitions;
            const double reps = static_cast<double>(config.repetitions);

            csv << dist_label << ','
                << (layer_sizes.size() + 1) << ','
                << sizes_label << ','
                << leaf_count << ','
                << models_label << ','
                << params_label << ','
                << config.repetitions << ','
                << std::fixed << std::setprecision(4)
                << (totals.build_time_ms / reps) << ','
                << (totals.search_time_ns / reps) << ','
                << totals.passed_queries << ','
                << total_queries << '\n';
            csv.flush();
            if (!csv)
            {
                throw std::runtime_error("Failed while writing experiment results.");
            }

            if (totals.passed_queries != total_queries)
            {
                std::cerr << "WARNING: missed " << (total_queries - totals.passed_queries)
                          << '/' << total_queries << " queries for " << dist_label
                          << " / " << models_label << " / " << params_label << '\n';
            }

            std::cout << "Finished " << dist_label << " / " << models_label
                      << " / " << sizes_label << "-leaves-" << leaf_count
                      << " / " << params_label << '\n';
        }

        void run_model_combinations(const ExperimentConfig &config,
                                    const std::vector<key_type> &keys,
                                    const std::vector<std::vector<Query>> &queries_by_rep,
                                    DistributionKind distribution,
                                    const std::vector<std::size_t> &layer_sizes,
                                    std::size_t leaf_count,
                                    std::vector<ModelKind> &model_types,
                                    std::ofstream &csv)
        {
            const std::size_t total_layers = layer_sizes.size() + 1;
            if (model_types.size() < total_layers)
            {
                for (const auto kind : config.model_families)
                {
                    model_types.push_back(kind);
                    run_model_combinations(config, keys, queries_by_rep, distribution,
                                           layer_sizes, leaf_count, model_types, csv);
                    model_types.pop_back();
                }
                return;
            }

            std::vector<std::vector<ModelVariant>> choices;
            choices.reserve(model_types.size());
            for (const auto kind : model_types)
            {
                choices.push_back(model_variants(kind, config));
            }

            std::vector<ModelVariant> variants;
            variants.reserve(choices.size());
            run_parameter_combinations(config, keys, queries_by_rep, distribution,
                                       layer_sizes, leaf_count, model_types, 0,
                                       choices, variants, csv);
        }

    } // namespace

    void run_structure_experiments(const ExperimentConfig &config)
    {
        validate_config(config);

        std::ofstream csv(config.csv_path);
        if (!csv)
        {
            throw std::runtime_error("Could not open CSV output file: " + config.csv_path);
        }
        csv << "distribution,layers,layer_sizes,leaf_count,models,parameters,"
               "repetitions,average_build_time_ms,average_search_time_ns,"
               "passed_queries,total_queries\n";

        for (std::size_t dist_idx = 0; dist_idx < config.distributions.size(); ++dist_idx)
        {
            const auto distribution = config.distributions[dist_idx];
            const auto keys = generate_dataset(
                config, distribution, config.seed + static_cast<std::uint32_t>(dist_idx));

            std::cout << "Dataset " << distribution_name(distribution) << ": "
                      << keys.size() << " unique training keys\n";

            std::vector<std::vector<Query>> queries_by_rep;
            queries_by_rep.reserve(config.repetitions);
            for (std::size_t rep = 0; rep < config.repetitions; ++rep)
            {
                const auto query_seed =
                    config.seed + 20'000U +
                    static_cast<std::uint32_t>(dist_idx * config.repetitions + rep);
                queries_by_rep.push_back(make_queries(keys, config.query_count, query_seed));
            }

            for (const auto layer_count : config.layer_counts)
            {
                if (layer_count == 2)
                {
                    const std::vector<std::size_t> layer_sizes{1};
                    for (const auto leaf_count : config.leaf_counts)
                    {
                        std::vector<ModelKind> model_types;
                        run_model_combinations(config, keys, queries_by_rep, distribution,
                                               layer_sizes, leaf_count, model_types, csv);
                    }
                }
                else
                {
                    for (const auto middle_size : config.middle_layer_sizes)
                    {
                        for (const auto leaf_count : config.leaf_counts)
                        {
                            if (middle_size >= leaf_count)
                            {
                                continue;
                            }
                            const std::vector<std::size_t> layer_sizes{1, middle_size};
                            std::vector<ModelKind> model_types;
                            run_model_combinations(config, keys, queries_by_rep, distribution,
                                                   layer_sizes, leaf_count, model_types, csv);
                        }
                    }
                }
            }
        }

        std::cout << "Results written to " << config.csv_path << '\n';
    }

} // namespace rmi_experiments

int main(int argc, char *argv[])
{
    try
    {
        rmi_experiments::ExperimentConfig config;
        if (argc > 1)
        {
            config.csv_path = argv[1];
        }
        rmi_experiments::run_structure_experiments(config);
        return 0;
    }
    catch (const std::exception &error)
    {
        std::cerr << "Experiment failed: " << error.what() << '\n';
        return 1;
    }
}