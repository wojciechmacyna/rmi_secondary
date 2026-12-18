#ifndef RMI_STRUCTURE_CONFIG_HPP
#define RMI_STRUCTURE_CONFIG_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace rmi_experiments
{

    enum class DistributionKind : std::uint8_t
    {
        Uniform,
        Normal,
        Lognormal,
        Exponential
    };

    enum class ModelKind : std::uint8_t
    {
        LinearRegression,
        DecisionTree,
        LinearSpline,
        CubicSpline,
        NeuralNetwork
    };

    struct DecisionTreeParams
    {
        std::vector<std::size_t> max_depths{3, 5};
        std::size_t min_leaf_size = 10;
        double min_gain_split = 1e-7;
    };

    struct NeuralNetworkParams
    {
        std::vector<std::size_t> num_points{32, 100, 256};
        std::size_t batch_size = 32;
        std::size_t epochs = 4;
        float learning_rate = 0.001F;
    };

    struct DistributionParams
    {
        double uniform_max_key_factor = 5.0;
        double normal_mean_factor = 0.5;
        double normal_stddev_factor = 1.0 / 6.0;
        double lognormal_mean = 10.0;
        double lognormal_stddev = 1.5;
        double exponential_rate = 1.0;
        double exponential_scale = 500'000.0;
    };

    struct ExperimentConfig
    {
        std::size_t training_key_count = 100'000;
        std::size_t query_count = 100'000;
        std::size_t repetitions = 3;
        std::uint32_t seed = 42;

        // Counts include leaves: 2 = root + leaves, 3 = root + middle + leaves.
        std::vector<std::size_t> layer_counts{2, 3};
        std::vector<std::size_t> middle_layer_sizes{4, 16, 32, 64};
        std::vector<std::size_t> leaf_counts{64, 256, 512, 1024};

        std::vector<ModelKind> model_families{
            ModelKind::LinearRegression,
            ModelKind::DecisionTree,
            ModelKind::LinearSpline,
            ModelKind::CubicSpline,
            ModelKind::NeuralNetwork,
        };

        std::vector<DistributionKind> distributions{
            DistributionKind::Uniform,
            DistributionKind::Normal,
            DistributionKind::Lognormal,
            DistributionKind::Exponential,
        };

        std::vector<std::size_t> spline_counts{16, 64, 256};
        DecisionTreeParams decision_tree{};
        NeuralNetworkParams neural_network{};
        DistributionParams distribution_params{};

        std::string csv_path = "rmi_structure_results.csv";
    };

    void run_structure_experiments(const ExperimentConfig &config = {});

} // namespace rmi_experiments

#endif // RMI_STRUCTURE_CONFIG_HPP