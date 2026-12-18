#ifndef MODEL_HPP
#define MODEL_HPP

#include <vector>
#include <memory>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <torch/torch.h>
#include <dlib/random_forest.h>
#include <dlib/svm.h>
#include <mlpack.hpp>
#include <cstddef>
#include "types.hpp"

using namespace dlib;

class Model
{
public:
    virtual ~Model() = default;

    virtual void train(const std::vector<std::pair<key_type, position_type>> &data) = 0;

    virtual position_type predict(key_type key) const = 0;
};

struct NetworkInterface : torch::nn::Module
{
    virtual torch::Tensor forward(torch::Tensor x) = 0;
};

struct DefaultMLP : NetworkInterface
{
    DefaultMLP()
    {
        fc1 = register_module("fc1", torch::nn::Linear(1, 64));
        fc2 = register_module("fc2", torch::nn::Linear(64, 64));
        fc3 = register_module("fc3", torch::nn::Linear(64, 1));
    }

    torch::Tensor forward(torch::Tensor x) override
    {
        x = torch::sigmoid(fc1->forward(x));
        x = torch::sigmoid(fc2->forward(x));
        return fc3->forward(x);
    }

    torch::nn::Linear fc1{nullptr}, fc2{nullptr}, fc3{nullptr};
};

class NNModel : public Model
{
public:
    NNModel(std::size_t kBatchSize = 32, std::size_t kNumEpochs = 4, float learningRate = 0.001, std::size_t numPoints = 100);

    void set_network(torch::nn::Sequential network);
    void set_default_network();
    void set_num_points(std::size_t num);

    void train(const std::vector<std::pair<key_type, position_type>> &data) override;
    position_type predict(key_type key) const override;

private:
    enum class Act: std::uint8_t
    {
        None,
        ReLU,
        Sigmoid,
        Tanh
    };
    struct Layer
    {
        std::size_t in, out;
        std::vector<float> w, b;
        Act act = Act::None;
    };

    static constexpr std::size_t kMaxWidth = 256;
    void extract_weights();

    torch::nn::Sequential net{nullptr};
    std::vector<Layer> layers_;

    std::size_t kBatchSize;
    std::size_t kNumEpochs;
    float learningRate;
    double f_min_, f_max_, t_min_, t_max_;
    double eps = std::numeric_limits<double>::epsilon();
    std::size_t numPoints;
    bool is_trained_ = false;
};

class DecisionTreeModel : public Model
{
public:
    DecisionTreeModel(size_t min_leaf_size = 10, double min_gain_split = 1e-7, size_t max_depth = 5)
        : min_leaf_size_(min_leaf_size), min_gain_split_(min_gain_split), max_depth_(max_depth)
    {
        tree = mlpack::DecisionTreeRegressor<>();
    }

    void train(const std::vector<std::pair<key_type, position_type>> &data) override;
    position_type predict(key_type key) const override;

private:
    mlpack::DecisionTreeRegressor<> tree;
    bool is_trained_ = false;
    size_t min_leaf_size_;
    double min_gain_split_;
    size_t max_depth_;
};

using sample_type_rf = dlib::dense_feature_extractor::sample_type;
class RandomForestModel : public Model
{
public:
    RandomForestModel(size_t num_trees = 10, size_t min_samples_per_leaf = 1)
        : num_trees(num_trees), min_samples_per_leaf(min_samples_per_leaf) {}

    void train(const std::vector<std::pair<key_type, position_type>> &data) override;
    position_type predict(key_type key) const override;

private:
    dlib::random_forest_regression_function<dlib::dense_feature_extractor> df_;
    bool is_trained_ = false;
    size_t num_trees;
    size_t min_samples_per_leaf;
};

class LinearSplineModel : public Model
{
public:
    LinearSplineModel(size_t num_lines = 100);
    void train(const std::vector<std::pair<key_type, position_type>> &data) override;
    position_type predict(key_type key) const override;

private:
    struct LineCoeffs
    {
        double a, b;
    };
    std::vector<LineCoeffs> lines_;
    size_t num_lines_;
    double min_key_ = 0.0;
    double step_ = 0.0;
    bool is_trained_ = false;
};

class CubicSplineModel : public Model
{
public:
    CubicSplineModel(size_t num_splines = 100);
    void train(const std::vector<std::pair<key_type, position_type>> &data) override;
    position_type predict(key_type key) const override;

private:
    double min_key_;
    double step_;

    struct CubicCoeffs
    {
        double a, b, c, d;
    };
    size_t num_splines_;
    bool is_trained_ = false;
    std::vector<CubicCoeffs> splines_;
};

class LinearRegressionModel : public Model
{
public:
    LinearRegressionModel() = default;
    void train(const std::vector<std::pair<key_type, position_type>> &data) override;
    position_type predict(key_type key) const override;

private:
    double slope_ = 0.0;
    double intercept_ = 0.0;
    bool is_trained_ = false;
};

#endif // MODEL_HPP