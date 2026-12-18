#include "rmi/model.hpp"
#include <dlib/random_forest.h>
#include <torch/torch.h>
#include <array>
#include <cstdint>
#include <dlib/svm.h>

NNModel::NNModel(size_t kBatchSize, size_t kNumEpochs, float learningRate, size_t numPoints)
    : kBatchSize(kBatchSize), kNumEpochs(kNumEpochs), learningRate(learningRate), numPoints(numPoints)
{
    if (kBatchSize == 0 || kNumEpochs == 0 || numPoints == 0 ||
        !std::isfinite(learningRate) || learningRate <= 0.0F)
    {
        throw std::invalid_argument("Neural-network training parameters must be positive.");
    }
    set_default_network();
}

void NNModel::set_default_network()
{
    set_network(torch::nn::Sequential(
        torch::nn::Linear(1, 8),
        torch::nn::Sigmoid(),
        torch::nn::Linear(8, 8),
        torch::nn::Sigmoid(),
        torch::nn::Linear(8, 1)));
}

void NNModel::set_network(torch::nn::Sequential network)
{
    if (!network || network->is_empty())
    {
        throw std::invalid_argument("Neural network must not be empty.");
    }
    net = std::move(network);
    layers_.clear();
    is_trained_ = false;
}

void NNModel::extract_weights()
{
    torch::NoGradGuard no_grad;
    layers_.clear();

    for (const auto &child : net->children())
    {
        if (auto *lin = child->as<torch::nn::LinearImpl>())
        {
            auto w = lin->weight.detach().to(torch::kCPU, torch::kFloat32).contiguous();
            auto b = lin->bias.detach().to(torch::kCPU, torch::kFloat32).contiguous();

            Layer l;
            l.out = static_cast<size_t>(w.size(0));
            l.in = static_cast<size_t>(w.size(1));
            if (l.in > kMaxWidth || l.out > kMaxWidth)
                throw std::invalid_argument("Layer width exceeds kMaxWidth.");

            l.w.assign(w.data_ptr<float>(), w.data_ptr<float>() + w.numel());
            l.b.assign(b.data_ptr<float>(), b.data_ptr<float>() + b.numel());
            layers_.push_back(std::move(l));
        }
        else if (!layers_.empty() && child->as<torch::nn::ReLUImpl>())
            layers_.back().act = Act::ReLU;
        else if (!layers_.empty() && child->as<torch::nn::SigmoidImpl>())
            layers_.back().act = Act::Sigmoid;
        else if (!layers_.empty() && child->as<torch::nn::TanhImpl>())
            layers_.back().act = Act::Tanh;
        else
            throw std::invalid_argument("Unsupported layer in NNModel.");
    }
}

void NNModel::set_num_points(size_t num)
{
    if (num == 0)
    {
        throw std::invalid_argument("Number of training points must be positive.");
    }
    numPoints = num;
}

struct myDataset : torch::data::Dataset<myDataset>
{
    torch::Tensor features, targets;

    myDataset(torch::Tensor f, torch::Tensor t)
        : features(std::move(f)), targets(std::move(t)) {}

    torch::data::Example<> get(size_t index) override
    {
        return {features[index], targets[index]};
    }

    torch::optional<size_t> size() const override
    {
        return features.size(0);
    }
};

void NNModel::train(const std::vector<std::pair<key_type, position_type>> &data)
{
    if (data.empty())
    {
        throw std::invalid_argument("Neural-network training data must not be empty.");
    }
    if (!net)
    {
        throw std::logic_error("Neural network must be set before training.");
    }

    is_trained_ = false;
    long num_records = static_cast<long>(numPoints);

    f_min_ = static_cast<double>(data.front().first);
    f_max_ = static_cast<double>(data.back().first);
    double f_range = std::max(f_max_ - f_min_, static_cast<double>(eps));

    t_min_ = static_cast<float>(data.front().second);
    t_max_ = static_cast<float>(data.back().second);
    float t_range = std::max(t_max_ - t_min_, eps);

    auto feature_tensor = torch::empty({num_records, 1}, torch::kFloat32);
    auto target_tensor = torch::empty({num_records, 1}, torch::kFloat32);

    float *feature_ptr = feature_tensor.data_ptr<float>();
    float *target_ptr = target_tensor.data_ptr<float>();

    for (size_t i = 0; i < numPoints; ++i)
    {
        size_t idx = (i * data.size()) / numPoints;

        double norm_key = (static_cast<double>(data[idx].first) - f_min_) / f_range;
        float norm_pos = (static_cast<float>(data[idx].second) - t_min_) / t_range;

        feature_ptr[i] = static_cast<float>(norm_key);
        target_ptr[i] = norm_pos;
    }

    auto dataset = myDataset(feature_tensor, target_tensor)
                       .map(torch::data::transforms::Stack<>());

    auto data_loader = torch::data::make_data_loader(
        std::move(dataset),
        torch::data::DataLoaderOptions().batch_size(kBatchSize).workers(0));

    torch::optim::Adam optimizer(net->parameters(), /*lr=*/learningRate);
    net->train();

    for (size_t epoch = 1; epoch <= kNumEpochs; ++epoch)
    {
        size_t batch_index = 0;
        float epoch_loss = 0.0F;
        for (auto &batch : *data_loader)
        {
            optimizer.zero_grad();
            torch::Tensor prediction = net->forward(batch.data);
            torch::Tensor loss = torch::mse_loss(prediction, batch.target);
            loss.backward();
            optimizer.step();
            epoch_loss = loss.item<float>();
            ++batch_index;
        }
        // std::cout << "Epoch: " << epoch << " | Batches: " << batch_index
        //           << " | Loss: " << epoch_loss << '\n';
    }

    net->eval();
    extract_weights();
    is_trained_ = true;
}

position_type NNModel::predict(key_type key) const
{
    if (!is_trained_)
        throw std::logic_error("Neural network must be trained before prediction.");

    std::array<float, kMaxWidth> a{}, b{};
    float *in = a.data();
    float *out = b.data();

    double f_range = std::max(f_max_ - f_min_, eps);
    in[0] = static_cast<float>((static_cast<double>(key) - f_min_) / f_range);

    for (const auto &l : layers_)
    {
        for (size_t o = 0; o < l.out; ++o)
        {
            float acc = l.b[o];
            const float *row = l.w.data() + o * l.in;
            for (size_t i = 0; i < l.in; ++i)
                acc += row[i] * in[i];

            if (l.act == Act::ReLU)
                acc = std::max(0.0F, acc);
            else if (l.act == Act::Sigmoid)
                acc = 1.0F / (1.0F + std::exp(-acc));
            else if (l.act == Act::Tanh)
                acc = std::tanh(acc);

            out[o] = acc;
        }
        std::swap(in, out);
    }

    double raw_pos = static_cast<double>(in[0]) * (t_max_ - t_min_) + t_min_;
    return static_cast<position_type>(std::max(0.0, raw_pos));
}

void LinearRegressionModel::train(const std::vector<std::pair<key_type, position_type>> &data)
{
    if (data.empty()) throw std::invalid_argument("Linear regression training data must not be empty.");
    double sum_x = 0.0, sum_y = 0.0, sum_xy = 0.0, sum_x2 = 0.0;
    size_t n = data.size();

    for (const auto &pair : data)
    {
        double x = static_cast<double>(pair.first);
        double y = static_cast<double>(pair.second);
        sum_x += x;
        sum_y += y;
        sum_xy += x * y;
        sum_x2 += x * x;
    }

    double denominator = (n * sum_x2 - sum_x * sum_x);

    if (std::abs(denominator) < 1e-9)
    {
        slope_ = 0.0;
        intercept_ = sum_y / n; // Fallback to the average y-value
    }
    else
    {
        slope_ = (n * sum_xy - sum_x * sum_y) / denominator;
        intercept_ = (sum_y - slope_ * sum_x) / n;
    }
    is_trained_ = true;
}

position_type LinearRegressionModel::predict(key_type key) const
{
    if (!is_trained_) throw std::logic_error("Linear regression must be trained before prediction.");
    double predicted_value = slope_ * static_cast<double>(key) + intercept_;
    return static_cast<position_type>(std::max(0.0, predicted_value));
}

void DecisionTreeModel::train(const std::vector<std::pair<key_type, position_type>> &data)
{
    if (data.empty()) throw std::invalid_argument("Decision tree training data must not be empty.");

    const size_t n = data.size();

    // (num_features x num_samples)
    arma::mat features(1, n, arma::fill::none);
    // Targets/positions as a row vector of length n
    arma::rowvec responses(n, arma::fill::none);

    for (size_t i = 0; i < n; ++i)
    {
        features(0, i) = static_cast<double>(data[i].first);
        responses(i) = static_cast<double>(data[i].second);
    }

    tree.Train(features, responses, min_leaf_size_, min_gain_split_, max_depth_);
    is_trained_ = true;
}

position_type DecisionTreeModel::predict(key_type key) const
{
    if (!is_trained_) throw std::logic_error("Decision tree must be trained before prediction.");
    arma::vec query(1);
    query(0) = static_cast<double>(key);

    double pred = tree.Predict(query);
    if (pred < 0.0)
        pred = 0.0;

    return static_cast<position_type>(std::llround(pred));
}

void RandomForestModel::train(const std::vector<std::pair<key_type, position_type>> &data)
{
    if (data.empty()) throw std::invalid_argument("Random forest training data must not be empty.");

    std::vector<sample_type_rf> samples;
    std::vector<double> targets;

    samples.reserve(data.size());
    targets.reserve(data.size());

    for (const auto &[key, target] : data)
    {
        sample_type_rf samp;
        samp.set_size(1);
        samp(0) = static_cast<double>(key);
        samples.push_back(samp);
        targets.push_back(static_cast<double>(target));
    }

    dlib::random_forest_regression_trainer<dlib::dense_feature_extractor> trainer;

    trainer.set_num_trees(num_trees);
    trainer.set_min_samples_per_leaf(min_samples_per_leaf);

    df_ = trainer.train(samples, targets);
    is_trained_ = true;
}

position_type RandomForestModel::predict(key_type key) const
{
    if (!is_trained_) throw std::logic_error("Random forest must be trained before prediction.");
    sample_type_rf sample;
    sample.set_size(1);
    sample(0) = static_cast<double>(key);

    double prediction = df_(sample);
    return static_cast<position_type>(std::max(0.0, prediction));
}

CubicSplineModel::CubicSplineModel(size_t num_splines) : num_splines_(num_splines)
{
    if (num_splines_ == 0)
    {
        throw std::invalid_argument("Cubic spline must have at least one segment.");
    }
}

void CubicSplineModel::train(const std::vector<std::pair<key_type, position_type>> &data)
{
    if (data.empty()) throw std::invalid_argument("Cubic spline training data must not be empty.");

    size_t num_knots = num_splines_ + 1;

    min_key_ = static_cast<double>(data.front().first);
    double max_key = static_cast<double>(data.back().first);

    if (max_key == min_key_)
    {
        step_ = 1.0;
    }
    else
    {
        step_ = (max_key - min_key_) / num_splines_;
    }

    std::vector<double> y_knots;
    y_knots.reserve(num_knots);

    // Setting up the y_knots based on the data
    for (size_t i = 0; i < num_knots; ++i)
    {
        double target_key = min_key_ + i * step_;

        // Finding the first key >= target_key
        auto it = std::lower_bound(data.begin(), data.end(), target_key,
                                   [](const std::pair<key_type, position_type> &elem, double val)
                                   {
                                       return static_cast<double>(elem.first) < val;
                                   });

        if (it != data.end())
        {
            y_knots.push_back(static_cast<double>(it->second));
        }
        else
        {
            y_knots.push_back(static_cast<double>(data.back().second));
        }
    }

    std::vector<double> c_prime(num_knots, 0.0);
    std::vector<double> d_prime(num_knots, 0.0);
    std::vector<double> M(num_knots, 0.0);

    // Forward Elimination
    for (size_t i = 1; i < num_knots - 1; i++)
    {
        // mu = 0.5 i lambda = 0.5, h_prev = h_curr = step_
        double diff_prev = (y_knots[i] - y_knots[i - 1]) / step_;
        double diff_curr = (y_knots[i + 1] - y_knots[i]) / step_;
        double d_i = (6.0 / (2.0 * step_)) * (diff_curr - diff_prev);

        if (i == 1)
        {
            c_prime[i] = 0.5 / 2.0;
            d_prime[i] = d_i / 2.0;
        }
        else
        {
            double denominator = 2.0 - 0.5 * c_prime[i - 1];
            c_prime[i] = 0.5 / denominator;
            d_prime[i] = (d_i - 0.5 * d_prime[i - 1]) / denominator;
        }
    }

    // Back Substitution
    for (size_t i = num_knots - 2; i > 0; i--)
    {
        M[i] = d_prime[i] - c_prime[i] * M[i + 1];
    }

    // Saving the coefficients for each spline segment
    splines_.resize(num_splines_);
    for (size_t i = 0; i < num_splines_; i++)
    {
        splines_[i].a = (M[i + 1] - M[i]) / (6.0 * step_);
        splines_[i].b = M[i] / 2.0;
        splines_[i].c = (y_knots[i + 1] - y_knots[i]) / step_ - (2.0 * M[i] + M[i + 1]) * (step_ / 6.0);
        splines_[i].d = y_knots[i];
    }
    is_trained_ = true;
}

position_type CubicSplineModel::predict(key_type key) const
{
    if (!is_trained_) throw std::logic_error("Cubic spline must be trained before prediction.");

    double relative_key = static_cast<double>(key) - min_key_;

    if (relative_key < 0.0 || step_ <= 0.0)
        return position_type{0};

    std::size_t idx = static_cast<std::size_t>(relative_key / step_);

    idx = std::min(idx, splines_.size() - 1);
    double x_local = relative_key - (idx * step_);

    const auto &spline = splines_[idx];
    double predicted_pos = (((spline.a * x_local) + spline.b) * x_local + spline.c) * x_local + spline.d;

    return static_cast<position_type>(std::max(0.0, predicted_pos));
}

LinearSplineModel::LinearSplineModel(size_t num_lines) : num_lines_(num_lines)
{
    if (num_lines_ == 0)
    {
        throw std::invalid_argument("Linear spline must have at least one segment.");
    }
}

void LinearSplineModel::train(const std::vector<std::pair<key_type, position_type>> &data)
{
    if (data.empty()) throw std::invalid_argument("Linear spline training data must not be empty.");

    size_t num_knots = num_lines_ + 1;

    min_key_ = static_cast<double>(data.front().first);
    double max_key = static_cast<double>(data.back().first);

    if (max_key == min_key_)
    {
        step_ = 1.0;
    }
    else
    {
        step_ = (max_key - min_key_) / num_lines_;
    }

    std::vector<double> y_knots;
    y_knots.reserve(num_knots);

    // Setting up the y_knots based on the data
    for (size_t i = 0; i < num_knots; ++i)
    {
        double target_key = min_key_ + i * step_;

        // Finding the first key >= target_key
        auto it = std::lower_bound(data.begin(), data.end(), target_key,
                                   [](const std::pair<key_type, position_type> &elem, double val)
                                   {
                                       return static_cast<double>(elem.first) < val;
                                   });

        if (it != data.end())
        {
            y_knots.push_back(static_cast<double>(it->second));
        }
        else
        {
            y_knots.push_back(static_cast<double>(data.back().second));
        }
    }

    lines_.resize(num_lines_);
    for (size_t i = 0; i < num_lines_; ++i)
    {
        lines_[i].a = (y_knots[i + 1] - y_knots[i]) / step_;
        lines_[i].b = y_knots[i];
    }
    is_trained_ = true;
}

position_type LinearSplineModel::predict(key_type key) const
{
    if (!is_trained_) throw std::logic_error("Linear spline must be trained before prediction.");
    double relative_key = static_cast<double>(key) - min_key_;

    if (relative_key < 0.0)
        return 0;

    std::size_t idx = static_cast<std::size_t>(relative_key / step_);

    idx = std::min(idx, lines_.size() - 1);
    double x_local = relative_key - (idx * step_);

    const auto &line = lines_[idx];
    double predicted_pos = line.a * x_local + line.b;

    return static_cast<position_type>(std::max(0.0, predicted_pos));
}