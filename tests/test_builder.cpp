#include <gtest/gtest.h>

#include "rmi/RMIBuilder.hpp"

#include <memory>
#include <limits>
#include <utility>
#include <vector>

namespace {

class InterleavingPredictionModel : public Model {
public:
    void train(const std::vector<std::pair<key_type, position_type>> &) override {}

    position_type predict(key_type key) const override
    {
        return key % 2 == 0 ? 0 : 2;
    }
};

class ZeroPredictionModel : public Model {
public:
    void train(const std::vector<std::pair<key_type, position_type>> &) override {}

    position_type predict(key_type) const override
    {
        return 0;
    }
};

class TrainingOrderModel : public Model {
public:
    explicit TrainingOrderModel(std::shared_ptr<std::vector<key_type>> trained_keys)
        : trained_keys_(std::move(trained_keys)) {}

    void train(const std::vector<std::pair<key_type, position_type>> &data) override
    {
        for (const auto &[key, position] : data)
        {
            (void)position;
            trained_keys_->push_back(key);
        }
    }

    position_type predict(key_type) const override
    {
        return 0;
    }

private:
    std::shared_ptr<std::vector<key_type>> trained_keys_;
};

class TrainingCountModel : public Model {
public:
    TrainingCountModel(std::shared_ptr<std::vector<std::size_t>> training_counts,
                       std::size_t model_index)
        : training_counts_(std::move(training_counts)), model_index_(model_index) {}

    void train(const std::vector<std::pair<key_type, position_type>> &data) override
    {
        if (!data.empty())
        {
            ++(*training_counts_)[model_index_];
        }
    }

    position_type predict(key_type) const override
    {
        return 0;
    }

private:
    std::shared_ptr<std::vector<std::size_t>> training_counts_;
    std::size_t model_index_;
};

class HugePredictionModel : public Model {
public:
    void train(const std::vector<std::pair<key_type, position_type>> &) override {}

    position_type predict(key_type) const override
    {
        return std::numeric_limits<position_type>::max();
    }
};

TEST(RMITreeBuilderTest, KeepsLeafTrainingDataSortedWithMonotonicModels)
{
    auto trained_keys = std::make_shared<std::vector<key_type>>();
    auto tree = RMITreeBuilder()
                    .set_layer_sizes({1, 2})
                    .set_leaf_count(2)
                    .set_model_factory([trained_keys](std::size_t layer_idx) -> std::unique_ptr<Model> {
                        if (layer_idx == 0)
                        {
                            return std::make_unique<InterleavingPredictionModel>();
                        }
                        if (layer_idx == 1)
                        {
                            return std::make_unique<ZeroPredictionModel>();
                        }
                        return std::make_unique<TrainingOrderModel>(trained_keys);
                    })
                    .set_buffer_factory([] {
                        return std::make_unique<MapBuffer>();
                    })
                    .set_use_monotonic_models(true)
                    .build();

    tree.train({0, 1, 2, 3});

    EXPECT_EQ(*trained_keys, (std::vector<key_type>{0, 1, 2, 3}));
}

TEST(RMITreeBuilderTest, TrainsEmptyIntermediateModelsFromNearestPopulatedModel)
{
    auto training_counts = std::make_shared<std::vector<std::size_t>>(6, 0);
    auto next_model_index = std::make_shared<std::size_t>(0);
    auto tree = RMITreeBuilder()
                    .set_layer_sizes({1, 4})
                    .set_leaf_count(1)
                    .set_model_factory([training_counts, next_model_index](std::size_t) {
                        const std::size_t model_index = (*next_model_index)++;
                        return std::make_unique<TrainingCountModel>(training_counts, model_index);
                    })
                    .set_buffer_factory([] {
                        return std::make_unique<MapBuffer>();
                    })
                    .build();

    tree.train({0, 1, 2, 3});

    for (std::size_t model_index = 0; model_index < 5; ++model_index)
    {
        EXPECT_GT((*training_counts)[model_index], 0) << "model_index=" << model_index;
    }
}

TEST(RMITreeBuilderTest, ClampsHugePredictionsWhenRouting)
{
    auto tree = RMITreeBuilder()
                    .set_layer_sizes({1, 2})
                    .set_leaf_count(2)
                    .set_model_factory([](std::size_t) {
                        return std::make_unique<HugePredictionModel>();
                    })
                    .set_buffer_factory([] {
                        return std::make_unique<MapBuffer>();
                    })
                    .build();

    EXPECT_NO_THROW(tree.train({0, 1, 2, 3}));
    EXPECT_NO_THROW((void)tree.search(3));
}

TEST(RMITreeBuilderTest, RejectsNullCostEstimatorFromFactory)
{
    EXPECT_THROW(
        RMITreeBuilder()
            .set_model_factory([](std::size_t) {
                return std::make_unique<ZeroPredictionModel>();
            })
            .set_buffer_factory([] {
                return std::make_unique<MapBuffer>();
            })
            .set_cost_estimator_factory([]() -> std::unique_ptr<CostEstimator> {
                return nullptr;
            })
            .build(),
        std::runtime_error);
}

} // namespace
