#include <gtest/gtest.h>

#include "rmi/model.hpp"

#include <cmath>
#include <vector>

namespace {

std::vector<std::pair<key_type, position_type>> MakeLinearTrainingData() {
    std::vector<std::pair<key_type, position_type>> data;
    for (key_type key = 0; key <= 20; ++key) {
        data.emplace_back(key, static_cast<position_type>(2 * key + 3));
    }
    return data;
}

std::vector<std::pair<key_type, position_type>> MakeOffsetLinearTrainingData() {
    std::vector<std::pair<key_type, position_type>> data;
    for (key_type key = 10; key <= 30; ++key) {
        data.emplace_back(key, static_cast<position_type>(2 * (key - 10) + 3));
    }
    return data;
}

double MeanAbsoluteError(
    const Model& model,
    const std::vector<std::pair<key_type, position_type>>& data) {
    double total_error = 0.0;
    for (const auto& [key, expected] : data) {
        total_error += std::abs(
            static_cast<double>(model.predict(key)) - static_cast<double>(expected));
    }
    return total_error / static_cast<double>(data.size());
}

TEST(LinearRegressionModelTest, LearnsLinearMapping) {
    const auto data = MakeLinearTrainingData();
    LinearRegressionModel model;

    ASSERT_NO_THROW(model.train(data));
    EXPECT_NEAR(static_cast<double>(model.predict(25)), 53.0, 1.0);
    EXPECT_LT(MeanAbsoluteError(model, data), 1.0);
}

TEST(ModelTrainingStateTest, RejectsPredictionAndEmptyTrainingBeforeTraining) {
    const std::vector<std::pair<key_type, position_type>> empty_data;

    LinearRegressionModel linear;
    DecisionTreeModel decision_tree;
    RandomForestModel random_forest;
    LinearSplineModel linear_spline;
    CubicSplineModel cubic_spline;
    NNModel neural_network;

    EXPECT_THROW(linear.predict(0), std::logic_error);
    EXPECT_THROW(decision_tree.predict(0), std::logic_error);
    EXPECT_THROW(random_forest.predict(0), std::logic_error);
    EXPECT_THROW(linear_spline.predict(0), std::logic_error);
    EXPECT_THROW(cubic_spline.predict(0), std::logic_error);
    EXPECT_THROW(neural_network.predict(0), std::logic_error);

    EXPECT_THROW(linear.train(empty_data), std::invalid_argument);
    EXPECT_THROW(decision_tree.train(empty_data), std::invalid_argument);
    EXPECT_THROW(random_forest.train(empty_data), std::invalid_argument);
    EXPECT_THROW(linear_spline.train(empty_data), std::invalid_argument);
    EXPECT_THROW(cubic_spline.train(empty_data), std::invalid_argument);
    EXPECT_THROW(neural_network.train(empty_data), std::invalid_argument);
}

TEST(SplineModelTest, RejectsZeroSegments) {
    EXPECT_THROW(LinearSplineModel(0), std::invalid_argument);
    EXPECT_THROW(CubicSplineModel(0), std::invalid_argument);
}

TEST(NNModelTest, RejectsInvalidTrainingConfiguration) {
    EXPECT_THROW(NNModel(0, 1, 0.01F, 1), std::invalid_argument);
    EXPECT_THROW(NNModel(1, 0, 0.01F, 1), std::invalid_argument);
    EXPECT_THROW(NNModel(1, 1, 0.01F, 0), std::invalid_argument);
    EXPECT_THROW(NNModel(1, 1, 0.0F, 1), std::invalid_argument);

    NNModel model;
    EXPECT_THROW(model.set_num_points(0), std::invalid_argument);
    EXPECT_THROW(model.set_network(nullptr), std::invalid_argument);
}

TEST(NNModelTest, RejectsPredictionAndEmptyTrainingBeforeTraining) {
    NNModel model;

    EXPECT_THROW(model.predict(0), std::logic_error);
    EXPECT_THROW(
        model.train(std::vector<std::pair<key_type, position_type>>{}),
        std::invalid_argument);
    EXPECT_THROW(model.predict(0), std::logic_error);
}

TEST(NNModelTest, CanPredictAfterTraining) {
    NNModel model(1, 1, 0.01F, 4);
    const std::vector<std::pair<key_type, position_type>> data{
        {0, 0},
        {1, 1},
        {2, 2},
        {3, 3},
    };

    ASSERT_NO_THROW(model.train(data));
    EXPECT_NO_THROW((void)model.predict(1));
}

TEST(RandomForestModelTest, LearnsApproximateMapping) {
    const auto data = MakeLinearTrainingData();
    RandomForestModel model(50, 1);

    ASSERT_NO_THROW(model.train(data));
    EXPECT_LT(MeanAbsoluteError(model, data), 7.0);
    EXPECT_NEAR(static_cast<double>(model.predict(10)), 23.0, 10.0);
}

TEST(LinearSplineModelTest, PredictsLinearMappingAcrossSegments) {
    const auto data = MakeOffsetLinearTrainingData();
    LinearSplineModel model(4);

    ASSERT_NO_THROW(model.train(data));

    for (key_type key : {10, 12, 15, 19, 25, 30, 34}) {
        const auto expected = static_cast<position_type>(2 * (key - 10) + 3);
        EXPECT_EQ(model.predict(key), expected) << "key=" << key;
    }
    EXPECT_EQ(model.predict(9), 0);
}

TEST(CubicSplineModelTest, PredictsLinearMappingAcrossSegments) {
    const auto data = MakeOffsetLinearTrainingData();
    CubicSplineModel model(4);

    ASSERT_NO_THROW(model.train(data));

    for (key_type key : {10, 12, 15, 19, 25, 30, 34}) {
        const auto expected = static_cast<position_type>(2 * (key - 10) + 3);
        EXPECT_EQ(model.predict(key), expected) << "key=" << key;
    }
    EXPECT_EQ(model.predict(9), 0);
}

TEST(CubicSplineModelTest, InterpolatesTrainingKnots) {
    std::vector<std::pair<key_type, position_type>> data;
    for (key_type key = 0; key <= 20; ++key) {
        data.emplace_back(key, static_cast<position_type>(key * key));
    }
    CubicSplineModel model(4);

    ASSERT_NO_THROW(model.train(data));

    for (key_type key : {0, 5, 10, 15, 20}) {
        EXPECT_EQ(model.predict(key), static_cast<position_type>(key * key))
            << "key=" << key;
    }
}

}  // namespace
