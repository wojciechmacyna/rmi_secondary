#include <gtest/gtest.h>

#include "rmi/leaf.hpp"
#include "rmi/model.hpp"

namespace {

class ConstantPredictionModel : public Model {
public:
    explicit ConstantPredictionModel(position_type prediction)
        : prediction_(prediction) {}

    void train(const std::vector<std::pair<key_type, position_type>> &) override {}

    position_type predict(key_type) const override
    {
        return prediction_;
    }

private:
    position_type prediction_;
};

Leaf MakeTrainedLeaf() {
    Leaf leaf(std::make_unique<LinearRegressionModel>());
    leaf.set_buffer(std::make_unique<MapBuffer>());
    leaf.train({
        {10, 0},
        {20, 1},
        {30, 2},
    });
    return leaf;
}

TEST(LeafDeletionTest, RemovesKeyFromMainDataBeforeFlush) {
    Leaf leaf = MakeTrainedLeaf();

    leaf.remove(20, 1);
    EXPECT_TRUE(leaf.search(20).positions.empty());

    leaf.flush_buffer();
    EXPECT_TRUE(leaf.search(20).positions.empty());
    EXPECT_FALSE(leaf.search(10).positions.empty());
}

TEST(LeafDeletionTest, RepeatedDeleteDoesNotIncreaseBufferSize) {
    Leaf leaf = MakeTrainedLeaf();

    leaf.remove(20, 1);
    leaf.remove(20, 1);

    EXPECT_EQ(leaf.get_buffer_size(), 1);
}

TEST(LeafDeletionTest, InsertCanRestoreDeletedKey) {
    Leaf leaf = MakeTrainedLeaf();

    leaf.remove(20, 1);
    leaf.insert(20, 99);
    EXPECT_EQ(leaf.search(20).positions, (std::vector<position_type>{99}));

    leaf.flush_buffer();
    EXPECT_EQ(leaf.search(20).positions, (std::vector<position_type>{99}));
}

TEST(LeafDeletionTest, DeleteBufferedInsertWithoutMainData) {
    Leaf leaf = MakeTrainedLeaf();

    leaf.insert(40, 3);
    EXPECT_EQ(leaf.search(40).positions, (std::vector<position_type>{3}));

    leaf.remove(40, 3);
    EXPECT_TRUE(leaf.search(40).positions.empty());

    leaf.flush_buffer();
    EXPECT_TRUE(leaf.search(40).positions.empty());
}

TEST(LeafDuplicateTest, ReturnsEveryMainAndBufferedPosition) {
    Leaf leaf(std::make_unique<LinearRegressionModel>());
    leaf.set_buffer(std::make_unique<MapBuffer>());
    leaf.train({
        {10, 0},
        {10, 1},
        {20, 2},
        {20, 3},
    });

    leaf.insert(10, 4);

    EXPECT_EQ(leaf.search(10).positions,
              (std::vector<position_type>{0, 1, 4}));

    leaf.remove(10, 1);
    EXPECT_EQ(leaf.search(10).positions,
              (std::vector<position_type>{0, 4}));

    leaf.flush_buffer();
    EXPECT_EQ(leaf.search(10).positions,
              (std::vector<position_type>{0, 4}));
}

TEST(LeafDuplicateTest, RemovesPositionFromUnorderedDuplicateGroup) {
    Leaf leaf(std::make_unique<LinearRegressionModel>());
    leaf.set_buffer(std::make_unique<BPTreeBuffer>());
    leaf.train({
        {10, 12},
        {10, 2},
        {10, 7},
        {20, 20},
    });

    leaf.remove(10, 7);

    EXPECT_EQ(leaf.search(10).positions,
              (std::vector<position_type>{2, 12}));
}

TEST(LeafErrorTest, ClampsPredictionToLastPositionBeforeCalculatingError) {
    Leaf leaf(std::make_unique<ConstantPredictionModel>(11390));
    leaf.set_buffer(std::make_unique<MapBuffer>());
    leaf.train({
        {10, 0},
        {20, 1},
        {30, 2},
    });

    EXPECT_EQ(leaf.get_max_error(), 2);
}

TEST(LeafSearchTest, MovingAverageStartsWithObservedSearchCost) {
    Leaf leaf(std::make_unique<ConstantPredictionModel>(0));
    leaf.set_buffer(std::make_unique<MapBuffer>());
    leaf.train({
        {10, 0},
        {20, 1},
        {30, 2},
        {40, 3},
    });

    EXPECT_EQ(leaf.get_moving_avg_search_steps(), 0.0);
    leaf.search(10);

    EXPECT_GT(leaf.get_moving_avg_search_steps(), leaf.get_max_searched_steps());
}

TEST(LeafSearchTest, RetrainingResetsMovingAverageUntilNextSearch) {
    Leaf leaf(std::make_unique<ConstantPredictionModel>(0));
    leaf.set_buffer(std::make_unique<MapBuffer>());
    leaf.train({
        {10, 0},
        {20, 1},
        {30, 2},
        {40, 3},
    });
    leaf.search(10);

    leaf.retrain({
        {10, 0},
        {20, 1},
        {30, 2},
        {40, 3},
    });

    EXPECT_EQ(leaf.get_moving_avg_search_steps(), 0.0);
}

TEST(LeafBuildTest, ReportsPreviousBuildTime) {
    Leaf leaf(std::make_unique<ConstantPredictionModel>(0));
    leaf.set_buffer(std::make_unique<MapBuffer>());

    leaf.train({
        {10, 0},
        {20, 1},
    });

    EXPECT_GE(leaf.get_previous_build_time(), 0.0);

    leaf.retrain({
        {10, 0},
        {20, 1},
        {30, 2},
    });

    EXPECT_GE(leaf.get_previous_build_time(), 0.0);
}

TEST(LeafDependencyTest, RejectsNullDependencies) {
    EXPECT_THROW(Leaf(std::unique_ptr<Model>{}), std::invalid_argument);

    Leaf leaf(std::make_unique<LinearRegressionModel>());
    EXPECT_THROW(leaf.set_model(std::unique_ptr<Model>{}), std::invalid_argument);
    EXPECT_THROW(leaf.set_estimator(std::unique_ptr<CostEstimator>{}), std::invalid_argument);
    EXPECT_THROW(leaf.set_buffer(std::unique_ptr<Buffer>{}), std::invalid_argument);
    EXPECT_THROW(leaf.insert(1, 1), std::logic_error);
    EXPECT_THROW(leaf.remove(1, 0), std::logic_error);
}

}  // namespace
