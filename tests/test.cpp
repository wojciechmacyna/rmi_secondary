#include <gtest/gtest.h>
#include "rmi/RMIBuilder.hpp"

#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace {

class NonMonotonicPartitionModel : public Model {
public:
    void train(const std::vector<std::pair<key_type, position_type>> &) override {}

    position_type predict(key_type key) const override
    {
        return key < 20 || key >= 80 ? 0 : 60;
    }
};

class LastLeafRoutingModel : public Model {
public:
    void train(const std::vector<std::pair<key_type, position_type>> &) override {}

    position_type predict(key_type) const override
    {
        return 75;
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

TEST(RMITreeBuilderTest, RejectsInvalidTopology) {
    EXPECT_THROW(RMITreeBuilder().set_layer_sizes({2}).build(), std::invalid_argument);
    EXPECT_THROW(RMITreeBuilder().set_leaf_count(0).build(), std::invalid_argument);
    EXPECT_THROW(RMITreeBuilder().set_layer_sizes({1, 0}).build(), std::invalid_argument);
}

TEST(RMITreeStateTest, RejectsEmptyTrainingAndRoutingBeforeTraining) {
    auto tree = RMITreeBuilder()
                    .set_model_factory([](std::size_t) {
                        return std::make_unique<LinearRegressionModel>();
                    })
                    .set_buffer_factory([] {
                        return std::make_unique<BPTreeBuffer>();
                    })
                    .build();

    EXPECT_THROW(tree.train({}), std::invalid_argument);
    EXPECT_THROW(tree.search(1), std::logic_error);
}

TEST(RMITreeStateTest, RejectsEmptyLeafCollections) {
    std::vector<std::vector<std::unique_ptr<Model>>> layers;
    layers.emplace_back();
    layers.front().push_back(std::make_unique<LinearRegressionModel>());

    EXPECT_THROW(
        (RMITree(std::move(layers), std::vector<Leaf>{})),
        std::invalid_argument);
}

TEST(RMITreeDuplicateTest, RemovesOnlyTheSelectedDuplicatePosition) {
    auto tree = RMITreeBuilder()
                    .set_model_factory([](std::size_t) {
                        return std::make_unique<LinearRegressionModel>();
                    })
                    .set_buffer_factory([] {
                        return std::make_unique<MapBuffer>();
                    })
                    .build();
    tree.train({10, 10, 20});

    ASSERT_EQ(tree.search(10), (std::vector<position_type>{0, 1}));
    tree.insert(10, 3);
    ASSERT_EQ(tree.search(10), (std::vector<position_type>{0, 1, 3}));

    tree.remove(10, 0);

    EXPECT_EQ(tree.search(10), (std::vector<position_type>{1, 3}));
}

int Add(int left, int right) {
    return left + right;
}

double Divide(double numerator, double denominator) {
    if (denominator == 0.0) {
        throw std::invalid_argument("denominator must not be zero");
    }
    return numerator / denominator;
}

// TEST(suite, name) registers a test; GoogleTest discovers and runs it automatically.
TEST(BasicAssertions, ChecksValuesAndConditions) {
    EXPECT_EQ(Add(2, 3), 5);
    EXPECT_NE(Add(2, 3), 6);
    EXPECT_TRUE(Add(1, 1) == 2);
    EXPECT_FALSE(Add(1, 1) == 3);
}

TEST(ComparisonAssertions, ChecksOrdering) {
    EXPECT_LT(1, 2);
    EXPECT_LE(2, 2);
    EXPECT_GT(3, 2);
    EXPECT_GE(3, 3);
}

TEST(StringAndFloatingPointAssertions, ChecksStringsAndApproximateValues) {
    const std::string greeting = "Hello, GoogleTest!";

    EXPECT_STREQ(greeting.c_str(), "Hello, GoogleTest!");
    EXPECT_NE(greeting.find("GoogleTest"), std::string::npos);
    // EXPECT_NEAR compares floating-point values using an explicit tolerance.
    EXPECT_NEAR(0.1 + 0.2, 0.3, 1e-9);
    EXPECT_DOUBLE_EQ(2.5, 2.5);
}

TEST(AssertionStyles, ContinuesAfterExpectButStopsAfterAssert) {
    // EXPECT_* records a failure and continues; ASSERT_* records one and returns from this test.
    EXPECT_EQ(Add(1, 1), 2);
    ASSERT_TRUE(Add(2, 2) == 4);
    EXPECT_EQ(Add(3, 3), 6);
}

TEST(ExceptionAssertions, ChecksExpectedExceptions) {
    // These assertions verify whether the expression throws the requested exception.
    EXPECT_THROW(Divide(1.0, 0.0), std::invalid_argument);
    EXPECT_NO_THROW(Divide(6.0, 2.0));
}

// A fixture shares setup code; GoogleTest creates a fresh fixture for each TEST_F.
class CalculatorTest : public ::testing::Test {
protected:
    void SetUp() override {
        result_ = Add(10, 5);
    }

    int result_ = 0;
};

TEST_F(CalculatorTest, UsesFixtureSetup) {
    EXPECT_EQ(result_, 15);
}

TEST_F(CalculatorTest, FixtureStateIsFreshForEachTest) {
    EXPECT_EQ(result_, 15);
}

class AdditionParameterTest
    : public ::testing::TestWithParam<std::pair<int, int>> {};

// TEST_P runs this test once for each value supplied to INSTANTIATE_TEST_SUITE_P.
TEST_P(AdditionParameterTest, AddsEachProvidedPair) {
    const auto [left, right] = GetParam();
    EXPECT_EQ(Add(left, right), left + right);
}

INSTANTIATE_TEST_SUITE_P(
    SmallNumbers,
    AdditionParameterTest,
    ::testing::Values(std::pair{1, 2}, std::pair{0, 0}, std::pair{-2, 5}));

// Typed tests run the same test body for every type in the suite's type list.
template <typename T>
class TypedIdentityTest : public ::testing::Test {};

using IdentityTypes = ::testing::Types<int, long, double>;
TYPED_TEST_SUITE(TypedIdentityTest, IdentityTypes);

TYPED_TEST(TypedIdentityTest, PreservesTheValueType) {
    const TypeParam value = static_cast<TypeParam>(7);
    const TypeParam copy = value;

    EXPECT_TRUE((std::is_same_v<decltype(copy), const TypeParam>));
    EXPECT_EQ(copy, value);
}

}  // namespace
