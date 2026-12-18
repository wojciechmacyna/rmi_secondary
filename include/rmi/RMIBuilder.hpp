#ifndef RMIBUILDER_HPP
#define RMIBUILDER_HPP

#include "RMITree.hpp"
#include "buffer.hpp"
#include "costEstimator.hpp"
#include "leaf.hpp"
#include "model.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

class RMITreeBuilder
{
public:
    using ModelFactory = std::move_only_function<std::unique_ptr<Model>(std::size_t layer_idx)>;
    using BufferFactory = std::move_only_function<std::unique_ptr<Buffer>()>;
    using CostEstimatorFactory = std::move_only_function<std::unique_ptr<CostEstimator>()>;

    RMITreeBuilder &set_layer_sizes(std::vector<std::size_t> layer_sizes);
    RMITreeBuilder &set_leaf_count(std::size_t leaf_count);

    RMITreeBuilder &set_model_factory(ModelFactory factory);

    RMITreeBuilder &set_buffer_factory(BufferFactory factory);

    RMITreeBuilder &set_cost_estimator_factory(CostEstimatorFactory factory);

    RMITreeBuilder &set_use_monotonic_models(bool use_monotonic_models);

    RMITreeBuilder &use_scheduler(bool use_scheduler);

    RMITreeBuilder &set_threshold(std::uint16_t threshold)
    {
        threshold_ = threshold;
        return *this;
    }

    RMITree build();

private:
    std::vector<std::size_t> layer_sizes_{1};
    std::size_t leaf_count_ = 1;
    ModelFactory model_factory_;
    BufferFactory buffer_factory_;
    CostEstimatorFactory cost_estimator_factory_;
    std::uint16_t threshold_ = 100;
    bool use_scheduler_ = true;
    bool use_monotonic_models_ = false;
};

#endif // RMIBUILDER_HPP
