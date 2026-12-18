#include "rmi/RMIBuilder.hpp"

RMITreeBuilder& RMITreeBuilder::set_layer_sizes(std::vector<std::size_t> layer_sizes) {
        layer_sizes_ = std::move(layer_sizes);
        return *this;
}

RMITreeBuilder& RMITreeBuilder::set_leaf_count(std::size_t leaf_count) {
        leaf_count_ = leaf_count;
        return *this;
}

RMITreeBuilder& RMITreeBuilder::set_model_factory(ModelFactory factory) {
        model_factory_ = std::move(factory);
        return *this;
}

RMITreeBuilder& RMITreeBuilder::set_use_monotonic_models(bool use) {
        use_monotonic_models_ = use;
        return *this;
}

RMITreeBuilder& RMITreeBuilder::use_scheduler(bool use) {
        use_scheduler_ = use;
        return *this;
}

RMITreeBuilder& RMITreeBuilder::set_buffer_factory(BufferFactory factory) {
        buffer_factory_ = std::move(factory);
        return *this;
}

RMITreeBuilder& RMITreeBuilder::set_cost_estimator_factory(CostEstimatorFactory factory) {
        cost_estimator_factory_ = std::move(factory);
        return *this;
}

RMITree RMITreeBuilder::build() {
        if (layer_sizes_.empty() || layer_sizes_.front() != 1) {
            throw std::invalid_argument(
                "The internal layers must start with exactly one root model.");
        }
        for (const std::size_t layer_size : layer_sizes_) {
            if (layer_size == 0) {
                throw std::invalid_argument("Internal layers must not be empty.");
            }
        }
        if (leaf_count_ == 0) {
            throw std::invalid_argument("The tree must have at least one leaf.");
        }
        if (!model_factory_ || !buffer_factory_) {
            throw std::invalid_argument("Model and buffer factories must be set.");
        }

        std::vector<std::vector<std::unique_ptr<Model>>> layers;
        layers.reserve(layer_sizes_.size());

        for (std::size_t layer_idx = 0; layer_idx < layer_sizes_.size(); ++layer_idx) {
            std::size_t layer_size = layer_sizes_[layer_idx];
            if (layer_size == 0) {
                throw std::invalid_argument("Internal layers must not be empty.");
            }

            std::vector<std::unique_ptr<Model>> layer;
            layer.reserve(layer_size);

            for (std::size_t i = 0; i < layer_size; ++i) {
                auto model = model_factory_(layer_idx);
                if (!model) {
                    throw std::runtime_error("The model factory returned null.");
                }
                layer.push_back(std::move(model));
            }
            layers.push_back(std::move(layer));
        }

        std::size_t leaf_layer_idx = layer_sizes_.size();
        std::vector<Leaf> leaves;
        leaves.reserve(leaf_count_);

        for (std::size_t i = 0; i < leaf_count_; ++i) {
            auto model = model_factory_(leaf_layer_idx);
            auto buffer = buffer_factory_();
            if (!model || !buffer) {
                throw std::runtime_error("A model or buffer factory returned null.");
            }
            Leaf leaf(std::move(model));
            leaf.set_buffer(std::move(buffer));
            if (cost_estimator_factory_)
            {
                auto estimator = cost_estimator_factory_();
                if (!estimator)
                {
                    throw std::runtime_error("The cost estimator factory returned null.");
                }
                leaf.set_estimator(std::move(estimator));
            }
            leaves.push_back(std::move(leaf));
        }

        return RMITree(
            std::move(layers),
            std::move(leaves),
            use_monotonic_models_,
            use_scheduler_
            );
}
