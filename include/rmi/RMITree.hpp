#ifndef RMITREE_HPP
#define RMITREE_HPP

#include "model.hpp"
#include "leaf.hpp"
#include "scheduler.hpp"
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

class RMITree
{
public:
    RMITree(std::vector<std::vector<std::unique_ptr<Model, std::default_delete<Model>>>> &&layers,
            std::vector<Leaf> &&leaves, bool use_monotonic_models = false, bool use_scheduler = true);

    void set_leaves(std::vector<Leaf> &&l);

    void set_use_monothonic_models(bool use) {
        use_monotonic_models_ = use;
    }

    void set_use_scheduler(bool use) {
        use_scheduler_ = use;
    }

    void set_internal_layers(std::vector<std::vector<std::unique_ptr<Model>>> &&layers);

    std::vector<Leaf> &get_leaves()
    {
        return leaves;
    }

    void push_new_layer(std::vector<std::unique_ptr<Model>> &&new_layer);

    void train(const std::vector<int> &keys);

    void insert(key_type key, position_type position);

    void remove(key_type key, position_type position);

    void update(key_type key, position_type old_pos, position_type new_pos);

    Leaf &route_to_leaf(key_type key);

    std::vector<position_type> search(key_type key);

private:
    std::vector<std::vector<std::unique_ptr<Model>>> internal_layers;
    std::vector<Leaf> leaves;
    std::uint16_t treshold = 100;
    bool use_monotonic_models_;
    bool use_scheduler_; // for experimental purposes, can be disabled to avoid scheduling overhead
    size_t total_keys = 0;
    Scheduler scheduler_;
};

#endif // RMITREE_HPP