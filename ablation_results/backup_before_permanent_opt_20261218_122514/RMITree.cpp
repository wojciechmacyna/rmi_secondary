#include "rmi/RMITree.hpp"

#include <algorithm>

RMITree::RMITree(std::vector<std::vector<std::unique_ptr<Model, std::default_delete<Model>>>> &&layers, std::vector<Leaf> &&leaves, bool use_monotonic_models, bool use_scheduler)
    : internal_layers(std::move(layers)), leaves(std::move(leaves)), use_monotonic_models_(use_monotonic_models), use_scheduler_(use_scheduler)
{
    if (internal_layers.empty() || internal_layers[0].size() != 1)
    {
        throw std::invalid_argument("The first layer must contain only one model.");
    }
    if (this->leaves.empty())
    {
        throw std::invalid_argument("The tree must have at least one leaf.");
    }
    for (const auto &layer : internal_layers)
    {
        if (layer.empty())
        {
            throw std::invalid_argument("Internal layers must not be empty.");
        }
        for (const auto &model : layer)
        {
            if (!model)
            {
                throw std::invalid_argument("Internal layer models must not be null.");
            }
        }
    }
}

void RMITree::set_leaves(std::vector<Leaf> &&l)
{
    if (l.empty())
    {
        throw std::invalid_argument("The tree must have at least one leaf.");
    }
    leaves = std::move(l);
}


void RMITree::push_new_layer(std::vector<std::unique_ptr<Model>> &&new_layer)
{
    if (new_layer.empty())
    {
        throw std::invalid_argument("Internal layers must not be empty.");
    }
    for (const auto &model : new_layer)
    {
        if (!model)
        {
            throw std::invalid_argument("Internal layer models must not be null.");
        }
    }
    internal_layers.push_back(std::move(new_layer));
}

void RMITree::set_internal_layers(std::vector<std::vector<std::unique_ptr<Model>>> &&layers)
{
    if (layers.empty() || layers[0].size() != 1)
    {
        throw std::invalid_argument("The first layer must contain only one model.");
    }
    for (const auto &layer : layers)
    {
        if (layer.empty())
        {
            throw std::invalid_argument("Internal layers must not be empty.");
        }
        for (const auto &model : layer)
        {
            if (!model)
            {
                throw std::invalid_argument("Internal layer models must not be null.");
            }
        }
    }
    internal_layers = std::move(layers);
}

Leaf &RMITree::route_to_leaf(key_type key)
{
    if (total_keys == 0)
    {
        throw std::logic_error("RMI tree must be trained before routing keys.");
    }

    std::size_t next_model_index = 0;

    for (size_t layer_index = 0; layer_index < internal_layers.size(); ++layer_index)
    {
        const auto &layer = internal_layers[layer_index];
        // next_model_index = std::min(next_model_index, layer.size() - 1);

        double predicted_pos = std::max(position_type(0), layer[next_model_index]->predict(key));

        size_t next_layer_size = (layer_index + 1 < internal_layers.size())
                                     ? internal_layers[layer_index + 1].size()
                                     : leaves.size();

        next_model_index = static_cast<size_t>((predicted_pos / total_keys) * next_layer_size);
        next_model_index = std::max<size_t>(0, std::min<size_t>(next_model_index, next_layer_size - 1));
    }

    next_model_index = std::min(next_model_index, leaves.size() - 1);

    return leaves[next_model_index];
}

void RMITree::insert(key_type key, position_type position)
{
    Leaf &leaf = route_to_leaf(key);
    auto result = leaf.insert(key, position);

    if (result.needs_scheduling && use_scheduler_)
    {
        scheduler_.push(&leaf, result.scheduling_priority);
    }
}

void RMITree::remove(key_type key, position_type position)
{
    Leaf &leaf = route_to_leaf(key);
    leaf.remove(key, position);
}

void RMITree::update(key_type key, position_type old_pos, position_type new_pos)
{
    Leaf &leaf = route_to_leaf(key);
    auto result = leaf.update(key, old_pos, new_pos);

    if (result.needs_scheduling && use_scheduler_)
    {
        scheduler_.push(&leaf, result.scheduling_priority);
    }
}

std::vector<position_type> RMITree::search(key_type key)
{
    Leaf &leaf = route_to_leaf(key);
    auto result = leaf.search(key);

    if (result.needs_scheduling && use_scheduler_)
    {
        scheduler_.push(&leaf, result.scheduling_priority);
    }

#ifdef RMI_MOVE_POSITIONS
    return std::move(result.positions);
#else
    return result.positions;
#endif
}

void RMITree::train(const std::vector<key_type> &sorted_keys)
{
    if (sorted_keys.empty())
    {
        throw std::invalid_argument("RMI tree training data must not be empty.");
    }
    if (leaves.empty() || internal_layers.empty())
    {
        throw std::logic_error("RMI tree topology must contain layers and leaves.");
    }

    total_keys = sorted_keys.size();

    std::vector<std::vector<std::pair<key_type, position_type>>> current_layer_data(1);
    current_layer_data[0].reserve(total_keys);
    for (size_t i = 0; i < total_keys; ++i)
    {
        current_layer_data[0].push_back({sorted_keys[i], i});
    }

    for (size_t layer_index = 0; layer_index < internal_layers.size(); ++layer_index)
    {
        auto &layer = internal_layers[layer_index];

        size_t next_layer_size = (layer_index + 1 < internal_layers.size())
                                     ? internal_layers[layer_index + 1].size()
                                     : leaves.size();

        std::vector<std::vector<std::pair<key_type, position_type>>> next_layer_data(next_layer_size);

        std::vector<std::optional<size_t>> next_non_empty(layer.size());
        std::optional<size_t> seen_right;
        for (size_t i = layer.size(); i-- > 0;)
        {
            if (!current_layer_data[i].empty())
                seen_right = i;
            next_non_empty[i] = seen_right;
        }

        std::optional<size_t> last_non_empty;
        for (size_t i = 0; i < layer.size(); ++i)
        {

            if (current_layer_data[i].empty())
            {
                std::vector<std::pair<key_type, position_type>> fallback_points;
                const bool has_left = last_non_empty.has_value();
                const bool has_right = next_non_empty[i].has_value();

                if (has_left && has_right)
                {
                    const auto &left_pt = current_layer_data[*last_non_empty].back();
                    const auto &right_pt = current_layer_data[*next_non_empty[i]].front();
                    if (left_pt.first < right_pt.first && left_pt.second <= right_pt.second)
                        fallback_points = {left_pt, right_pt};
                    else
                        fallback_points = {left_pt};
                }
                else if (has_left)
                {
                    fallback_points = {current_layer_data[*last_non_empty].back()};
                }
                else if (has_right)
                {
                    fallback_points = {current_layer_data[*next_non_empty[i]].front()};
                }
                else
                {
                    fallback_points = {{key_type{0}, position_type{0}}};
                }

                if (!fallback_points.empty())
                {
                    layer[i] = std::make_unique<LinearRegressionModel>();
                    layer[i]->train(fallback_points);
                }
                continue;
            }
            last_non_empty = i;

            layer[i]->train(current_layer_data[i]);

            for (const auto &record : current_layer_data[i]) // go throught all keys-positions pairs in i-th set in current layer(layer_indx)
            {
                int key = record.first;
                size_t actual_pos = record.second;

                // predict and calculare next model
                double predicted_pos = layer[i]->predict(key);

                size_t next_model_idx = static_cast<size_t>((predicted_pos / total_keys) * next_layer_size);

                next_model_idx = std::max<size_t>(0, std::min<size_t>(next_model_idx, next_layer_size - 1));

                // push pair(key,position) to the next layer data for training next model
                next_layer_data[next_model_idx].push_back({key, actual_pos});
            }
        }

        // sort data if it might brake incrising key order in batches
        const bool may_break_order = (layer_index >= 2) || (layer_index == 1 && !use_monotonic_models_);
        if (may_break_order)
        {
            for (auto &bucket : next_layer_data)
            {
                std::sort(bucket.begin(), bucket.end());
            }
        }

        current_layer_data = std::move(next_layer_data);
    }

    for (size_t i = 0; i < leaves.size(); ++i)
    {
        if (current_layer_data[i].empty())
            continue;

        leaves[i].train(current_layer_data[i]);
    }
}