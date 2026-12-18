#include "rmi/leaf.hpp"
#include <algorithm>
#include <cmath>
#include <chrono>
#include <mutex>
#include <stdexcept>
#include <tuple>
#include <utility>

Leaf::Leaf(std::unique_ptr<Model> model)
    : model_(std::move(model)),
      cost_estimator_(std::make_unique<AverageCostEstimator>())
{
    if (!model_)
    {
        throw std::invalid_argument("Leaf model must not be null.");
    }
}

Leaf::Leaf(Leaf &&other)
{
    std::unique_lock<std::shared_mutex> lock(other.rw_mutex_);

    is_in_queue_.store(other.is_in_queue_.exchange(false, std::memory_order_relaxed),
                       std::memory_order_relaxed);
    main_data_ = std::move(other.main_data_);
    buffer_ = std::move(other.buffer_);
    model_ = std::move(other.model_);
    cost_estimator_ = std::move(other.cost_estimator_);

    max_error_ = other.max_error_;
    buffer_size_ = other.buffer_size_;
    static_size_ = other.static_size_;
    max_searched_steps = other.max_searched_steps;
    query_heat_.store(other.query_heat_.exchange(0, std::memory_order_relaxed),
                      std::memory_order_relaxed);
    moving_avg_search_steps.store(
        other.moving_avg_search_steps.exchange(0.0, std::memory_order_relaxed),
        std::memory_order_relaxed);
    previous_build_time_.store(
        other.previous_build_time_.exchange(0.0, std::memory_order_relaxed),
        std::memory_order_relaxed);

    other.max_error_ = 0;
    other.buffer_size_ = 0;
    other.static_size_ = 0;
    other.max_searched_steps = 0;
}

void Leaf::set_model(std::unique_ptr<Model> model)
{
    if (!model)
    {
        throw std::invalid_argument("Leaf model must not be null.");
    }
    std::unique_lock<std::shared_mutex> lock(rw_mutex_);
    model_ = std::move(model);
}

void Leaf::set_estimator(std::unique_ptr<CostEstimator> estimator)
{
    if (!estimator)
    {
        throw std::invalid_argument("Leaf cost estimator must not be null.");
    }
    std::unique_lock<std::shared_mutex> lock(rw_mutex_);
    cost_estimator_ = std::move(estimator);
}

void Leaf::set_buffer(std::unique_ptr<Buffer> buffer)
{
    if (!buffer)
    {
        throw std::invalid_argument("Leaf buffer must not be null.");
    }
    std::unique_lock<std::shared_mutex> lock(rw_mutex_);
    buffer_ = std::move(buffer);
    buffer_size_ = buffer_->size();
}

InsertResult Leaf::insert(key_type key, position_type position)
{
    std::unique_lock<std::shared_mutex> lock(rw_mutex_);

    if (!buffer_)
    {
        throw std::logic_error("Leaf buffer is not set.");
    }

    buffer_->put(key, position, EntryState::Alive);
    buffer_size_ = buffer_->size();

    if (buffer_size_ >= 0.75 * static_size_)
    {
        bool needs_help = !is_in_queue_.exchange(true, std::memory_order_relaxed);
        return {needs_help, get_scheduling_priority()};
    }

    return {false, 0};
}

void Leaf::remove(key_type key, position_type position)
{
    std::unique_lock<std::shared_mutex> lock(rw_mutex_);

    if (!buffer_)
    {
        throw std::logic_error("Leaf buffer is not set.");
    }

    buffer_->put(key, position, EntryState::Dead);
    buffer_size_ = buffer_->size();
}

InsertResult Leaf::update(key_type key, position_type old_pos, position_type new_pos)
{
    if (old_pos == new_pos)
        return {false, 0.0};

    std::unique_lock<std::shared_mutex> lock(rw_mutex_);
    if (!buffer_)
        throw std::logic_error("Leaf buffer is not set.");

    buffer_->put(key, old_pos, EntryState::Dead);
    buffer_->put(key, new_pos, EntryState::Alive);
    buffer_size_ = buffer_->size();

    if (buffer_size_ >= 0.75 * static_size_)
    {
        bool needs_help = !is_in_queue_.exchange(true, std::memory_order_relaxed);
        return {needs_help, get_scheduling_priority()};
    }
    return {false, 0.0};
}

SearchResult Leaf::search(key_type key)
{
#ifndef RMI_DISABLE_SEARCH_LOCK
    std::shared_lock<std::shared_mutex> lock(rw_mutex_);
#endif
    bool needs_help = false;
    double priority = 0.0;
#ifndef RMI_DISABLE_SEARCH_HEAT
    // atomic increment
    std::uint64_t current_heat = query_heat_.fetch_add(1, std::memory_order_relaxed);
    if (current_heat % 1024 == 0)
    {
        if (shouldRetrain())
        {
            needs_help = !is_in_queue_.exchange(true, std::memory_order_relaxed);
            if (needs_help)
                priority = get_scheduling_priority();
        }
    }
#endif

    std::span<std::pair<key_type, position_type>> span;
    if (!main_data_.empty())
    {
        const position_type predicted_pos =
            std::clamp(model_->predict(key), position_type{0}, main_data_.size() - 1);

        //calculate the range of indices to search in main_data_ based on predicted_pos and max_error_
        const std::size_t last_idx = main_data_.size() - 1;
        const std::size_t min_idx = predicted_pos > max_error_ ? predicted_pos - max_error_ : 0;
        const std::size_t max_idx = predicted_pos + std::min(max_error_, last_idx - predicted_pos);

#ifndef RMI_DISABLE_SEARCH_EMA
        std::size_t steps_taken = 0;
        // binary_search. find first key occurrence of key in main_data_ within the range [min_idx, max_idx]
        auto it = std::lower_bound(
            main_data_.begin() + min_idx,
            main_data_.begin() + max_idx + 1,
            key,
            [&steps_taken](const std::pair<key_type, position_type> &pair, key_type value)
            {
                steps_taken++;
                return pair.first < value;
            });
#else
        auto it = std::lower_bound(
            main_data_.begin() + min_idx,
            main_data_.begin() + max_idx + 1,
            key,
            [](const std::pair<key_type, position_type> &pair, key_type value)
            {
                return pair.first < value;
            });
#endif

        // If the key is found, determine the range of positions with that key
        if (it != main_data_.begin() + max_idx + 1 && it->first == key)
        {
            // Check if the found key is the first occurrence of that key in the main_data_ vector
            auto it_min = it;
            if (it_min == main_data_.begin() + min_idx &&
                it_min > main_data_.begin() &&
                (it_min - 1)->first == key)
            {
                std::size_t step = 1;
                while (step < static_cast<std::size_t>(it_min - main_data_.begin()) &&
                       (it_min - step)->first == key)
                {
                    it_min -= step;
                    step *= 2;
                }
                auto left_bound = (step < static_cast<std::size_t>(it_min - main_data_.begin()))
                                      ? (it_min - step)
                                      : main_data_.begin();
                it_min = std::lower_bound(
                    left_bound, it_min, key,
                    [](const std::pair<key_type, position_type> &pair, key_type value)
                    { return pair.first < value; });
            }

            // Check if the found key is the last occurrence of that key in the main_data_ vector
            auto it_max = it + 1;
            if (it_max != main_data_.end() && it_max->first == key)
            {
                // Expand the search range exponentially to find the last occurrence of the key
                std::size_t step = 1;
                while (step < static_cast<std::size_t>(main_data_.end() - it_max) &&
                       (it_max + step)->first == key)
                {
                    it_max += step;
                    step *= 2;
                }
                auto right_bound = (step < static_cast<std::size_t>(main_data_.end() - it_max))
                                       ? (it_max + step)
                                       : main_data_.end();
                it_max = std::upper_bound(
                    it_max, right_bound, key,
                    [](key_type value, const std::pair<key_type, position_type> &pair)
                    { return value < pair.first; });
            }

            span = std::span<std::pair<key_type, position_type>>(it_min, it_max);
        }

#ifndef RMI_DISABLE_SEARCH_EMA
        double current_avg = moving_avg_search_steps.load(std::memory_order_relaxed);
        double new_avg;
        do
        {
            new_avg = current_avg == 0.0
                          ? static_cast<double>(steps_taken)
                          : 0.8 * current_avg + 0.2 * steps_taken;
        } while (!moving_avg_search_steps.compare_exchange_weak(current_avg, new_avg, std::memory_order_relaxed));
#endif
    }

    //Span contains the range of positions in main_data_ that match the key
    //Now we merge the results from the main_data_ span and the buffer search results
    std::vector<position_type> result;
    if (buffer_size_ > 0 && buffer_)
    {
        auto buffer_pos = buffer_->search(key);
        result.reserve(span.size() + buffer_pos.size());
        std::size_t m = 0;
        std::size_t b = 0;

        while (m < span.size() && b < buffer_pos.size())
        {
            const position_type m_pos = span[m].second;
            const auto &[b_pos, b_state] = buffer_pos[b];

            if (m_pos < b_pos)
            {
                result.push_back(m_pos);
                ++m;
            }
            else if (b_pos < m_pos)
            {
                if (b_state == EntryState::Alive)
                    result.push_back(b_pos);
                ++b;
            }
            else // m_pos == b_pos
            {
                if (b_state == EntryState::Alive)
                    result.push_back(b_pos);
                // if b_state is Dead, we skip adding it to the result
                ++m;
                ++b;
            }
        }

        while (m < span.size())
            result.push_back(span[m++].second);

        while (b < buffer_pos.size())
        {
            if (buffer_pos[b].state == EntryState::Alive)
                result.push_back(buffer_pos[b].pos);
            ++b;
        }
        return {std::move(result), needs_help, priority};
    }
    else
    {
        result.reserve(span.size());
        for (const auto &pair : span)
        {
            result.push_back(pair.second);
        }
        return {std::move(result), needs_help, priority};
    }
}

void Leaf::train(const std::vector<std::pair<key_type, position_type>> &data)
{
    const auto build_start = std::chrono::steady_clock::now();

    set_main_data(data);
    static_size_ = data.size();

    std::vector<std::pair<key_type, position_type>> training_data;
    training_data.reserve(data.size());

    for (std::size_t i = 0; i < data.size(); ++i)
    {
        training_data.emplace_back(data[i].first, i);
    }

    model_->train(training_data);

    query_heat_.store(0, std::memory_order_relaxed);
    calculate_abs_error();

    const auto build_end = std::chrono::steady_clock::now();
    previous_build_time_.store(
        std::chrono::duration<double, std::nano>(build_end - build_start).count(),
        std::memory_order_relaxed);
}

void Leaf::retrain(const std::vector<std::pair<key_type, position_type>> &data)
{
    train(data);
}

void Leaf::flush_buffer()
{
    std::unique_lock<std::shared_mutex> lock(rw_mutex_);
    if (buffer_ && buffer_size_ > 0)
    {
        auto buffer_data = buffer_->get_data();

        std::vector<std::pair<key_type, position_type>> new_data;
        new_data.reserve(main_data_.size() + buffer_data.size());

        std::size_t m_idx = 0;
        std::size_t b_idx = 0;

        while (m_idx < main_data_.size() && b_idx < buffer_data.size())
        {
            // We create pairs of (key, position) in order to use lexicographical comparison for merging the two sorted lists
            const auto m_pair = std::tie(main_data_[m_idx].first, main_data_[m_idx].second);
            const auto b_pair = std::tie(buffer_data[b_idx].key, buffer_data[b_idx].pos);

            if (m_pair < b_pair)
            {
                new_data.push_back(main_data_[m_idx++]);
            }
            else if (b_pair < m_pair)
            {
                if (buffer_data[b_idx].state != EntryState::Dead)
                    new_data.push_back({buffer_data[b_idx].key, buffer_data[b_idx].pos});
                ++b_idx;
            }
            else // same key and position
            {
                // If the buffer entry is not a tombstone, we add it to the new data; otherwise, we skip it
                if (buffer_data[b_idx].state != EntryState::Dead)
                    new_data.push_back({buffer_data[b_idx].key, buffer_data[b_idx].pos});
                ++m_idx;
                ++b_idx;
            }
        }

        while (m_idx < main_data_.size())
        {
            new_data.push_back(main_data_[m_idx++]);
        }
        while (b_idx < buffer_data.size())
        {
            if (buffer_data[b_idx].state != EntryState::Dead)
            {
                new_data.push_back({buffer_data[b_idx].key, buffer_data[b_idx].pos});
            }
            ++b_idx;
        }

        buffer_->clear();
        buffer_size_ = 0;

        train(new_data);
    }
}

void Leaf::calculate_abs_error()
{
    max_error_ = 0;

    for (std::size_t i = 0; i < main_data_.size(); ++i)
    {
        if (i >= 1 && main_data_[i].first == main_data_[i - 1].first)
            continue; // Skip duplicate keys

        const position_type predicted_pos =
            std::clamp(model_->predict(main_data_[i].first), position_type{0}, main_data_.size() - 1);
        const position_type actual_pos = i;
        const position_type current_error = predicted_pos > actual_pos
                                                ? predicted_pos - actual_pos
                                                : actual_pos - predicted_pos;

        max_error_ = std::max(max_error_, current_error);
    }

    max_searched_steps = max_error_ > 0
                             ? static_cast<std::size_t>(std::log2(static_cast<double>(max_error_)))
                             : 0;

    moving_avg_search_steps = 0.0;
}

double Leaf::calculate_search_penalty() const
{
    double current_avg_steps = moving_avg_search_steps.load(std::memory_order_relaxed);

    return cost_estimator_->estimate_search_penalty(
        query_heat_.load(std::memory_order_relaxed),
        current_avg_steps,
        max_searched_steps,
        buffer_size_,
        static_size_);
}

double Leaf::calculate_build_cost() const
{
    return cost_estimator_->estimate_build_cost(static_size_, buffer_size_, previous_build_time_);
}

bool Leaf::shouldRetrain() const
{
    if (buffer_size_ < 0.20 * static_size_)
        return false;
    
    return calculate_search_penalty() > calculate_build_cost();
}

double Leaf::get_scheduling_priority() const
{
    return calculate_search_penalty() - calculate_build_cost();
}