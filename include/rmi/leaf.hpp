#ifndef LEAF_HPP
#define LEAF_HPP

#include "model.hpp"
#include "buffer.hpp"
#include "costEstimator.hpp"

#include <atomic>
#include <shared_mutex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

struct SearchResult
{
    std::vector<position_type> positions;
    bool needs_scheduling;
    double scheduling_priority;
};

struct InsertResult
{
    bool needs_scheduling;
    double scheduling_priority;
};

class Leaf
{
public:
    explicit Leaf(std::unique_ptr<Model> model);

    InsertResult insert(key_type key, position_type position);

    void remove(key_type key, position_type position);

    InsertResult update(key_type key, position_type old_pos, position_type new_pos);

    SearchResult search(key_type key);

    void set_model(std::unique_ptr<Model> model);

    void set_estimator(std::unique_ptr<CostEstimator> estimator);

    void set_buffer(std::unique_ptr<Buffer> buffer);

    void train(const std::vector<std::pair<key_type, position_type>> &data);

    void retrain(const std::vector<std::pair<key_type, position_type>> &data);

    void flush_buffer();

    void set_main_data(const std::vector<std::pair<key_type, position_type>> &data)
    {
        main_data_ = data;
    }

    void calculate_abs_error();

    position_type get_max_error() const
    {
        return max_error_;
    }

    std::size_t get_static_size() const
    {
        return static_size_;
    }

    std::size_t get_buffer_size() const
    {
        std::shared_lock<std::shared_mutex> lock(rw_mutex_);
        return buffer_size_;
    }

    std::uint64_t get_query_heat() const
    {
        return query_heat_;
    }

    std::size_t get_max_searched_steps() const
    {
        return max_searched_steps;
    }

    double get_moving_avg_search_steps() const
    {
        return moving_avg_search_steps;
    }

    double get_previous_build_time() const
    {
        return previous_build_time_.load(std::memory_order_relaxed);
    }

    Model *get_model() const
    {
        return model_.get();
    }

    bool shouldRetrain() const;

    double calculate_search_penalty() const;

    double calculate_build_cost() const;

    double get_scheduling_priority() const;

    void reset_scheduling_flag()
    {
        is_in_queue_.store(false, std::memory_order_relaxed);
    }

    Leaf(const Leaf &) = delete;
    Leaf &operator=(const Leaf &) = delete;
    Leaf(Leaf &&other);
    Leaf &operator=(Leaf &&) = delete;

private:
    // Read-Write mutex
    mutable std::shared_mutex rw_mutex_;
    std::atomic<bool> is_in_queue_{false};

    std::vector<std::pair<key_type, position_type>> main_data_; // main data
    std::unique_ptr<Buffer> buffer_;
    std::unique_ptr<Model> model_;
    std::unique_ptr<CostEstimator> cost_estimator_;

    position_type max_error_ = 0;       // maximum absolute error of the model on the main data
    std::size_t buffer_size_ = 0;       // number of elements in buffer
    std::size_t static_size_ = 0;       // number of elements in main_data_ when the leaf was last trained
    std::size_t max_searched_steps = 0; // number of binary search steps of max_error log2(max_error)

    std::atomic<std::uint64_t> query_heat_{0};      // number of queries to this leaf
    std::atomic<double> moving_avg_search_steps{0}; // moving avrage of how many binary search iterations are happening
    std::atomic<double> previous_build_time_{0.0}; // duration of the previous build in nanoseconds
};

#endif // LEAF_HPP