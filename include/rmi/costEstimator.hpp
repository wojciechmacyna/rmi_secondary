#pragma once
#include <cstddef>
#include <cstdint>

class CostEstimator
{
public:
    virtual ~CostEstimator() = default;

    virtual double estimate_build_cost(std::size_t static_size, std::size_t buffer_size, double previous_build_time) const = 0;

    virtual double estimate_search_penalty(
        std::uint64_t queries,
        double moving_avg_search_steps,
        std::size_t max_searched_steps,
        std::size_t buffer_size,
        std::size_t static_size) const = 0;
};

class LinearCostEstimator : public CostEstimator
{
public:
    double estimate_build_cost(std::size_t static_size, std::size_t buffer_size, double previous_build_time) const override;
    double estimate_search_penalty(
        std::uint64_t queries,
        double moving_avg_search_steps,
        std::size_t max_searched_steps,
        std::size_t buffer_size,
        std::size_t static_size) const override;
};

class AverageCostEstimator : public CostEstimator
{
public:
    double estimate_build_cost(std::size_t static_size, std::size_t buffer_size, double previous_build_time) const override;
    double estimate_search_penalty(
        std::uint64_t queries,
        double moving_avg_search_steps,
        std::size_t max_searched_steps,
        std::size_t buffer_size,
        std::size_t static_size) const override;
};