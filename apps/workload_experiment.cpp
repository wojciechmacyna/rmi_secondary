#include "experiments_config/experiment_config.hpp"

#include <matplot/matplot.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace experiments;

namespace
{

    constexpr std::size_t data_size = 2'000'000;
    constexpr std::size_t lookup_count = 1'000'000;
    constexpr std::size_t zipf_domain = 100'000;
    constexpr double zipf_alpha = 1.0;

    enum class WorkloadDist
    {
        Uniform,
        Normal,
        Lognormal,
        Zipfian,
    };

    std::string workload_name(WorkloadDist dist)
    {
        switch (dist)
        {
        case WorkloadDist::Uniform:
            return "Uniform";
        case WorkloadDist::Normal:
            return "Normal";
        case WorkloadDist::Lognormal:
            return "Lognormal";
        case WorkloadDist::Zipfian:
            return "Zipfian";
        }
        return "Unknown";
    }

    std::vector<key_type> generate_zipf_keys(std::size_t count,
                                             std::size_t domain,
                                             double alpha,
                                             std::uint32_t seed)
    {
        std::vector<double> cdf(domain);
        double sum = 0.0;
        for (std::size_t i = 0; i < domain; ++i)
        {
            sum += 1.0 / std::pow(static_cast<double>(i + 1), alpha);
            cdf[i] = sum;
        }

        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<double> uniform(0.0, sum);

        std::vector<key_type> keys;
        keys.reserve(count);
        for (std::size_t i = 0; i < count; ++i)
        {
            const double u = uniform(rng);
            const auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
            const auto rank = static_cast<std::size_t>(std::distance(cdf.begin(), it));
            keys.push_back(static_cast<key_type>(rank + 1));
        }
        return keys;
    }

    // Zwraca nieposortowany wektor kluczy, aby uczciwie zmierzyć czas sortowania.
    std::vector<key_type> generate_unsorted_keys(WorkloadDist dist, std::uint32_t seed)
    {
        if (dist == WorkloadDist::Zipfian)
        {
            return generate_zipf_keys(data_size, zipf_domain, zipf_alpha, seed);
        }

        Distribution base_dist = Distribution::Uniform;
        if (dist == WorkloadDist::Normal)
            base_dist = Distribution::Normal;
        else if (dist == WorkloadDist::Lognormal)
            base_dist = Distribution::Lognormal;

        auto keys = generate_data(data_size, base_dist, seed);
        std::mt19937 rng(seed + 777U);
        std::shuffle(keys.begin(), keys.end(), rng);
        return keys;
    }

    struct WorkloadResult
    {
        std::string name;
        std::size_t total_keys = 0;
        double sort_ms = 0.0;
        double train_ms = 0.0;
        double total_build_ms = 0.0;
        double avg_query_ns = 0.0;
        double weighted_avg_error = 0.0;
        double max_leaf_error = 0.0;
        std::size_t found_count = 0;
        std::size_t queried_count = 0;
    };

    WorkloadResult run_workload(WorkloadDist dist, std::uint32_t seed)
    {
        WorkloadResult res;
        res.name = workload_name(dist);
        std::cout << "\n=== Workload Experiment: " << res.name << " ===\n";

        auto data = generate_unsorted_keys(dist, seed);
        res.total_keys = data.size();

        // 1. Czas sortowania
        const auto sort_start = std::chrono::steady_clock::now();
        std::sort(data.begin(), data.end());
        const auto sort_end = std::chrono::steady_clock::now();
        res.sort_ms =
            std::chrono::duration<double, std::milli>(sort_end - sort_start).count();

        // 2. Czas treningu (scheduler wyłączony — czysty benchmark statyczny)
        torch::manual_seed(seed);
        RMITree tree = make_rmi();

        const auto train_start = std::chrono::steady_clock::now();
        tree.train(data);
        const auto train_end = std::chrono::steady_clock::now();
        res.train_ms =
            std::chrono::duration<double, std::milli>(train_end - train_start).count();
        res.total_build_ms = res.sort_ms + res.train_ms;

        // 3. Czas zapytań (klucze losowane poza stoperem)
        const auto lookup_keys = generate_lookup_keys(data, lookup_count, seed + 100U);
        res.queried_count = lookup_keys.size();
        std::size_t found = 0;
        volatile std::size_t checksum = 0;

        const auto search_start = std::chrono::steady_clock::now();
        for (const key_type key : lookup_keys)
        {
            const auto pos = tree.search(key);
            if (!pos.empty())
            {
                ++found;
                checksum = checksum + static_cast<std::size_t>(pos.front());
            }
        }
        const auto search_end = std::chrono::steady_clock::now();
        res.avg_query_ns =
            std::chrono::duration<double, std::nano>(search_end - search_start).count() /
            static_cast<double>(lookup_keys.size());
        res.found_count = found;

        // 4. Błąd przewidywanej pozycji w liściach
        const auto &leaves = tree.get_leaves();
        double weighted_sum = 0.0;
        std::size_t total_static = 0;
        double global_max = 0.0;

        for (const auto &leaf : leaves)
        {
            const std::size_t sz = leaf.get_static_size();
            if (sz == 0)
                continue;
            const double err = static_cast<double>(leaf.get_max_error());
            global_max = std::max(global_max, err);
            weighted_sum += err * static_cast<double>(sz);
            total_static += sz;
        }
        res.max_leaf_error = global_max;
        res.weighted_avg_error =
            total_static > 0 ? (weighted_sum / static_cast<double>(total_static)) : 0.0;

        std::cout << std::fixed << std::setprecision(2)
                  << "  Sort time:          " << res.sort_ms << " ms\n"
                  << "  Train time:         " << res.train_ms << " ms\n"
                  << "  Total build time:   " << res.total_build_ms << " ms\n"
                  << "  Avg query time:     " << res.avg_query_ns << " ns\n"
                  << "  Weighted avg error: " << res.weighted_avg_error << '\n'
                  << "  Max leaf error:     " << res.max_leaf_error << '\n'
                  << "  Found:              " << res.found_count << " / " << lookup_keys.size()
                  << '\n';

        return res;
    }

    void print_summary_table(const std::vector<WorkloadResult> &results)
    {
        std::cout << "\n=== Summary Table (LaTeX-ready) ===\n";
        std::cout << std::left << std::setw(12) << "Workload"
                  << std::right << std::setw(12) << "Sort[ms]"
                  << std::setw(12) << "Train[ms]"
                  << std::setw(12) << "Total[ms]"
                  << std::setw(12) << "Query[ns]"
                  << std::setw(14) << "AvgErr"
                  << std::setw(14) << "MaxErr" << '\n';
        std::cout << std::string(88, '-') << '\n';
        std::cout << std::fixed << std::setprecision(2);
        for (const auto &r : results)
        {
            std::cout << std::left << std::setw(12) << r.name
                      << std::right << std::setw(12) << r.sort_ms
                      << std::setw(12) << r.train_ms
                      << std::setw(12) << r.total_build_ms
                      << std::setw(12) << r.avg_query_ns
                      << std::setw(14) << r.weighted_avg_error
                      << std::setw(14) << r.max_leaf_error << '\n';
        }
    }

    void save_csv(const std::vector<WorkloadResult> &results,
                  const std::string &path = "workload_results.csv")
    {
        std::ofstream csv(path);
        if (!csv)
        {
            throw std::runtime_error("Cannot open CSV file for writing: " + path);
        }

        csv << "workload,total_keys,sort_ms,train_ms,total_build_ms,avg_query_ns,weighted_avg_error,max_leaf_error,found,queried\n";
        csv << std::fixed << std::setprecision(2);
        for (const auto &r : results)
        {
            csv << r.name << ','
                << r.total_keys << ','
                << r.sort_ms << ','
                << r.train_ms << ','
                << r.total_build_ms << ','
                << r.avg_query_ns << ','
                << r.weighted_avg_error << ','
                << r.max_leaf_error << ','
                << r.found_count << ','
                << r.queried_count << '\n';
        }

        if (!csv)
        {
            throw std::runtime_error("Failed while writing CSV file: " + path);
        }

        std::cout << "\nCSV saved: " << path << '\n';
    }

    void save_plots(const std::vector<WorkloadResult> &results)
    {
        std::vector<std::string> labels;
        std::vector<double> ticks, sort_t, train_t, query_t, avg_err, max_err;

        for (std::size_t i = 0; i < results.size(); ++i)
        {
            labels.push_back(results[i].name);
            ticks.push_back(static_cast<double>(i + 1));
            sort_t.push_back(results[i].sort_ms);
            train_t.push_back(results[i].train_ms);
            query_t.push_back(results[i].avg_query_ns);
            avg_err.push_back(std::max(1.0, results[i].weighted_avg_error));
            max_err.push_back(std::max(1.0, results[i].max_leaf_error));
        }

        // Wykres 1: Czas budowy (sortowanie + trening)
        {
            auto fig = matplot::figure(true);
            fig->size(900, 550);
            auto ax = fig->current_axes();
            ax->barstacked(std::vector<std::vector<double>>{sort_t, train_t});
            ax->title("RMI Build Time Breakdown by Key Distribution");
            ax->xlabel("Key Distribution");
            ax->ylabel("Time (ms)");
            ax->xticks(ticks);
            ax->xticklabels(labels);
            ax->legend({"Sort", "Train"});
            fig->save("workload_build_time.png");
        }

        // Wykres 2: Czas zapytania
        {
            auto fig = matplot::figure(true);
            fig->size(900, 550);
            auto ax = fig->current_axes();
            ax->bar(query_t);
            ax->title("Average RMI Query Time by Key Distribution");
            ax->xlabel("Key Distribution");
            ax->ylabel("Average Query Time (ns)");
            ax->xticks(ticks);
            ax->xticklabels(labels);
            fig->save("workload_query_time.png");
        }

        // Wykres 3: Błąd przewidywanej pozycji (skala log)
        {
            auto fig = matplot::figure(true);
            fig->size(900, 550);
            auto ax = fig->current_axes();
            ax->bar(std::vector<std::vector<double>>{avg_err, max_err});
            ax->y_axis().scale(matplot::axis_type::axis_scale::log);
            ax->title("Prediction Position Error by Key Distribution");
            ax->xlabel("Key Distribution");
            ax->ylabel("Error (positions, log scale)");
            ax->xticks(ticks);
            ax->xticklabels(labels);
            ax->legend({"Weighted Avg Leaf Error", "Global Max Leaf Error"});
            fig->save("workload_prediction_error.png");
        }

        std::cout << "\nPlots saved: workload_build_time.png, "
                  << "workload_query_time.png, workload_prediction_error.png\n";
    }

} // namespace

int main()
{
    try
    {
        const std::vector<WorkloadDist> workloads{
            WorkloadDist::Uniform,
            WorkloadDist::Normal,
            WorkloadDist::Lognormal,
            WorkloadDist::Zipfian,
        };

        std::vector<WorkloadResult> results;
        results.reserve(workloads.size());

        bool ok = true;
        for (std::size_t i = 0; i < workloads.size(); ++i)
        {
            const auto seed = base_seed + static_cast<std::uint32_t>((i + 1) * 1000U);
            results.push_back(run_workload(workloads[i], seed));
            if (results.back().found_count != lookup_count)
            {
                std::cerr << "Missed keys in workload: " << results.back().name << '\n';
                ok = false;
            }
        }

        print_summary_table(results);
        save_csv(results);
        save_plots(results);
        return ok ? 0 : 1;
    }
    catch (const std::exception &error)
    {
        std::cerr << "Workload experiment failed: " << error.what() << '\n';
        return 1;
    }
}