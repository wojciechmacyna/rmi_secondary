#include "experiments_config/experiment_config.hpp"

#include <matplot/matplot.h>

#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace experiments;

namespace
{

    constexpr std::size_t base_key_count = 1'000'00;
    constexpr std::size_t num_rounds = 5;
    constexpr std::size_t inserts_per_round = 100'000;
    constexpr std::size_t updates_per_round = 100'000;
    constexpr std::size_t removes_per_round = 100'000;
    constexpr std::size_t lookup_count = 100'000;
    constexpr std::size_t zipf_domain = 100'000;
    constexpr double zipf_alpha = 1.0;

    enum class DynamicDist
    {
        Normal,
        Zipfian,
    };

    std::string dist_label(DynamicDist dist)
    {
        return dist == DynamicDist::Normal ? "Normal" : "Zipfian";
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

    std::vector<key_type> generate_dist_keys(std::size_t count,
                                             DynamicDist dist,
                                             std::uint32_t seed)
    {
        if (dist == DynamicDist::Zipfian)
        {
            return generate_zipf_keys(count, zipf_domain, zipf_alpha, seed);
        }
        return generate_data(count, Distribution::Normal, seed);
    }

    struct UpdateOp
    {
        key_type key;
        position_type old_pos;
        position_type new_pos;
    };

    struct RoundWorkload
    {
        std::vector<Entry> inserts;
        std::vector<UpdateOp> updates;
        std::vector<Entry> removes;
        std::vector<key_type> queries;
    };

    struct MutationWorkload
    {
        std::vector<key_type> base_keys;
        std::vector<key_type> baseline_queries;
        std::vector<RoundWorkload> rounds;
    };

    struct RoundRecord
    {
        std::string distribution;
        std::string strategy;
        bool use_scheduler = false;
        std::size_t round = 0;
        std::size_t insert_count = 0;
        std::size_t update_count = 0;
        std::size_t remove_count = 0;
        std::optional<double> build_ms;
        std::optional<double> insert_ms;
        std::optional<double> update_ms;
        std::optional<double> remove_ms;
        double avg_query_ns = 0.0;
        std::size_t found = 0;
        std::size_t queried = 0;
    };

    std::vector<key_type> sample_queries(const std::vector<Entry> &pool,
                                         std::size_t count,
                                         std::mt19937 &rng)
    {
        std::uniform_int_distribution<std::size_t> dist(0, pool.size() - 1);
        std::vector<key_type> q;
        q.reserve(count);
        for (std::size_t i = 0; i < count; ++i)
        {
            q.push_back(pool[dist(rng)].first);
        }
        return q;
    }

    MutationWorkload build_workload(DynamicDist dist, std::uint32_t seed)
    {
        MutationWorkload wl;
        wl.base_keys = generate_dist_keys(base_key_count, dist, seed);
        std::sort(wl.base_keys.begin(), wl.base_keys.end());

        std::vector<Entry> pool;
        pool.reserve(base_key_count + inserts_per_round);
        for (std::size_t i = 0; i < wl.base_keys.size(); ++i)
        {
            pool.emplace_back(wl.base_keys[i], static_cast<position_type>(i));
        }

        std::mt19937 rng(seed + 500U);
        wl.baseline_queries = sample_queries(pool, lookup_count, rng);
        wl.rounds.reserve(num_rounds);

        position_type next_pos = static_cast<position_type>(pool.size());

        for (std::size_t r = 0; r < num_rounds; ++r)
        {
            RoundWorkload round;

            // Inserts from distribution
            const auto new_keys = generate_dist_keys(
                inserts_per_round, dist, seed + 1000U + static_cast<std::uint32_t>(r));
            round.inserts.reserve(new_keys.size());
            for (const key_type k : new_keys)
            {
                const Entry e{k, next_pos++};
                round.inserts.push_back(e);
                pool.push_back(e);
            }

            // Shuffle pool to randomize which entries will be updated and removed
            std::shuffle(pool.begin(), pool.end(), rng);

            // Updates from the beginning of the pool
            round.updates.reserve(updates_per_round);
            for (std::size_t i = 0; i < updates_per_round; ++i)
            {
                const position_type new_p = next_pos++;
                round.updates.push_back({pool[i].first, pool[i].second, new_p});
                pool[i].second = new_p;
            }

            // Removes from the end of the pool
            round.removes.reserve(removes_per_round);
            const std::size_t remove_begin = pool.size() - removes_per_round;
            for (std::size_t i = remove_begin; i < pool.size(); ++i)
            {
                round.removes.push_back(pool[i]);
            }
            pool.resize(remove_begin);

            // Queries from the currently alive entries after this round
            round.queries = sample_queries(pool, lookup_count, rng);
            wl.rounds.push_back(std::move(round));
        }

        return wl;
    }

    double measure_queries_ns(RMITree &tree,
                              const std::vector<key_type> &queries,
                              std::size_t &found_count)
    {
        found_count = 0;
        volatile std::size_t checksum = 0;

        const auto start = std::chrono::steady_clock::now();
        for (const key_type key : queries)
        {
            const auto pos = tree.search(key);
            if (!pos.empty())
            {
                ++found_count;
                checksum = checksum + static_cast<std::size_t>(pos.front());
            }
        }
        const auto end = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::nano>(end - start).count() /
               static_cast<double>(queries.size());
    }

    struct StrategyResult
    {
        std::string name;
        std::vector<double> query_ns; // 0 = baseline, 1..num_rounds = po rundach
        std::vector<RoundRecord> records;
        double total_insert_ms = 0.0;
        double total_update_ms = 0.0;
        double total_remove_ms = 0.0;
        bool ok = true;
    };

    StrategyResult run_strategy(const std::string &dist_name,
                                const std::string &strategy_name,
                                bool use_scheduler,
                                const MutationWorkload &wl,
                                std::uint32_t seed)
    {
        std::cout << "\n--- Strategy: " << strategy_name << " ---\n";

        StrategyResult res;
        res.name = strategy_name;
        res.query_ns.reserve(num_rounds + 1);
        res.records.reserve(num_rounds + 1);

        {
            torch::manual_seed(seed);
            RMITree tree = make_rmi(use_scheduler);

            const auto build_start = std::chrono::steady_clock::now();
            tree.train(wl.base_keys);
            const auto build_end = std::chrono::steady_clock::now();
            const double build_ms =
                std::chrono::duration<double, std::milli>(build_end - build_start).count();

            std::size_t found = 0;
            const double base_q = measure_queries_ns(tree, wl.baseline_queries, found);
            res.query_ns.push_back(base_q);
            res.records.push_back({dist_name, strategy_name, use_scheduler, 0,
                                   0, 0, 0,
                                   build_ms, std::nullopt, std::nullopt, std::nullopt,
                                   base_q, found, wl.baseline_queries.size()});

            std::cout << std::fixed << std::setprecision(2)
                      << "[baseline] build=" << build_ms << " ms"
                      << " | query=" << base_q << " ns"
                      << " | found=" << found << '/' << wl.baseline_queries.size() << '\n';
            if (found != wl.baseline_queries.size())
            {
                res.ok = false;
            }

            for (std::size_t r = 0; r < wl.rounds.size(); ++r)
            {
                const auto &round = wl.rounds[r];

                const auto ins_start = std::chrono::steady_clock::now();
                for (const auto &[k, p] : round.inserts)
                    tree.insert(k, p);
                const auto ins_end = std::chrono::steady_clock::now();
                const double ins_ms =
                    std::chrono::duration<double, std::milli>(ins_end - ins_start).count();

                const auto upd_start = std::chrono::steady_clock::now();
                for (const auto &op : round.updates)
                    tree.update(op.key, op.old_pos, op.new_pos);
                const auto upd_end = std::chrono::steady_clock::now();
                const double upd_ms =
                    std::chrono::duration<double, std::milli>(upd_end - upd_start).count();

                const auto rem_start = std::chrono::steady_clock::now();
                for (const auto &[k, p] : round.removes)
                    tree.remove(k, p);
                const auto rem_end = std::chrono::steady_clock::now();
                const double rem_ms =
                    std::chrono::duration<double, std::milli>(rem_end - rem_start).count();

                res.total_insert_ms += ins_ms;
                res.total_update_ms += upd_ms;
                res.total_remove_ms += rem_ms;

                const double q_ns = measure_queries_ns(tree, round.queries, found);
                res.query_ns.push_back(q_ns);
                res.records.push_back({dist_name, strategy_name, use_scheduler, r + 1,
                                       round.inserts.size(), round.updates.size(), round.removes.size(),
                                       std::nullopt, ins_ms, upd_ms, rem_ms,
                                       q_ns, found, round.queries.size()});

                std::cout << "[round " << (r + 1) << "]"
                          << " ins=" << ins_ms << " ms"
                          << " | upd=" << upd_ms << " ms"
                          << " | rem=" << rem_ms << " ms"
                          << " | query=" << q_ns << " ns"
                          << " | found=" << found << '/' << round.queries.size() << '\n';
                if (found != round.queries.size())
                {
                    res.ok = false;
                }
            }
        }

        return res;
    }

    void save_csv(const std::vector<RoundRecord> &rows,
                  const std::string &path = "retrain_strategy_results.csv")
    {
        std::ofstream csv(path);
        if (!csv)
        {
            throw std::runtime_error("Cannot open CSV file for writing: " + path);
        }

        csv << "distribution,strategy,use_scheduler,round,insert_count,update_count,remove_count,"
               "build_ms,insert_ms,update_ms,remove_ms,avg_query_ns,found,queried\n";
        csv << std::fixed << std::setprecision(2);
        for (const auto &row : rows)
        {
            csv << row.distribution << ','
                << row.strategy << ','
                << (row.use_scheduler ? 1 : 0) << ','
                << row.round << ','
                << row.insert_count << ','
                << row.update_count << ','
                << row.remove_count << ',';
            if (row.build_ms)
            {
                csv << *row.build_ms;
            }
            csv << ',';
            if (row.insert_ms)
            {
                csv << *row.insert_ms;
            }
            csv << ',';
            if (row.update_ms)
            {
                csv << *row.update_ms;
            }
            csv << ',';
            if (row.remove_ms)
            {
                csv << *row.remove_ms;
            }
            csv << ','
                << row.avg_query_ns << ','
                << row.found << ','
                << row.queried << '\n';
        }

        if (!csv)
        {
            throw std::runtime_error("Failed while writing CSV file: " + path);
        }

        std::cout << "CSV saved: " << path << '\n';
    }

    void print_comparison_table(const std::string &dist_name,
                                const StrategyResult &buf_only,
                                const StrategyResult &buf_retrain)
    {
        std::cout << "\n=== Strategy Summary: " << dist_name << " ===\n";
        std::cout << std::left << std::setw(26) << "Strategy"
                  << std::right << std::setw(11) << "Ins[ms]"
                  << std::setw(11) << "Upd[ms]"
                  << std::setw(11) << "Rem[ms]"
                  << std::setw(13) << "FinalQ[ns]" << '\n';
        std::cout << std::string(85, '-') << '\n';
        std::cout << std::fixed << std::setprecision(2);

        for (const auto *r : {&buf_only, &buf_retrain})
        {
            std::cout << std::left << std::setw(26) << r->name
                      << std::right << std::setw(11) << r->total_insert_ms
                      << std::setw(11) << r->total_update_ms
                      << std::setw(11) << r->total_remove_ms
                      << std::setw(13) << r->query_ns.back() << '\n';
        }
    }

    void save_plots(const std::string &dist_name,
                    const StrategyResult &buf_only,
                    const StrategyResult &buf_retrain)
    {
        std::vector<double> x_rounds;
        x_rounds.reserve(num_rounds + 1);
        for (std::size_t r = 0; r <= num_rounds; ++r)
        {
            x_rounds.push_back(static_cast<double>(r));
        }

        // Wykres 1: Czas zapytań po kolejnych rundach zmian
        {
            auto fig = matplot::figure(true);
            fig->size(900, 550);
            auto ax = fig->current_axes();
            ax->hold(matplot::on);
            ax->plot(x_rounds, buf_only.query_ns, "-o")->display_name("RMI (buffer only)");
            ax->plot(x_rounds, buf_retrain.query_ns, "-s")->display_name("RMI (buffer + retrain)");
            ax->xticks(x_rounds);
            ax->title("Query Time After Mutations — " + dist_name);
            ax->xlabel("Mutation Round (0 = baseline)");
            ax->ylabel("Average Query Time (ns)");
            ax->legend({"RMI (buffer only)", "RMI (buffer + retrain)"});
            fig->save(dist_name + "_retrain_query_time.png");
        }

        // Wykres 2: Łączny czas obsługi aktualizacji oraz przebudowy w tle
        {
            auto fig = matplot::figure(true);
            fig->size(900, 550);
            auto ax = fig->current_axes();
            const std::vector<double> series_buf{
                buf_only.total_insert_ms,
                buf_only.total_update_ms,
                buf_only.total_remove_ms,
            };
            const std::vector<double> series_retrain{
                buf_retrain.total_insert_ms,
                buf_retrain.total_update_ms,
                buf_retrain.total_remove_ms,
            };
            ax->bar(std::vector<std::vector<double>>{series_buf, series_retrain});
            ax->title("Total Update Handling — " + dist_name);
            ax->xlabel("Operation");
            ax->ylabel("Total Time (ms)");
            ax->xticks({1.0, 2.0, 3.0, 4.0});
            ax->xticklabels({"Insert", "Update", "Remove",});
            ax->legend({"RMI (buffer only)", "RMI (buffer + retrain)"});
            fig->save(dist_name + "_retrain_costs.png");
        }

        std::cout << "Plots saved for " << dist_name << ".\n";
    }

    bool run_for_distribution(DynamicDist dist,
                              std::uint32_t seed,
                              std::vector<RoundRecord> &csv_rows)
    {
        const std::string name = dist_label(dist);
        std::cout << "\n=== Retrain Strategy Experiment: " << name << " ===\n";

        const MutationWorkload wl = build_workload(dist, seed);

        const auto buf_only =
            run_strategy(name, "RMI (buffer only)", false, wl, seed);
        const auto buf_retrain =
            run_strategy(name, "RMI (buffer + retrain)", true, wl, seed);

        csv_rows.insert(csv_rows.end(), buf_only.records.begin(), buf_only.records.end());
        csv_rows.insert(csv_rows.end(), buf_retrain.records.begin(), buf_retrain.records.end());

        print_comparison_table(name, buf_only, buf_retrain);
        save_csv(csv_rows);
        save_plots(name, buf_only, buf_retrain);

        return buf_only.ok && buf_retrain.ok;
    }

} // namespace

int main()
{
    try
    {
        std::vector<RoundRecord> csv_rows;
        csv_rows.reserve(2 * 2 * (num_rounds + 1));

        bool ok = true;
        ok &= run_for_distribution(DynamicDist::Normal, base_seed + 1000U, csv_rows);
        ok &= run_for_distribution(DynamicDist::Zipfian, base_seed + 2000U, csv_rows);

        if (!ok)
        {
            std::cerr << "\nOne or more strategy checks missed expected keys.\n";
            return 1;
        }
        std::cout << "\nAll retrain strategy experiments passed.\n";
        return 0;
    }
    catch (const std::exception &error)
    {
        std::cerr << "Retrain strategy experiment failed: " << error.what() << '\n';
        return 1;
    }
}