#ifndef SCHEDULER_HPP
#define SCHEDULER_HPP

#include <queue>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <atomic>

#include "leaf.hpp"

struct SchedulerTask
{
    Leaf *leaf;
    double priority;

    bool operator<(const SchedulerTask &other) const
    {
        return priority < other.priority;
    }
};

class Scheduler
{
public:
    Scheduler();
    ~Scheduler();

    // Method used by RMItree to add task for Scheduler
    void push(Leaf *leaf, double priority);

private:
    std::priority_queue<SchedulerTask> task_queue_;
    std::mutex queue_mutex_;
    std::condition_variable cv_;
    std::thread worker_thread_;
    bool stop_flag_;

    // Background Retrainer loop
    void worker_loop();
};

#endif // SCHEDULER_HPP