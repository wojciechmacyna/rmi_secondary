#include "rmi/scheduler.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

Scheduler::Scheduler() : stop_flag_(false)
{
    // trun on the thread
    worker_thread_ = std::thread(&Scheduler::worker_loop, this);
}

Scheduler::~Scheduler()
{
    // Rise the flag
    {
        std::unique_lock<std::mutex> lock(queue_mutex_);
        stop_flag_ = true;
    }

    // wake up the thread
    cv_.notify_one();

    // safetly turn off the thread
    if (worker_thread_.joinable())
    {
        worker_thread_.join();
    }
}

// Method used by RMItree to add task for Scheduler
void Scheduler::push(Leaf *leaf, double priority)
{
    {
        std::unique_lock<std::mutex> lock(queue_mutex_);
        task_queue_.push({leaf, priority});
    }
    // Notify the writer that there is model to retrain
    cv_.notify_one();
}

void Scheduler::worker_loop()
{
    while (true)
    {
        SchedulerTask current_task;

        // Blocked and suspend the thread untill it gets task
        {
            std::unique_lock<std::mutex> lock(queue_mutex_);

            // cv_.wait() suspends the thread and unlocks the queue
            // after waking up it locks queue again
            cv_.wait(lock, [this]
                     { return stop_flag_ || !task_queue_.empty(); });

            // if it's program end exit
            if (stop_flag_ && task_queue_.empty())
            {
                return;
            }

            current_task = task_queue_.top();
            task_queue_.pop();
        } // queue_mutex_ unlocks

        if (current_task.leaf)
        {
            //std::cout << " Retreaining leaf " << "\n";
            current_task.leaf->flush_buffer();

            current_task.leaf->reset_scheduling_flag();
        }
    }
}
