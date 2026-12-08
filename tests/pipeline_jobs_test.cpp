#include "coordinator/pipeline_jobs.hpp"

#include <atomic>
#include <chrono>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>

namespace
{

int failures = 0;

void check(bool condition, const char *expression, int line)
{
    if (!condition)
    {
        std::cerr << "FAIL line " << line << ": " << expression << '\n';
        ++failures;
    }
}

#define CHECK(expression) check((expression), #expression, __LINE__)

template <typename Function> void expect_error(Function &&function, std::string_view fragment)
{
    try
    {
        function();
        CHECK(false);
    }
    catch (const std::exception &error)
    {
        CHECK(std::string_view(error.what()).find(fragment) != std::string_view::npos);
    }
}

void test_queue_cancel_and_stats()
{
    std::atomic_bool release{false};
    std::atomic_bool started{false};
    shard::PipelineJobManager manager(
        [&](std::string_view,
            std::uint32_t,
            std::uint32_t,
            std::uint32_t,
            shard::PipelineJobManager::TextSink on_text,
            std::shared_ptr<std::atomic_bool> cancelled) -> std::string
        {
            started.store(true);
            while (!release.load() && !cancelled->load())
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
            if (cancelled->load())
            {
                throw std::runtime_error("cancelled");
            }
            if (on_text)
            {
                on_text("ok");
            }
            return "ok";
        },
        1,
        16);

    const std::uint32_t first = manager.submit("one", 22, 8);
    while (!started.load())
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const std::uint32_t second = manager.submit("two", 22, 8);
    expect_error([&] { (void)manager.submit("three", 22, 8); }, "queue is full");
    CHECK(manager.cancel(second));
    release.store(true);
    manager.wait();

    const auto jobs = manager.jobs();
    CHECK(jobs.size() == 2);
    CHECK(jobs[0].id == first);
    CHECK(jobs[0].status == shard::PipelineJobStatus::Succeeded);
    CHECK(jobs[0].detail == "ok");
    CHECK(jobs[1].id == second);
    CHECK(jobs[1].status == shard::PipelineJobStatus::Cancelled);

    const auto stats = manager.stats();
    CHECK(stats.total == 2);
    CHECK(stats.succeeded == 1);
    CHECK(stats.cancelled == 1);
}

void test_running_cancel()
{
    std::atomic_bool release{false};
    std::atomic_bool started{false};
    shard::PipelineJobManager manager(
        [&](std::string_view,
            std::uint32_t,
            std::uint32_t,
            std::uint32_t,
            shard::PipelineJobManager::TextSink,
            std::shared_ptr<std::atomic_bool> cancelled) -> std::string
        {
            started.store(true);
            while (!release.load() && !cancelled->load())
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
            if (cancelled->load())
            {
                throw std::runtime_error("cancelled");
            }
            return "done";
        },
        4,
        16);

    const std::uint32_t id = manager.submit("one", 22, 8);
    while (!started.load())
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    CHECK(manager.cancel(id));
    release.store(true);
    manager.wait();
    const auto jobs = manager.jobs();
    CHECK(jobs.size() == 1);
    CHECK(jobs.front().status == shard::PipelineJobStatus::Cancelled);
}

} // namespace

int main()
{
    test_queue_cancel_and_stats();
    test_running_cancel();
    if (failures != 0)
    {
        std::cerr << failures << " pipeline job test(s) failed\n";
        return 1;
    }
    std::cout << "All pipeline job tests passed\n";
    return 0;
}
