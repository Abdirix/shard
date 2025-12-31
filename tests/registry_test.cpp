#include "coordinator/registry.hpp"

#include <chrono>
#include <exception>
#include <iostream>
#include <string_view>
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

void test_registration_lifecycle()
{
    shard::WorkerRegistry registry;
    CHECK(registry.register_worker({"worker-one", "fingerprint-a", {"10.0.0.2", 9001}}) ==
          shard::RegistrationResult::Added);
    CHECK(registry.workers().size() == 1);

    CHECK(registry.register_worker({"worker-one", "fingerprint-a", {"10.0.0.3", 9002}}) ==
          shard::RegistrationResult::Refreshed);
    const auto refreshed = registry.first_worker();
    CHECK(refreshed.has_value());
    CHECK(refreshed->endpoint.host == "10.0.0.3");
    CHECK(refreshed->endpoint.port == 9002);

    expect_error(
        [&]
        { (void)registry.register_worker({"worker-one", "fingerprint-b", {"10.0.0.4", 9003}}); },
        "another certificate");
    CHECK(registry.workers().size() == 1);

    registry.remove("worker-one", "wrong-fingerprint");
    CHECK(registry.workers().size() == 1);
    registry.remove("worker-one", "fingerprint-a");
    CHECK(registry.workers().empty());
}

void test_last_seen_and_lease_pruning()
{
    shard::WorkerRegistry registry;
    (void)registry.register_worker({"worker-one", "fingerprint-a", {"10.0.0.2", 9001}});
    const auto fresh = registry.first_worker();
    CHECK(fresh.has_value());
    CHECK(shard::worker_age(*fresh) <= std::chrono::seconds{1});

    // A disabled lease never removes anything.
    CHECK(registry.prune_expired(std::chrono::seconds{0}).empty());
    CHECK(registry.prune_expired(std::chrono::seconds{-5}).empty());
    CHECK(registry.workers().size() == 1);

    // A fresh worker survives a lease that has not elapsed.
    CHECK(registry.prune_expired(std::chrono::seconds{60}).empty());
    CHECK(registry.workers().size() == 1);

    // A heartbeat refresh pushes last_seen forward.
    std::this_thread::sleep_for(std::chrono::milliseconds{1100});
    CHECK(registry.register_worker({"worker-one", "fingerprint-a", {"10.0.0.3", 9002}}) ==
          shard::RegistrationResult::Refreshed);
    CHECK(registry.prune_expired(std::chrono::seconds{1}).empty());
    CHECK(registry.workers().size() == 1);

    // Without a refresh the same worker becomes stale and is pruned.
    std::this_thread::sleep_for(std::chrono::milliseconds{1100});
    const auto removed = registry.prune_expired(std::chrono::seconds{1});
    CHECK(removed.size() == 1);
    CHECK(removed.front().identity == "worker-one");
    CHECK(registry.workers().empty());
}

} // namespace

int main()
{
    test_registration_lifecycle();
    test_last_seen_and_lease_pruning();
    if (failures != 0)
    {
        std::cerr << failures << " registry test(s) failed\n";
        return 1;
    }
    std::cout << "All worker registry tests passed\n";
    return 0;
}
