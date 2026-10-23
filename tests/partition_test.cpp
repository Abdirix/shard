#include "common/partition.hpp"

#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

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

void test_even_split()
{
    const auto plan = shard::make_partition_plan(24, {"worker-one", "worker-two", "worker-three"});
    CHECK(plan.total_layers == 24);
    CHECK(plan.assignments.size() == 3);
    CHECK(plan.assignments[0].layers.first == 0);
    CHECK(plan.assignments[0].layers.last == 7);
    CHECK(plan.assignments[1].layers.first == 8);
    CHECK(plan.assignments[1].layers.last == 15);
    CHECK(plan.assignments[2].layers.first == 16);
    CHECK(plan.assignments[2].layers.last == 23);
    shard::validate_partition_plan(plan);
    CHECK(shard::format_partition_plan(plan) ==
          "24 layers: worker-one=0-7 worker-two=8-15 worker-three=16-23");
}

void test_uneven_split_favours_earlier_workers()
{
    const auto plan = shard::make_partition_plan(10, {"a", "b", "c"});
    CHECK(plan.assignments.size() == 3);
    CHECK(plan.assignments[0].layers.first == 0);
    CHECK(plan.assignments[0].layers.last == 3);
    CHECK(plan.assignments[1].layers.first == 4);
    CHECK(plan.assignments[1].layers.last == 6);
    CHECK(plan.assignments[2].layers.first == 7);
    CHECK(plan.assignments[2].layers.last == 9);
    shard::validate_partition_plan(plan);
}

void test_single_worker_owns_the_whole_model()
{
    const auto plan = shard::make_partition_plan(32, {"solo"});
    CHECK(plan.assignments.size() == 1);
    CHECK(plan.assignments[0].layers.first == 0);
    CHECK(plan.assignments[0].layers.last == 31);
    shard::validate_partition_plan(plan);
}

void test_invalid_plans_are_rejected()
{
    expect_error([] { (void)shard::make_partition_plan(0, {"a"}); }, "positive");
    expect_error([] { (void)shard::make_partition_plan(8, {}); }, "at least one worker");
    expect_error([] { (void)shard::make_partition_plan(2, {"a", "b", "c"}); }, "cannot split");
    expect_error([] { (void)shard::make_partition_plan(8, {"a", "a"}); }, "duplicate");

    auto plan = shard::make_partition_plan(8, {"a", "b"});
    plan.assignments[1].layers.first = 5;
    expect_error([&] { shard::validate_partition_plan(plan); }, "not contiguous");

    auto gap = shard::make_partition_plan(8, {"a", "b"});
    gap.assignments[0].layers.last = 2;
    gap.assignments[1].layers.first = 4;
    expect_error([&] { shard::validate_partition_plan(gap); }, "not contiguous");

    auto overrun = shard::make_partition_plan(8, {"a", "b"});
    overrun.total_layers = 7;
    expect_error([&] { shard::validate_partition_plan(overrun); }, "exceeds the model");
}

void test_hybrid_plan()
{
    const auto plan = shard::make_hybrid_plan(24, {"a", "b", "c", "d"}, 2);
    CHECK(plan.total_layers == 24);
    CHECK(plan.stages.size() == 2);
    CHECK(plan.stages[0].layers.first == 0);
    CHECK(plan.stages[0].layers.last == 11);
    CHECK(plan.stages[0].replicas.size() == 2);
    CHECK(plan.stages[0].replicas[0] == "a");
    CHECK(plan.stages[0].replicas[1] == "b");
    CHECK(plan.stages[1].layers.first == 12);
    CHECK(plan.stages[1].layers.last == 23);
    CHECK(plan.stages[1].replicas[1] == "d");
    shard::validate_hybrid_plan(plan);
    CHECK(shard::format_hybrid_plan(plan) == "24 layers: [a,b]=0-11 [c,d]=12-23");

    expect_error([] { (void)shard::make_hybrid_plan(24, {"a", "b", "c"}, 2); }, "divide");
    expect_error([] { (void)shard::make_hybrid_plan(24, {"a", "a"}, 1); }, "duplicate");
    expect_error([] { (void)shard::make_hybrid_plan(1, {"a", "b"}, 1); }, "cannot split");

    auto broken = plan;
    broken.stages[1].layers.first = 13;
    expect_error([&] { shard::validate_hybrid_plan(broken); }, "not contiguous");
    auto duplicate = plan;
    duplicate.stages[1].replicas[0] = "a";
    expect_error([&] { shard::validate_hybrid_plan(duplicate); }, "duplicate");
}

void test_repartition_without_failed_worker()
{
    const auto plan = shard::make_partition_plan(24, {"a", "b", "c"});
    const auto rebuilt = shard::repartition_without(plan, "b");
    CHECK(rebuilt.assignments.size() == 2);
    CHECK(rebuilt.assignments[0].worker == "a");
    CHECK(rebuilt.assignments[0].layers.first == 0);
    CHECK(rebuilt.assignments[0].layers.last == 11);
    CHECK(rebuilt.assignments[1].worker == "c");
    CHECK(rebuilt.assignments[1].layers.first == 12);
    CHECK(rebuilt.assignments[1].layers.last == 23);
    shard::validate_partition_plan(rebuilt);

    expect_error([&] { (void)shard::repartition_without(plan, "missing"); }, "not part");
}

void test_checkpoint_key_and_store()
{
    const std::uint64_t first = shard::checkpoint_key("model.gguf", "hello");
    CHECK(first == shard::checkpoint_key("model.gguf", "hello"));
    CHECK(first != shard::checkpoint_key("model.gguf", "hello!"));
    CHECK(first != shard::checkpoint_key("other.gguf", "hello"));

    shard::CheckpointStore store(2);
    const shard::CacheCheckpoint checkpoint{first, 2, 17, 3};
    CHECK(!store.prompt_for(checkpoint).has_value());
    store.save(checkpoint, "hello");
    CHECK(store.size() == 1);
    CHECK(store.prompt_for(checkpoint) == "hello");
    // A different revision invalidates the checkpoint.
    CHECK(!store.prompt_for({first, 2, 17, 4}).has_value());
    CHECK(!store.prompt_for({first, 1, 17, 3}).has_value());

    store.save({2, 0, 1, 1}, "second");
    store.save({3, 0, 1, 1}, "third");
    CHECK(store.size() == 2);
    CHECK(!store.prompt_for(checkpoint).has_value());
    store.clear();
    CHECK(store.size() == 0);
}

} // namespace

int main()
{
    test_even_split();
    test_uneven_split_favours_earlier_workers();
    test_single_worker_owns_the_whole_model();
    test_invalid_plans_are_rejected();
    test_hybrid_plan();
    test_repartition_without_failed_worker();
    test_checkpoint_key_and_store();
    if (failures != 0)
    {
        std::cerr << failures << " partition test(s) failed\n";
        return 1;
    }
    std::cout << "partition tests passed\n";
    return 0;
}
