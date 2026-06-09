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

} // namespace

int main()
{
    test_even_split();
    test_uneven_split_favours_earlier_workers();
    test_single_worker_owns_the_whole_model();
    test_invalid_plans_are_rejected();
    if (failures != 0)
    {
        std::cerr << failures << " partition test(s) failed\n";
        return 1;
    }
    std::cout << "partition tests passed\n";
    return 0;
}
