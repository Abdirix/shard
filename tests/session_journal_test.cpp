#include "coordinator/session_journal.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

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

void test_journal_round_trip()
{
    const auto path = std::filesystem::temp_directory_path() / "shard-journal-test.log";
    std::filesystem::remove(path);

    std::uint32_t done_id = 0;
    std::uint32_t failed_id = 0;
    {
        shard::SessionJournal journal(path.string());
        CHECK(journal.enabled());
        done_id = journal.start(22, 8, "hello");
        journal.token(done_id, 11);
        journal.token(done_id, 12);
        journal.finish(done_id, true);

        failed_id = journal.start(22, 8, "interrupted");
        journal.token(failed_id, 21);
        journal.finish(failed_id, false);
        CHECK(journal.active().size() == 1);
    }

    shard::SessionJournal reloaded(path.string());
    const auto done = reloaded.get(done_id);
    CHECK(done.has_value());
    CHECK(done->done);
    CHECK(done->tokens.size() == 2);
    CHECK(done->prompt == "hello");

    const auto failed = reloaded.get(failed_id);
    CHECK(failed.has_value());
    CHECK(!failed->done);
    CHECK(failed->tokens.size() == 1);
    CHECK(failed->tokens.front() == 21);
    CHECK(reloaded.active().size() == 1);

    // A torn final line must not break loading.
    {
        std::ofstream output(path, std::ios::app);
        output << "start\tbroken\n";
    }
    shard::SessionJournal tolerant(path.string());
    CHECK(tolerant.get(failed_id).has_value());

    std::filesystem::remove(path);
}

} // namespace

int main()
{
    test_journal_round_trip();
    if (failures != 0)
    {
        std::cerr << failures << " session journal test(s) failed\n";
        return 1;
    }
    std::cout << "All session journal tests passed\n";
    return 0;
}
