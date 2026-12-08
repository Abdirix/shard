#pragma once

#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace shard
{

// Append-only journal of pipeline sessions. It lets a restarted coordinator
// list interrupted sessions and resume them from their generated prefix.
class SessionJournal
{
public:
    struct Entry
    {
        std::uint32_t id = 0;
        std::uint32_t layers = 0;
        std::uint32_t max_tokens = 0;
        std::string prompt;
        std::vector<std::int32_t> tokens;
        bool done = false;
    };

    explicit SessionJournal(std::string path);

    [[nodiscard]] bool enabled() const noexcept;
    [[nodiscard]] std::uint32_t
    start(std::uint32_t layers, std::uint32_t max_tokens, std::string_view prompt);
    void token(std::uint32_t id, std::int32_t token);
    void finish(std::uint32_t id, bool ok);
    [[nodiscard]] std::optional<Entry> get(std::uint32_t id) const;
    [[nodiscard]] std::vector<Entry> active() const;

private:
    void load();
    void append_locked(std::string_view line) const;

    std::string path_;
    mutable std::mutex mutex_;
    std::map<std::uint32_t, Entry> entries_;
    std::uint32_t next_id_ = 1;
};

} // namespace shard
