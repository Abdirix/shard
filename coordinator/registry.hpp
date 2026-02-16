#pragma once

#include "common/network.hpp"

#include <chrono>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace shard
{

struct WorkerRecord
{
    std::string identity;
    std::string fingerprint;
    Endpoint endpoint;
    bool busy = false;
    std::chrono::steady_clock::time_point last_seen = std::chrono::steady_clock::now();
};

// Age of a registry record at the time of the call.
[[nodiscard]] std::chrono::seconds worker_age(const WorkerRecord &worker);

enum class RegistrationResult
{
    Added,
    Refreshed,
};

class WorkerRegistry
{
public:
    [[nodiscard]] RegistrationResult register_worker(WorkerRecord worker);
    [[nodiscard]] std::vector<WorkerRecord> workers() const;
    [[nodiscard]] std::optional<WorkerRecord> first_worker() const;
    // When excluded_identity is set, that worker is skipped (used to move a
    // failed job to another ready worker).
    [[nodiscard]] std::optional<WorkerRecord>
    acquire_worker(std::string_view excluded_identity = {});
    void release_worker(std::string_view identity, std::string_view fingerprint);
    void remove(std::string_view identity, std::string_view fingerprint);
    [[nodiscard]] std::vector<WorkerRecord> prune_expired(std::chrono::seconds lease);

private:
    mutable std::mutex mutex_;
    std::vector<WorkerRecord> workers_;
    std::size_t next_worker_ = 0;
};

} // namespace shard
