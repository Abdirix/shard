#pragma once

#include "common/network.hpp"

#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace shard
{

struct WorkerRecord
{
    std::string identity;
    std::string fingerprint;
    Endpoint endpoint;
};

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
    void remove(std::string_view identity, std::string_view fingerprint);

private:
    mutable std::mutex mutex_;
    std::vector<WorkerRecord> workers_;
};

} // namespace shard
