#pragma once

#include "common/tls.hpp"
#include "coordinator/registry.hpp"

namespace shard
{

struct HandledRegistration
{
    WorkerRecord worker;
    RegistrationResult result;
};

[[nodiscard]] HandledRegistration
handle_worker_registration(int fd, const TlsContext &tls, WorkerRegistry &registry);

} // namespace shard
