#include "coordinator/registration.hpp"

#include "common/network.hpp"
#include "common/protocol.hpp"

#include <exception>
#include <string>
#include <utility>

namespace shard
{
namespace
{

void send_registration_error(ByteStream &stream, std::string message) noexcept
{
    try
    {
        if (message.size() > kMaxPayloadSize)
        {
            message.resize(kMaxPayloadSize);
        }
        send_message(stream, make_text_message(MessageType::Error, message));
    }
    catch (...)
    {
    }
}

} // namespace

HandledRegistration
handle_worker_registration(int fd, const TlsContext &tls, WorkerRegistry &registry)
{
    TlsStream stream = tls.accept(fd);
    try
    {
        const WorkerRegistration registration =
            parse_worker_registration_message(receive_message(stream));
        WorkerRecord worker{stream.peer_identity(),
                            stream.peer_fingerprint(),
                            {peer_host(fd), registration.callback_port},
                            registration.capabilities};
        const RegistrationResult result = registry.register_worker(worker);
        send_message(stream, make_registration_ack());
        return {std::move(worker), result};
    }
    catch (const std::exception &error)
    {
        send_registration_error(stream, error.what());
        throw;
    }
}

} // namespace shard
