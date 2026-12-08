#pragma once

#include "common/protocol.hpp"

#include <openssl/types.h>

#include <string>
#include <string_view>

namespace shard
{

enum class TlsRole
{
    Client,
    Server,
};

struct TlsCredentials
{
    std::string certificate;
    std::string private_key;
    std::string certificate_authority;
};

class TlsStream;

class TlsContext
{
public:
    TlsContext(TlsRole role, const TlsCredentials &credentials);
    ~TlsContext();

    TlsContext(const TlsContext &) = delete;
    TlsContext &operator=(const TlsContext &) = delete;
    TlsContext(TlsContext &&other) noexcept;
    TlsContext &operator=(TlsContext &&other) noexcept;

    [[nodiscard]] TlsStream connect(int fd, std::string_view expected_peer = {}) const;
    [[nodiscard]] TlsStream accept(int fd) const;

private:
    SSL_CTX *context_ = nullptr;
    TlsRole role_;
};

class TlsStream final : public ByteStream
{
public:
    explicit TlsStream(SSL *ssl, int owned_fd) noexcept : ssl_(ssl), fd_(owned_fd)
    {
    }
    ~TlsStream();

    TlsStream(const TlsStream &) = delete;
    TlsStream &operator=(const TlsStream &) = delete;
    TlsStream(TlsStream &&other) noexcept;
    TlsStream &operator=(TlsStream &&other) noexcept;

    [[nodiscard]] std::size_t read_some(void *data, std::size_t size) override;
    [[nodiscard]] std::size_t write_some(const void *data, std::size_t size) override;

    [[nodiscard]] std::string peer_identity() const;
    [[nodiscard]] std::string peer_fingerprint() const;
    void verify_peer_identity(std::string_view expected) const;
    void verify_peer_fingerprint(std::string_view expected) const;

private:
    SSL *ssl_ = nullptr;
    int fd_ = -1;
};

} // namespace shard
