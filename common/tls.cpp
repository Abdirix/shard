#include "common/tls.hpp"

#include <openssl/err.h>
#include <openssl/evp.h>
#include <openssl/ssl.h>
#include <openssl/x509.h>
#include <openssl/x509v3.h>

#include <array>
#include <cerrno>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <unistd.h>
#include <utility>

namespace shard
{
namespace
{

[[nodiscard]] int duplicate_fd(int fd)
{
    const int copy = ::dup(fd);
    if (copy < 0)
    {
        throw std::runtime_error(std::string("could not duplicate socket: ") +
                                 std::strerror(errno));
    }
    return copy;
}

[[nodiscard]] std::string openssl_error()
{
    const unsigned long code = ERR_get_error();
    if (code == 0)
    {
        return "no OpenSSL error was reported";
    }
    std::array<char, 256> message{};
    ERR_error_string_n(code, message.data(), message.size());
    return message.data();
}

[[noreturn]] void throw_tls_error(std::string_view operation, SSL *ssl, int result)
{
    const int error = SSL_get_error(ssl, result);
    if (error == SSL_ERROR_ZERO_RETURN)
    {
        throw ProtocolError(std::string(operation) + ": TLS connection closed");
    }
    if (error == SSL_ERROR_SYSCALL)
    {
        if (errno == EAGAIN || errno == EWOULDBLOCK)
        {
            throw ProtocolError(std::string(operation) + " timed out");
        }
        if (errno != 0)
        {
            throw ProtocolError(std::string(operation) + " failed: " + std::strerror(errno));
        }
    }
    throw ProtocolError(std::string(operation) + " failed: " + openssl_error());
}

void perform_handshake(SSL *ssl, bool server)
{
    while (true)
    {
        const int result = server ? SSL_accept(ssl) : SSL_connect(ssl);
        if (result == 1)
        {
            return;
        }
        const int error = SSL_get_error(ssl, result);
        if (error != SSL_ERROR_WANT_READ && error != SSL_ERROR_WANT_WRITE)
        {
            throw_tls_error("TLS handshake", ssl, result);
        }
    }
}

[[nodiscard]] X509 *require_peer_certificate(SSL *ssl)
{
    X509 *certificate = SSL_get1_peer_certificate(ssl);
    if (certificate == nullptr)
    {
        throw ProtocolError("TLS peer did not provide a certificate");
    }
    return certificate;
}

} // namespace

TlsContext::TlsContext(TlsRole role, const TlsCredentials &credentials) : role_(role)
{
    if (credentials.certificate_authority.empty())
    {
        throw std::invalid_argument("a TLS certificate authority is required");
    }
    if (credentials.certificate.empty() != credentials.private_key.empty())
    {
        throw std::invalid_argument("TLS certificate and private key must be provided together");
    }
    if (role == TlsRole::Server && credentials.certificate.empty())
    {
        throw std::invalid_argument("a TLS server certificate and private key are required");
    }

    context_ = SSL_CTX_new(TLS_method());
    if (context_ == nullptr)
    {
        throw std::runtime_error("could not create TLS context: " + openssl_error());
    }
    try
    {
        if (SSL_CTX_set_min_proto_version(context_, TLS1_3_VERSION) != 1)
        {
            throw std::runtime_error("could not require TLS 1.3: " + openssl_error());
        }
        if (SSL_CTX_load_verify_locations(
                context_, credentials.certificate_authority.c_str(), nullptr) != 1)
        {
            throw std::runtime_error("could not load TLS certificate authority: " +
                                     openssl_error());
        }
        if (!credentials.certificate.empty())
        {
            if (SSL_CTX_use_certificate_chain_file(context_, credentials.certificate.c_str()) != 1)
            {
                throw std::runtime_error("could not load TLS certificate: " + openssl_error());
            }
            if (SSL_CTX_use_PrivateKey_file(
                    context_, credentials.private_key.c_str(), SSL_FILETYPE_PEM) != 1)
            {
                throw std::runtime_error("could not load TLS private key: " + openssl_error());
            }
            if (SSL_CTX_check_private_key(context_) != 1)
            {
                throw std::runtime_error("TLS private key does not match certificate");
            }
        }
        const int verify_mode = role == TlsRole::Server
                                    ? SSL_VERIFY_PEER | SSL_VERIFY_FAIL_IF_NO_PEER_CERT
                                    : SSL_VERIFY_PEER;
        SSL_CTX_set_verify(context_, verify_mode, nullptr);
        SSL_CTX_set_mode(context_,
                         SSL_MODE_ENABLE_PARTIAL_WRITE | SSL_MODE_ACCEPT_MOVING_WRITE_BUFFER);
    }
    catch (...)
    {
        SSL_CTX_free(context_);
        context_ = nullptr;
        throw;
    }
}

TlsContext::~TlsContext()
{
    SSL_CTX_free(context_);
}

TlsContext::TlsContext(TlsContext &&other) noexcept
    : context_(std::exchange(other.context_, nullptr)), role_(other.role_)
{
}

TlsContext &TlsContext::operator=(TlsContext &&other) noexcept
{
    if (this != &other)
    {
        SSL_CTX_free(context_);
        context_ = std::exchange(other.context_, nullptr);
        role_ = other.role_;
    }
    return *this;
}

TlsStream TlsContext::connect(int fd, std::string_view expected_peer) const
{
    if (role_ != TlsRole::Client)
    {
        throw std::logic_error("server TLS context cannot initiate a connection");
    }
    const int owned_fd = duplicate_fd(fd);
    SSL *ssl = SSL_new(context_);
    if (ssl == nullptr)
    {
        ::close(owned_fd);
        throw std::runtime_error("could not create TLS connection: " + openssl_error());
    }
    if (SSL_set_fd(ssl, owned_fd) != 1)
    {
        SSL_free(ssl);
        ::close(owned_fd);
        throw std::runtime_error("could not attach TLS to socket: " + openssl_error());
    }
    try
    {
        perform_handshake(ssl, false);
    }
    catch (...)
    {
        SSL_free(ssl);
        ::close(owned_fd);
        throw;
    }
    TlsStream stream(ssl, owned_fd);
    if (!expected_peer.empty())
    {
        stream.verify_peer_identity(expected_peer);
    }
    return stream;
}

TlsStream TlsContext::accept(int fd) const
{
    if (role_ != TlsRole::Server)
    {
        throw std::logic_error("client TLS context cannot accept a connection");
    }
    const int owned_fd = duplicate_fd(fd);
    SSL *ssl = SSL_new(context_);
    if (ssl == nullptr)
    {
        ::close(owned_fd);
        throw std::runtime_error("could not create TLS connection: " + openssl_error());
    }
    if (SSL_set_fd(ssl, owned_fd) != 1)
    {
        SSL_free(ssl);
        ::close(owned_fd);
        throw std::runtime_error("could not attach TLS to socket: " + openssl_error());
    }
    try
    {
        perform_handshake(ssl, true);
        return TlsStream(ssl, owned_fd);
    }
    catch (...)
    {
        SSL_free(ssl);
        ::close(owned_fd);
        throw;
    }
}

TlsStream::~TlsStream()
{
    SSL_free(ssl_);
    if (fd_ >= 0)
    {
        ::close(fd_);
    }
}

TlsStream::TlsStream(TlsStream &&other) noexcept
    : ssl_(std::exchange(other.ssl_, nullptr)), fd_(std::exchange(other.fd_, -1))
{
}

TlsStream &TlsStream::operator=(TlsStream &&other) noexcept
{
    if (this != &other)
    {
        SSL_free(ssl_);
        if (fd_ >= 0)
        {
            ::close(fd_);
        }
        ssl_ = std::exchange(other.ssl_, nullptr);
        fd_ = std::exchange(other.fd_, -1);
    }
    return *this;
}

std::size_t TlsStream::read_some(void *data, std::size_t size)
{
    while (true)
    {
        std::size_t received = 0;
        const int result = SSL_read_ex(ssl_, data, size, &received);
        if (result == 1)
        {
            return received;
        }
        const int error = SSL_get_error(ssl_, result);
        if (error == SSL_ERROR_ZERO_RETURN)
        {
            return 0;
        }
        if (error != SSL_ERROR_WANT_READ && error != SSL_ERROR_WANT_WRITE)
        {
            throw_tls_error("TLS read", ssl_, result);
        }
    }
}

std::size_t TlsStream::write_some(const void *data, std::size_t size)
{
    while (true)
    {
        std::size_t written = 0;
        const int result = SSL_write_ex(ssl_, data, size, &written);
        if (result == 1)
        {
            return written;
        }
        const int error = SSL_get_error(ssl_, result);
        if (error != SSL_ERROR_WANT_READ && error != SSL_ERROR_WANT_WRITE)
        {
            throw_tls_error("TLS write", ssl_, result);
        }
    }
}

std::string TlsStream::peer_identity() const
{
    X509 *certificate = require_peer_certificate(ssl_);
    std::array<char, 256> name{};
    const int length = X509_NAME_get_text_by_NID(
        X509_get_subject_name(certificate), NID_commonName, name.data(), name.size());
    X509_free(certificate);
    if (length <= 0)
    {
        throw ProtocolError("TLS peer certificate has no common name");
    }
    return std::string(name.data(), static_cast<std::size_t>(length));
}

std::string TlsStream::peer_fingerprint() const
{
    X509 *certificate = require_peer_certificate(ssl_);
    std::array<unsigned char, EVP_MAX_MD_SIZE> digest{};
    unsigned int length = 0;
    const int result = X509_digest(certificate, EVP_sha256(), digest.data(), &length);
    X509_free(certificate);
    if (result != 1)
    {
        throw ProtocolError("could not calculate TLS peer fingerprint: " + openssl_error());
    }
    std::ostringstream output;
    output << std::hex << std::setfill('0');
    for (unsigned int index = 0; index < length; ++index)
    {
        output << std::setw(2) << static_cast<unsigned int>(digest[index]);
    }
    return output.str();
}

void TlsStream::verify_peer_identity(std::string_view expected) const
{
    X509 *certificate = require_peer_certificate(ssl_);
    const std::string name(expected);
    const int result = X509_check_host(certificate, name.c_str(), name.size(), 0, nullptr);
    X509_free(certificate);
    if (result != 1)
    {
        throw ProtocolError("TLS peer identity does not match " + name);
    }
}

void TlsStream::verify_peer_fingerprint(std::string_view expected) const
{
    if (peer_fingerprint() != expected)
    {
        throw ProtocolError("TLS peer certificate fingerprint does not match registration");
    }
}

} // namespace shard
