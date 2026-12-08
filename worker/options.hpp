#pragma once

#include "common/network.hpp"
#include "common/partition.hpp"
#include "common/tls.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <thread>

namespace shard
{

struct WorkerOptions
{
    std::string model_path;
    Endpoint listen{"0.0.0.0", 9001};
    Endpoint coordinator{"", 0};
    TlsCredentials tls;
    std::uint32_t context_size = 2048;
    std::uint32_t slots = 1;
    int threads = static_cast<int>(std::max(1U, std::thread::hardware_concurrency()));
    int timeout_seconds = 300;
    int heartbeat_seconds = 30;
    bool once = false;
    // Optional pipeline-stage metadata. When model_layers is set the worker
    // advertises the inclusive layer range it owns.
    std::uint32_t model_layers = 0;
    LayerRange layers;
    bool has_explicit_layers = false;
    // 0 keeps CPU execution. A negative value (produced by "all") offloads
    // every layer to the GPU in a CUDA build.
    int gpu_layers = 0;
};

// Parses worker command-line options. Throws std::invalid_argument on invalid
// input and exits for --help.
[[nodiscard]] WorkerOptions parse_worker_options(int argc, char **argv);

} // namespace shard
