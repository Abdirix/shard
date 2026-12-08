#include "common/protocol.hpp"

#include <cmath>
#include <exception>
#include <iostream>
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

void test_setup_round_trip()
{
    shard::PipelineSetup setup{7, 16, "hello pipeline"};
    const shard::PipelineSetup parsed =
        shard::parse_pipeline_setup(shard::make_pipeline_setup(setup));
    CHECK(parsed.request_id == 7);
    CHECK(parsed.max_tokens == 16);
    CHECK(parsed.prompt == "hello pipeline");

    shard::PipelineSetup empty{9, 1, ""};
    const shard::PipelineSetup parsed_empty =
        shard::parse_pipeline_setup(shard::make_pipeline_setup(empty));
    CHECK(parsed_empty.request_id == 9);
    CHECK(parsed_empty.prompt.empty());
}

void test_activation_round_trip()
{
    shard::PipelineActivation activation;
    activation.request_id = 3;
    activation.n_tokens = 2;
    activation.n_embd = 3;
    activation.final_chunk = true;
    activation.positions = {0, 1};
    activation.data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};

    const shard::PipelineActivation parsed =
        shard::parse_pipeline_activation(shard::make_pipeline_activation(activation));
    CHECK(parsed.request_id == 3);
    CHECK(parsed.n_tokens == 2);
    CHECK(parsed.n_embd == 3);
    CHECK(parsed.final_chunk);
    CHECK(parsed.positions == activation.positions);
    CHECK(parsed.data.size() == activation.data.size());
    for (std::size_t i = 0; i < activation.data.size(); ++i)
    {
        CHECK(std::fabs(parsed.data[i] - activation.data[i]) < 1e-6f);
    }
}

void test_token_and_output_round_trip()
{
    const shard::PipelineToken token =
        shard::parse_pipeline_token(shard::make_pipeline_token({11, 42}));
    CHECK(token.request_id == 11);
    CHECK(token.token == 42);

    shard::PipelineOutput output{12, 99, true, false, "done"};
    const shard::PipelineOutput parsed =
        shard::parse_pipeline_output(shard::make_pipeline_output(output));
    CHECK(parsed.request_id == 12);
    CHECK(parsed.token == 99);
    CHECK(parsed.final);
    CHECK(!parsed.cancelled);
    CHECK(parsed.text == "done");
}

void test_ready_and_cancel_round_trip()
{
    CHECK(shard::parse_pipeline_ready(shard::make_pipeline_ready(5)) == 5);
    CHECK(shard::parse_pipeline_cancel(shard::make_pipeline_cancel(6)) == 6);
}

void test_registration_pipeline_metadata()
{
    shard::WorkerCapabilities capabilities;
    capabilities.protocol_version = shard::kProtocolVersion;
    capabilities.slots = 1;
    capabilities.context_size = 2048;
    capabilities.max_tokens = 64;
    capabilities.streaming = true;
    capabilities.model = "pipeline.gguf";
    capabilities.partitioning = true;
    capabilities.model_layers = 22;
    capabilities.first_layer = 0;
    capabilities.last_layer = 10;
    capabilities.model_hash = 0x123456789abcdef0ULL;
    capabilities.pipeline_protocol_version = shard::kPipelineProtocolVersion;
    capabilities.state_format_version = shard::kStateFormatVersion;
    capabilities.pipeline_role = shard::kPipelineRoleFirst;

    const shard::WorkerRegistration decoded = shard::parse_worker_registration_message(
        shard::make_worker_registration(9001, capabilities));
    CHECK(decoded.capabilities.model_hash == capabilities.model_hash);
    CHECK(decoded.capabilities.pipeline_protocol_version == shard::kPipelineProtocolVersion);
    CHECK(decoded.capabilities.state_format_version == shard::kStateFormatVersion);
    CHECK(decoded.capabilities.pipeline_role == shard::kPipelineRoleFirst);
}

void test_setup_prefix_round_trip()
{
    shard::PipelineSetup setup{7, 8, "prompt", {1, 2, 3}};
    const shard::PipelineSetup parsed =
        shard::parse_pipeline_setup(shard::make_pipeline_setup(setup));
    CHECK(parsed.prompt == "prompt");
    CHECK(parsed.prefix_tokens == setup.prefix_tokens);
}

void test_checkpoint_state_round_trip()
{
    const shard::PipelineCheckpoint checkpoint =
        shard::parse_pipeline_checkpoint(shard::make_pipeline_checkpoint({7, 9}));
    CHECK(checkpoint.request_id == 7);
    CHECK(checkpoint.checkpoint_id == 9);

    shard::PipelineState chunk{7, 9, 12, 4, 0, false, {1, 2}};
    const shard::PipelineState parsed =
        shard::parse_pipeline_state(shard::make_pipeline_state(chunk));
    CHECK(parsed.position == 12);
    CHECK(parsed.total_size == 4);
    CHECK(parsed.data == chunk.data);

    chunk.offset = 2;
    chunk.final = true;
    chunk.data = {3, 4};
    const shard::PipelineState final =
        shard::parse_pipeline_restore(shard::make_pipeline_restore(chunk));
    CHECK(final.final);
    CHECK(final.data == chunk.data);
    CHECK(shard::parse_pipeline_restore_prepare(shard::make_pipeline_restore_prepare(7)) == 7);

    expect_error([&] { (void)shard::make_pipeline_state({7, 9, 12, 4, 3, false, {1, 2}}); },
                 "out of range");
    expect_error([&] { (void)shard::make_pipeline_state({7, 9, 12, 4, 0, true, {1, 2}}); },
                 "incomplete");
}

void test_invalid_activations()
{
    shard::PipelineActivation activation;
    activation.request_id = 1;
    activation.n_tokens = 2;
    activation.n_embd = 2;
    activation.positions = {0};
    activation.data = {1.0f, 2.0f, 3.0f, 4.0f};
    expect_error([&] { (void)shard::make_pipeline_activation(activation); }, "positions");

    activation.positions = {0, 1};
    activation.data.pop_back();
    expect_error([&] { (void)shard::make_pipeline_activation(activation); }, "data");

    activation.data = std::vector<float>(2 * 2, 0.0f);
    activation.n_embd = 0;
    expect_error([&] { (void)shard::make_pipeline_activation(activation); }, "embedding");

    shard::Message truncated =
        shard::make_pipeline_activation(shard::PipelineActivation{1, 1, 1, false, {0}, {1.0f}});
    truncated.payload.pop_back();
    expect_error([&] { (void)shard::parse_pipeline_activation(truncated); }, "size");

    shard::Message wrong_type = shard::make_pipeline_ready(1);
    wrong_type.type = shard::MessageType::PipelineActivation;
    expect_error([&] { (void)shard::parse_pipeline_activation(wrong_type); }, "too short");
}

void test_invalid_setup_and_output()
{
    expect_error([&] { (void)shard::make_pipeline_setup({0, 1, "x"}); }, "request id");
    expect_error([&] { (void)shard::make_pipeline_setup({1, 0, "x"}); }, "max_tokens");
    expect_error([&] { (void)shard::make_pipeline_output({1, 0, false, false, "\xFF"}); }, "UTF-8");
    expect_error([&] { (void)shard::parse_pipeline_ready(shard::make_pipeline_cancel(1)); },
                 "PIPELINE_READY");
}

} // namespace

int main()
{
    test_setup_round_trip();
    test_activation_round_trip();
    test_token_and_output_round_trip();
    test_ready_and_cancel_round_trip();
    test_registration_pipeline_metadata();
    test_setup_prefix_round_trip();
    test_checkpoint_state_round_trip();
    test_invalid_activations();
    test_invalid_setup_and_output();
    if (failures != 0)
    {
        std::cerr << failures << " pipeline protocol test(s) failed\n";
        return 1;
    }
    std::cout << "All pipeline protocol tests passed\n";
    return 0;
}
