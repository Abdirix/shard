#include "worker/options.hpp"

#include <exception>
#include <iostream>
#include <string>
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

std::vector<std::string> base_args()
{
    return {"--model",
            "model.gguf",
            "--coordinator",
            "127.0.0.1:9000",
            "--cert",
            "cert.pem",
            "--key",
            "key.pem",
            "--ca",
            "ca.pem"};
}

shard::WorkerOptions parse(std::vector<std::string> args)
{
    args.insert(args.begin(), "shard-worker");
    std::vector<char *> argv;
    argv.reserve(args.size());
    for (std::string &argument : args)
    {
        argv.push_back(argument.data());
    }
    return shard::parse_worker_options(static_cast<int>(argv.size()), argv.data());
}

void test_gpu_layers_defaults_to_cpu()
{
    const auto options = parse(base_args());
    CHECK(options.gpu_layers == 0);
}

void test_gpu_layers_accepts_all()
{
    auto args = base_args();
    args.push_back("--gpu-layers");
    args.push_back("all");
    const auto options = parse(std::move(args));
    CHECK(options.gpu_layers == -1);
}

void test_gpu_layers_accepts_counts()
{
    auto args = base_args();
    args.push_back("--gpu-layers");
    args.push_back("12");
    const auto options = parse(std::move(args));
    CHECK(options.gpu_layers == 12);

    auto zero_args = base_args();
    zero_args.push_back("--gpu-layers");
    zero_args.push_back("0");
    CHECK(parse(std::move(zero_args)).gpu_layers == 0);
}

void test_gpu_layers_rejects_bad_values()
{
    auto text_args = base_args();
    text_args.push_back("--gpu-layers");
    text_args.push_back("banana");
    expect_error([&] { (void)parse(std::move(text_args)); }, "gpu layers must be a number");

    auto negative_args = base_args();
    negative_args.push_back("--gpu-layers");
    negative_args.push_back("-1");
    expect_error([&] { (void)parse(std::move(negative_args)); },
                 "gpu layers must be 0, a positive integer, or all");
}

void test_pipeline_layer_options_still_parse()
{
    auto args = base_args();
    args.push_back("--model-layers");
    args.push_back("24");
    args.push_back("--layers");
    args.push_back("8-15");
    const auto options = parse(std::move(args));
    CHECK(options.model_layers == 24);
    CHECK(options.has_explicit_layers);
    CHECK(options.layers.first == 8);
    CHECK(options.layers.last == 15);
}

} // namespace

int main()
{
    test_gpu_layers_defaults_to_cpu();
    test_gpu_layers_accepts_all();
    test_gpu_layers_accepts_counts();
    test_gpu_layers_rejects_bad_values();
    test_pipeline_layer_options_still_parse();
    if (failures == 0)
    {
        std::cout << "worker options tests passed\n";
    }
    return failures == 0 ? 0 : 1;
}
